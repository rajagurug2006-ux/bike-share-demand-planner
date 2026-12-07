"""Data loading, hourly grid alignment, and day-ahead weather forecast simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    ATEMP_SCALE_C,
    HUM_SCALE_PCT,
    RANDOM_SEED,
    RAW_HOUR_CSV,
    TEMP_SCALE_C,
    WIND_SCALE_KMH,
)


def _season_from_month(month: int) -> int:
    """Map calendar month (1-12) to UCI dataset season encoding (1-4)."""
    # In UCI hour.csv, seasons follow meteorological/astronomical transitions;
    # mapping month matches existing days directly and fills missing night hours consistently.
    if month in (12, 1, 2):
        return 1 if month in (1, 2) else 4
    if month in (3, 4, 5):
        return 1 if month == 3 else 2
    if month in (6, 7, 8):
        return 2 if month == 6 else 3
    return 3 if month == 9 else 4


def load_hourly_grid(csv_path: str | None = None) -> pd.DataFrame:
    """Load UCI hour.csv and reindex onto a complete hourly timestamp grid.

    Reindexing ensures clock-hour lags (e.g., t-24h, t-168h) never shift across
    missing hours (165 gaps exist in 2011-2012, including 2 in the 28-day test set).
    """
    path = RAW_HOUR_CSV if csv_path is None else csv_path
    raw = pd.read_csv(path)
    raw["timestamp"] = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    raw["is_observed"] = True

    # Extract day-level calendar flags (holiday, workingday, season) before reindexing
    day_calendar = (
        raw.groupby("dteday", as_index=False)
        .agg(
            holiday=("holiday", "max"),
            workingday=("workingday", "max"),
            season=("season", "first"),
        )
    )

    full_index = pd.date_range(
        start=raw["timestamp"].min().floor("D"),
        end=raw["timestamp"].max().floor("D") + pd.Timedelta(hours=23),
        freq="h",
    )
    grid = pd.DataFrame({"timestamp": full_index})
    grid = grid.merge(raw, on="timestamp", how="left")

    grid["is_observed"] = grid["is_observed"].notna() & grid["is_observed"].astype("boolean").fillna(False).astype(bool)
    grid["dteday"] = grid["timestamp"].dt.strftime("%Y-%m-%d")
    grid["hr"] = grid["timestamp"].dt.hour.astype(int)
    grid["mnth"] = grid["timestamp"].dt.month.astype(int)
    grid["yr"] = (grid["timestamp"].dt.year - 2011).astype(int)
    # UCI weekday convention: 0 = Sunday, 1 = Monday, ..., 6 = Saturday
    grid["weekday"] = ((grid["timestamp"].dt.dayofweek + 1) % 7).astype(int)

    # Fill day-level calendar metadata for missing hours
    grid = grid.drop(columns=["holiday", "workingday", "season"]).merge(
        day_calendar, on="dteday", how="left"
    )
    grid["holiday"] = grid["holiday"].fillna(0).astype(int)
    grid["workingday"] = (
        grid["workingday"]
        .fillna(((grid["weekday"].isin([1, 2, 3, 4, 5])) & (grid["holiday"] == 0)).astype(int))
        .astype(int)
    )
    grid["season"] = grid["season"].fillna(grid["mnth"].map(_season_from_month)).astype(int)

    # Keep actual observed cnt separate from lag-history grid (0 for unobserved hours)
    grid["cnt_obs"] = grid["cnt"]
    grid["cnt_history"] = grid["cnt"].fillna(0.0)

    # Interpolate weather strictly along time for unobserved night hours so simulated forecasts
    # exist for all 24h in charts; evaluation still uses only is_observed == True rows.
    for col in ["temp", "atemp", "hum", "windspeed"]:
        grid[f"{col}_filled"] = grid[col].interpolate(method="linear", limit_direction="both")
    grid["weathersit_filled"] = (
        grid["weathersit"].ffill().bfill().round().clip(1, 4).astype(int)
    )

    grid = simulate_day_ahead_weather(grid, seed=RANDOM_SEED)
    return grid.sort_values("timestamp").reset_index(drop=True)


def simulate_day_ahead_weather(df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create realistic, noisy 24-hour-ahead weather forecast columns.

    In production, an operator receives a 24h NWP weather forecast at forecast issue time,
    not the ground-truth weather realized the next day. Using raw observed weather directly
    constitutes oracle leakage. We calibrate daily synoptic bias + hourly jitter:
      - Temperature RMSE ~ 1.7 C (daily bias std 1.4 C + hourly std 0.8 C)
      - Humidity RMSE ~ 8.5 pct pts
      - Windspeed RMSE ~ 5.2 km/h
      - Weather state transition matrix (~87% clear, ~76% cloudy, ~69% precip recall)
    """
    out = df.copy()
    rng = np.random.default_rng(seed)

    unique_days = out["dteday"].unique()
    n_days = len(unique_days)
    day_to_idx = {d: i for i, d in enumerate(unique_days)}
    d_idx = out["dteday"].map(day_to_idx).to_numpy()
    n_rows = len(out)

    # Daily synoptic errors + hourly timing jitter (normalized scales)
    daily_temp_err = rng.normal(0.0, 1.4 / TEMP_SCALE_C, size=n_days)[d_idx]
    hourly_temp_err = rng.normal(0.0, 0.8 / TEMP_SCALE_C, size=n_rows)
    out["fcst_temp"] = np.clip(out["temp_filled"] + daily_temp_err + hourly_temp_err, 0.0, 1.0)

    hourly_atemp_err = rng.normal(0.0, 0.9 / ATEMP_SCALE_C, size=n_rows)
    out["fcst_atemp"] = np.clip(
        out["atemp_filled"] + 0.85 * daily_temp_err + hourly_atemp_err, 0.0, 1.0
    )

    daily_hum_err = rng.normal(0.0, 6.5 / HUM_SCALE_PCT, size=n_days)[d_idx]
    hourly_hum_err = rng.normal(0.0, 5.0 / HUM_SCALE_PCT, size=n_rows)
    out["fcst_hum"] = np.clip(out["hum_filled"] + daily_hum_err + hourly_hum_err, 0.0, 1.0)

    daily_wind_err = rng.normal(0.0, 3.8 / WIND_SCALE_KMH, size=n_days)[d_idx]
    hourly_wind_err = rng.normal(0.0, 3.6 / WIND_SCALE_KMH, size=n_rows)
    out["fcst_windspeed"] = np.clip(
        out["windspeed_filled"] + daily_wind_err + hourly_wind_err, 0.0, 1.0
    )

    # Categorical weather state forecast with realistic 24h precipitation uncertainty
    transition_probs = {
        1: [0.87, 0.11, 0.02, 0.00],
        2: [0.16, 0.76, 0.08, 0.00],
        3: [0.06, 0.24, 0.69, 0.01],
        4: [0.00, 0.15, 0.55, 0.30],
    }
    obs_ws = out["weathersit_filled"].to_numpy()
    fcst_ws = np.empty(n_rows, dtype=int)
    u = rng.random(n_rows)
    for i, ws in enumerate(obs_ws):
        probs = transition_probs.get(int(ws), transition_probs[2])
        cum = np.cumsum(probs)
        fcst_ws[i] = int(np.searchsorted(cum, u[i]) + 1)
    out["fcst_weathersit"] = np.clip(fcst_ws, 1, 4)

    # Physical unit convenience columns for plain-language explanations
    out["fcst_temp_c"] = out["fcst_temp"] * TEMP_SCALE_C
    out["fcst_hum_pct"] = out["fcst_hum"] * HUM_SCALE_PCT
    out["fcst_wind_kmh"] = out["fcst_windspeed"] * WIND_SCALE_KMH
    out["obs_temp_c"] = out["temp_filled"] * TEMP_SCALE_C
    out["obs_hum_pct"] = out["hum_filled"] * HUM_SCALE_PCT
    out["obs_wind_kmh"] = out["windspeed_filled"] * WIND_SCALE_KMH

    return out
