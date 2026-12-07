"""Strictly leakage-free feature engineering for 24-hour-ahead hourly forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Feature subsets used in hyperparameter & feature-set tuning (Requirement 4)
CALENDAR_WEATHER_FEATURES = [
    "hr",
    "weekday",
    "workingday",
    "holiday",
    "mnth",
    "season",
    "yr",
    "is_weekend",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "hr_sin",
    "hr_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "fcst_temp",
    "fcst_atemp",
    "fcst_hum",
    "fcst_windspeed",
    "fcst_weathersit",
    "fcst_is_precip",
]

BASIC_LAG_FEATURES = CALENDAR_WEATHER_FEATURES + [
    "lag_24",
    "lag_48",
    "lag_168",
    "prev_day_temp",
    "prev_day_hum",
    "prev_day_weathersit",
    "fcst_temp_minus_prev_day",
]

FULL_FEATURES = BASIC_LAG_FEATURES + [
    "lag_336",
    "same_hour_4wk_mean",
    "same_daytype_hour_4wk_median",
    "prev_day_total_cnt",
    "recent_7d_daily_mean",
    "recent_7d_vs_28d_ratio",
]

FEATURE_SETS = {
    "calendar_weather": CALENDAR_WEATHER_FEATURES,
    "basic_lags": BASIC_LAG_FEATURES,
    "full_features": FULL_FEATURES,
}

# Mapping from low-level model columns to operator-facing plain-language driver groups.
# No raw feature names (e.g., hum, lag_168) are ever exposed to the operator.
FEATURE_GROUP_MAP = {
    "fcst_temp": "Forecasted temperature",
    "fcst_atemp": "Forecasted temperature",
    "fcst_temp_minus_prev_day": "Forecasted temperature",
    "fcst_weathersit": "Forecasted rain / sky conditions",
    "fcst_is_precip": "Forecasted rain / sky conditions",
    "fcst_hum": "Forecasted humidity & wind",
    "fcst_windspeed": "Forecasted humidity & wind",
    "prev_day_temp": "Yesterday's weather carryover",
    "prev_day_hum": "Yesterday's weather carryover",
    "prev_day_weathersit": "Yesterday's weather carryover",
    "lag_24": "Recent ridership momentum",
    "lag_48": "Recent ridership momentum",
    "lag_168": "Recent ridership momentum",
    "lag_336": "Recent ridership momentum",
    "same_hour_4wk_mean": "Recent ridership momentum",
    "same_daytype_hour_4wk_median": "Recent ridership momentum",
    "prev_day_total_cnt": "Recent ridership momentum",
    "recent_7d_daily_mean": "Recent ridership momentum",
    "recent_7d_vs_28d_ratio": "Recent ridership momentum",
    "holiday": "Holiday & adjacent-day schedule",
    "is_day_before_holiday": "Holiday & adjacent-day schedule",
    "is_day_after_holiday": "Holiday & adjacent-day schedule",
    "hr": "Time-of-day & weekday pattern",
    "hr_sin": "Time-of-day & weekday pattern",
    "hr_cos": "Time-of-day & weekday pattern",
    "weekday": "Time-of-day & weekday pattern",
    "workingday": "Time-of-day & weekday pattern",
    "is_weekend": "Time-of-day & weekday pattern",
    "dow_sin": "Time-of-day & weekday pattern",
    "dow_cos": "Time-of-day & weekday pattern",
    "mnth": "Seasonal & year-over-year level",
    "season": "Seasonal & year-over-year level",
    "yr": "Seasonal & year-over-year level",
    "doy_sin": "Seasonal & year-over-year level",
    "doy_cos": "Seasonal & year-over-year level",
}

FORBIDDEN_ORACLE_COLUMNS = {
    "cnt",
    "cnt_obs",
    "cnt_history",
    "casual",
    "registered",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "weathersit",
    "temp_filled",
    "atemp_filled",
    "hum_filled",
    "windspeed_filled",
    "weathersit_filled",
    "obs_temp_c",
    "obs_hum_pct",
    "obs_wind_kmh",
}


def build_features(grid: pd.DataFrame) -> pd.DataFrame:
    """Construct all 24-hour-ahead forecast features on a complete hourly grid.

    Every historical demand and observed weather feature uses lags >= 24 hours
    (strictly <= D-1 23:00 for any target hour on day D).
    """
    df = grid.sort_values("timestamp").copy()

    # Deterministic calendar features
    df["is_weekend"] = df["weekday"].isin([0, 6]).astype(int)
    df["hr_sin"] = np.sin(2 * np.pi * df["hr"] / 24.0)
    df["hr_cos"] = np.cos(2 * np.pi * df["hr"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["weekday"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["weekday"] / 7.0)
    doy = df["timestamp"].dt.dayofyear.to_numpy()
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # Published holiday calendar adjacency (day-level deterministic schedule)
    daily_cal = df.groupby("dteday", as_index=False)["holiday"].max().sort_values("dteday")
    daily_cal["is_day_before_holiday"] = daily_cal["holiday"].shift(-1, fill_value=0).astype(int)
    daily_cal["is_day_after_holiday"] = daily_cal["holiday"].shift(1, fill_value=0).astype(int)
    df = df.merge(
        daily_cal[["dteday", "is_day_before_holiday", "is_day_after_holiday"]],
        on="dteday",
        how="left",
    )

    # Forecasted weather features + yesterday's observed weather (strictly >= 24h lag)
    df["fcst_is_precip"] = (df["fcst_weathersit"] >= 3).astype(int)
    df["prev_day_temp"] = df["temp_filled"].shift(24)
    df["prev_day_hum"] = df["hum_filled"].shift(24)
    df["prev_day_weathersit"] = df["weathersit_filled"].shift(24)
    df["fcst_temp_minus_prev_day"] = df["fcst_temp"] - df["prev_day_temp"]

    # Strictly past hourly ridership lags (>= 24h)
    df["lag_24"] = df["cnt_history"].shift(24)
    df["lag_48"] = df["cnt_history"].shift(48)
    df["lag_168"] = df["cnt_history"].shift(168)
    df["lag_336"] = df["cnt_history"].shift(336)
    lag_504 = df["cnt_history"].shift(504)
    lag_672 = df["cnt_history"].shift(672)
    df["same_hour_4wk_mean"] = pd.concat(
        [df["lag_168"], df["lag_336"], lag_504, lag_672], axis=1
    ).mean(axis=1)

    # Comparable cohort rolling median (same hour & workingday, strictly prior days)
    df["same_daytype_hour_4wk_median"] = (
        df.groupby(["hr", "workingday"])["cnt_history"]
        .transform(lambda s: s.shift(1).rolling(20, min_periods=1).median())
    )

    # Daily momentum features strictly from days <= D-1
    daily_totals = (
        df.groupby("dteday", as_index=False)["cnt_history"]
        .sum()
        .rename(columns={"cnt_history": "daily_total"})
        .sort_values("dteday")
    )
    daily_totals["prev_day_total_cnt"] = daily_totals["daily_total"].shift(1)
    daily_totals["recent_7d_daily_mean"] = (
        daily_totals["daily_total"].shift(1).rolling(7, min_periods=1).mean()
    )
    recent_28d_mean = daily_totals["daily_total"].shift(1).rolling(28, min_periods=1).mean()
    daily_totals["recent_7d_vs_28d_ratio"] = (
        daily_totals["recent_7d_daily_mean"] / np.maximum(recent_28d_mean, 1.0)
    )
    df = df.merge(
        daily_totals[
            [
                "dteday",
                "prev_day_total_cnt",
                "recent_7d_daily_mean",
                "recent_7d_vs_28d_ratio",
            ]
        ],
        on="dteday",
        how="left",
    )

    # Verify zero forbidden oracle columns appear in any active feature list
    for fs_name, cols in FEATURE_SETS.items():
        overlap = set(cols) & FORBIDDEN_ORACLE_COLUMNS
        if overlap:
            raise ValueError(f"Leakage detected in feature set {fs_name}: {overlap}")

    return df
