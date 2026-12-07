"""Exploratory Data Analysis (EDA) and data cleaning audit utilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ATEMP_SCALE_C,
    DATA_PROCESSED_DIR,
    HUM_SCALE_PCT,
    RAW_HOUR_CSV,
    SEASON_NAMES,
    TEST_START_DATE,
    TEMP_SCALE_C,
    VAL_START_DATE,
    WEATHER_LABELS,
    WEEKDAY_NAMES,
    WIND_SCALE_KMH,
)
from src.data_loader import load_hourly_grid


def compute_data_cleaning_audit(raw_path: Path | None = None) -> dict:
    """Audit raw UCI hour.csv and the cleaned continuous-clock hourly grid."""
    path = RAW_HOUR_CSV if raw_path is None else raw_path
    raw = pd.read_csv(path)
    grid = load_hourly_grid(str(path))

    null_counts = {col: int(cnt) for col, cnt in raw.isna().sum().items()}
    dup_count = int(raw.duplicated(subset=["dteday", "hr"]).sum())

    q1 = float(raw["cnt"].quantile(0.25))
    q3 = float(raw["cnt"].quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    n_outliers = int((raw["cnt"] > upper_fence).sum())

    train_rows = int((grid["dteday"] < VAL_START_DATE).sum())
    val_rows = int(((grid["dteday"] >= VAL_START_DATE) & (grid["dteday"] < TEST_START_DATE)).sum())
    test_rows = int((grid["dteday"] >= TEST_START_DATE).sum())

    return {
        "raw_rows": int(len(raw)),
        "raw_cols": int(raw.shape[1]),
        "total_nulls_in_raw": int(sum(null_counts.values())),
        "duplicate_timestamp_rows": dup_count,
        "continuous_grid_rows": int(len(grid)),
        "missing_clock_hours_filled": int((~grid["is_observed"]).sum()),
        "date_start": str(raw["dteday"].min()),
        "date_end": str(raw["dteday"].max()),
        "target_stats": {
            "min": float(raw["cnt"].min()),
            "q25": q1,
            "median": float(raw["cnt"].median()),
            "mean": round(float(raw["cnt"].mean()), 2),
            "q75": q3,
            "max": float(raw["cnt"].max()),
            "std": round(float(raw["cnt"].std()), 2),
            "iqr_upper_fence": round(upper_fence, 2),
            "high_demand_outlier_hours": n_outliers,
        },
        "splits": {
            "train_end": "2012-11-05",
            "val_range": f"{VAL_START_DATE} to 2012-12-03",
            "test_range": f"{TEST_START_DATE} to 2012-12-31",
            "train_grid_hours": train_rows,
            "val_grid_hours": val_rows,
            "test_grid_hours": test_rows,
        },
        "dropped_leakage_columns": ["casual", "registered"],
    }


def prepare_pretest_eda_frame(raw_path: Path | None = None) -> pd.DataFrame:
    """Return observed pre-test records enriched with physical units for leak-free EDA."""
    path = RAW_HOUR_CSV if raw_path is None else raw_path
    raw = pd.read_csv(path)
    pretest = raw[raw["dteday"] < TEST_START_DATE].copy()
    pretest["temp_c"] = pretest["temp"] * TEMP_SCALE_C
    pretest["atemp_c"] = pretest["atemp"] * ATEMP_SCALE_C
    pretest["hum_pct"] = pretest["hum"] * HUM_SCALE_PCT
    pretest["wind_kmh"] = pretest["windspeed"] * WIND_SCALE_KMH
    pretest["year_label"] = pretest["yr"].map({0: "2011", 1: "2012"})
    pretest["day_schedule"] = np.where(
        pretest["holiday"] == 1,
        "Public Holiday",
        np.where(pretest["workingday"] == 1, "Workday (Mon-Fri)", "Weekend"),
    )
    pretest["weather_label"] = pretest["weathersit"].map(WEATHER_LABELS)
    pretest["season_label"] = pretest["season"].map(SEASON_NAMES)
    pretest["weekday_label"] = pretest["weekday"].map(WEEKDAY_NAMES)
    return pretest


def compute_eda_summaries(raw_path: Path | None = None) -> dict:
    """Compute summary tables for EDA charts (strictly on pre-test data)."""
    df = prepare_pretest_eda_frame(raw_path)

    hourly_profile = (
        df.groupby(["hr", "day_schedule"], as_index=False)["cnt"]
        .agg(mean_cnt="mean", median_cnt="median", count="count")
        .sort_values(["day_schedule", "hr"])
    )

    monthly_trend = (
        df.groupby(["year_label", "mnth"], as_index=False)["cnt"]
        .agg(mean_cnt="mean", total_cnt="sum")
        .sort_values(["year_label", "mnth"])
    )

    weather_impact = (
        df.groupby(["weathersit", "weather_label"], as_index=False)["cnt"]
        .agg(mean_cnt="mean", median_cnt="median", hours="count")
        .sort_values("weathersit")
    )

    df["temp_bin_c"] = (df["temp_c"] // 4) * 4
    temp_curve = (
        df.groupby("temp_bin_c", as_index=False)["cnt"]
        .agg(mean_cnt="mean", hours="count")
        .sort_values("temp_bin_c")
    )
    temp_curve = temp_curve[temp_curve["hours"] >= 25]

    corr_cols = ["cnt", "temp_c", "atemp_c", "hum_pct", "wind_kmh", "hr", "workingday", "holiday", "yr"]
    corr_df = df[corr_cols].corr(numeric_only=True).round(3)

    return {
        "pretest_observed_rows": int(len(df)),
        "hourly_profile": hourly_profile.to_dict(orient="records"),
        "monthly_trend": monthly_trend.to_dict(orient="records"),
        "weather_impact": weather_impact.to_dict(orient="records"),
        "temp_curve": temp_curve.to_dict(orient="records"),
        "correlations": corr_df.to_dict(),
    }


def save_cleaned_and_eda_artifacts(output_dir: Path | None = None) -> tuple[Path, Path]:
    """Persist cleaned hourly dataset and EDA summary JSON to data/processed."""
    out_dir = DATA_PROCESSED_DIR if output_dir is None else output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = load_hourly_grid()
    clean_cols = [
        "timestamp",
        "dteday",
        "hr",
        "yr",
        "mnth",
        "season",
        "weekday",
        "holiday",
        "workingday",
        "is_observed",
        "cnt_obs",
        "obs_temp_c",
        "obs_hum_pct",
        "obs_wind_kmh",
        "weathersit_filled",
        "fcst_temp_c",
        "fcst_hum_pct",
        "fcst_wind_kmh",
        "fcst_weathersit",
    ]
    clean_path = out_dir / "cleaned_hourly_data.csv"
    grid[clean_cols].to_csv(clean_path, index=False)

    summary = {
        "audit": compute_data_cleaning_audit(),
        "eda": compute_eda_summaries(),
    }
    eda_path = out_dir / "eda_summary.json"
    with open(eda_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return clean_path, eda_path


if __name__ == "__main__":
    c_path, e_path = save_cleaned_and_eda_artifacts()
    print(f"Saved cleaned dataset to {c_path}")
    print(f"Saved EDA summary to {e_path}")
