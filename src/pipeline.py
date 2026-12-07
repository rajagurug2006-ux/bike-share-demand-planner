"""Training, tuning, and rolling 24-hour-ahead evaluation pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED_DIR,
    TEST_END_DATE,
    TEST_START_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
)
from src.data_loader import load_hourly_grid
from src.features import FEATURE_SETS, FULL_FEATURES, build_features
from src.models.baseline import SeasonalBaselineModel
from src.models.gbm_model import LightGBMForecaster
from src.models.ridge_model import RidgeForecaster
from src.models.ts_model import SARIMAXForecaster


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and Bias on valid observed rows."""
    err = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
    }


def _filter_window(train_df: pd.DataFrame, day_ts: pd.Timestamp, window_days: int | None) -> pd.DataFrame:
    if window_days is None:
        return train_df
    cutoff = day_ts - pd.Timedelta(days=window_days)
    return train_df[train_df["timestamp"] >= cutoff]


def run_rolling_gbm(
    df: pd.DataFrame,
    eval_dates: list[str],
    feature_cols: list[str],
    window_days: int | None = None,
    max_depth: int = 6,
    num_leaves: int = 31,
    min_child_samples: int = 25,
    learning_rate: float = 0.05,
    n_estimators: int = 350,
    refit_every_days: int = 1,
) -> tuple[pd.DataFrame, float]:
    """Run rolling 24-hour-ahead LightGBM forecasts over eval_dates."""
    t0 = time.perf_counter()
    preds_list = []
    model: LightGBMForecaster | None = None

    for idx, d in enumerate(eval_dates):
        day_ts = pd.Timestamp(d)
        day_df = df[df["dteday"] == d].sort_values("hr")

        if model is None or (idx % refit_every_days == 0):
            hist = df[
                (df["timestamp"] < day_ts)
                & (df["is_observed"])
                & (df["lag_168"].notna())
            ]
            hist = _filter_window(hist, day_ts, window_days)
            model = LightGBMForecaster(
                feature_cols=feature_cols,
                max_depth=max_depth,
                num_leaves=num_leaves,
                min_child_samples=min_child_samples,
                learning_rate=learning_rate,
                n_estimators=n_estimators,
            ).fit(hist)

        p = model.predict(day_df)
        out_day = day_df[["timestamp", "dteday", "hr", "is_observed", "cnt_obs"]].copy()
        out_day["pred"] = p
        preds_list.append(out_day)

    elapsed = time.perf_counter() - t0
    return pd.concat(preds_list, ignore_index=True), elapsed


def run_rolling_ridge(
    df: pd.DataFrame,
    eval_dates: list[str],
    feature_cols: list[str],
    alpha: float = 10.0,
    window_days: int | None = None,
) -> tuple[pd.DataFrame, float]:
    """Run rolling 24-hour-ahead Ridge Regression forecasts."""
    t0 = time.perf_counter()
    preds_list = []
    for d in eval_dates:
        day_ts = pd.Timestamp(d)
        day_df = df[df["dteday"] == d].sort_values("hr")
        hist = df[
            (df["timestamp"] < day_ts)
            & (df["is_observed"])
            & (df["lag_168"].notna())
            & (df["same_hour_4wk_mean"].notna())
        ]
        hist = _filter_window(hist, day_ts, window_days)
        model = RidgeForecaster(feature_cols=feature_cols, alpha=alpha).fit(hist)
        p = model.predict(day_df)
        out_day = day_df[["timestamp", "dteday", "hr", "is_observed", "cnt_obs"]].copy()
        out_day["pred"] = p
        preds_list.append(out_day)
    elapsed = time.perf_counter() - t0
    return pd.concat(preds_list, ignore_index=True), elapsed


def run_rolling_sarimax(
    df: pd.DataFrame,
    eval_dates: list[str],
    window_days: int = 60,
    order: tuple[int, int, int] = (1, 0, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 24),
    refit_every_days: int = 7,
) -> tuple[pd.DataFrame, float]:
    """Run rolling 24-hour-ahead SARIMAX forecasts with weekly refit and daily Kalman filtering."""
    t0 = time.perf_counter()
    preds_list = []
    model: SARIMAXForecaster | None = None
    for idx, d in enumerate(eval_dates):
        day_ts = pd.Timestamp(d)
        day_df = df[df["dteday"] == d].sort_values("hr")
        hist_grid = df[df["timestamp"] < day_ts].sort_values("timestamp")
        if model is None or (idx % refit_every_days == 0):
            model = SARIMAXForecaster(
                window_days=window_days,
                order=order,
                seasonal_order=seasonal_order,
            ).fit(hist_grid)
        else:
            model.filter_with_latest(hist_grid)
        p = model.predict(day_df)
        out_day = day_df[["timestamp", "dteday", "hr", "is_observed", "cnt_obs"]].copy()
        out_day["pred"] = p
        preds_list.append(out_day)
    elapsed = time.perf_counter() - t0
    return pd.concat(preds_list, ignore_index=True), elapsed


def run_rolling_baseline(
    df: pd.DataFrame, eval_dates: list[str], strategy: str = "lag_168"
) -> tuple[pd.DataFrame, float]:
    """Run rolling 24-hour-ahead seasonal baseline forecasts."""
    t0 = time.perf_counter()
    model = SeasonalBaselineModel(strategy=strategy)
    preds_list = []
    for d in eval_dates:
        day_df = df[df["dteday"] == d].sort_values("hr")
        p = model.predict(day_df)
        out_day = day_df[["timestamp", "dteday", "hr", "is_observed", "cnt_obs"]].copy()
        out_day["pred"] = p
        preds_list.append(out_day)
    elapsed = time.perf_counter() - t0
    return pd.concat(preds_list, ignore_index=True), elapsed


def eval_observed(pred_df: pd.DataFrame) -> dict[str, float]:
    obs = pred_df[pred_df["is_observed"]]
    return compute_metrics(obs["cnt_obs"].to_numpy(), obs["pred"].to_numpy())


def run_tuning_experiments(df: pd.DataFrame, val_dates: list[str]) -> dict:
    """Tune settings strictly on the 28-day pre-test validation period."""
    tuning_log: dict[str, list[dict]] = {
        "history_window": [],
        "feature_set": [],
        "tree_depth_regularization": [],
        "baseline_and_linear_and_sarimax": [],
    }

    # 1. Training History Window (LightGBM, full features, depth=6)
    for w_label, w_days in [("180 days", 180), ("365 days", 365), ("All history (~675 days)", None)]:
        print(f"  [Tuning 1/4] LightGBM window={w_label}...", flush=True)
        pred_df, secs = run_rolling_gbm(
            df, val_dates, FULL_FEATURES, window_days=w_days, max_depth=6, num_leaves=31
        )
        m = eval_observed(pred_df)
        tuning_log["history_window"].append(
            {"setting": w_label, "window_days": w_days, **m, "runtime_sec": round(secs, 2)}
        )

    best_window_entry = min(tuning_log["history_window"], key=lambda x: x["mae"])
    best_window = best_window_entry["window_days"]

    # 2. Feature Set Progression
    for fs_name, cols in FEATURE_SETS.items():
        print(f"  [Tuning 2/4] LightGBM feature_set={fs_name}...", flush=True)
        pred_df, secs = run_rolling_gbm(
            df, val_dates, cols, window_days=best_window, max_depth=6, num_leaves=31
        )
        m = eval_observed(pred_df)
        tuning_log["feature_set"].append(
            {
                "setting": fs_name,
                "n_features": len(cols),
                **m,
                "runtime_sec": round(secs, 2),
            }
        )

    best_fs_entry = min(tuning_log["feature_set"], key=lambda x: x["mae"])
    best_fs_name = best_fs_entry["setting"]
    best_cols = FEATURE_SETS[best_fs_name]

    # 3. Tree Depth & Regularization
    depth_configs = [
        ("Shallow (depth=4, leaves=15, min_child=40)", 4, 15, 40, 0.05, 300),
        ("Balanced (depth=6, leaves=31, min_child=25)", 6, 31, 25, 0.05, 350),
        ("Deep (depth=8, leaves=63, min_child=15)", 8, 63, 15, 0.04, 400),
    ]
    for label, md, nl, mcs, lr, nest in depth_configs:
        print(f"  [Tuning 3/4] LightGBM {label}...", flush=True)
        pred_df, secs = run_rolling_gbm(
            df,
            val_dates,
            best_cols,
            window_days=best_window,
            max_depth=md,
            num_leaves=nl,
            min_child_samples=mcs,
            learning_rate=lr,
            n_estimators=nest,
        )
        m = eval_observed(pred_df)
        tuning_log["tree_depth_regularization"].append(
            {
                "setting": label,
                "max_depth": md,
                "num_leaves": nl,
                "min_child_samples": mcs,
                "learning_rate": lr,
                "n_estimators": nest,
                **m,
                "runtime_sec": round(secs, 2),
            }
        )

    # 4. Baseline, Ridge alpha, and SARIMAX window tuning
    for strat in ["lag_24", "lag_168", "same_hour_4wk_mean"]:
        print(f"  [Tuning 4/4] Baseline {strat}...", flush=True)
        pred_df, secs = run_rolling_baseline(df, val_dates, strategy=strat)
        m = eval_observed(pred_df)
        tuning_log["baseline_and_linear_and_sarimax"].append(
            {"model": "Baseline", "setting": strat, **m, "runtime_sec": round(secs, 3)}
        )

    for alpha in [1.0, 10.0, 100.0]:
        print(f"  [Tuning 4/4] Ridge alpha={alpha}...", flush=True)
        pred_df, secs = run_rolling_ridge(df, val_dates, best_cols, alpha=alpha, window_days=best_window)
        m = eval_observed(pred_df)
        tuning_log["baseline_and_linear_and_sarimax"].append(
            {"model": "Ridge", "setting": f"alpha={alpha}", **m, "runtime_sec": round(secs, 2)}
        )

    for sarimax_w in [45, 60, 90]:
        print(f"  [Tuning 4/4] SARIMAX window={sarimax_w}d...", flush=True)
        pred_df, secs = run_rolling_sarimax(df, val_dates, window_days=sarimax_w)
        m = eval_observed(pred_df)
        tuning_log["baseline_and_linear_and_sarimax"].append(
            {
                "model": "SARIMAX",
                "setting": f"window={sarimax_w}d, (1,0,1)(1,0,0,24)",
                "window_days": sarimax_w,
                **m,
                "runtime_sec": round(secs, 2),
            }
        )

    return tuning_log


def main() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    grid = load_hourly_grid()
    df = build_features(grid)

    all_dates = sorted(df["dteday"].unique())
    val_dates = [d for d in all_dates if VAL_START_DATE <= d <= VAL_END_DATE]
    test_dates = [d for d in all_dates if TEST_START_DATE <= d <= TEST_END_DATE]

    print(f"Validation dates: {val_dates[0]} .. {val_dates[-1]} ({len(val_dates)} days)")
    print(f"Test dates:       {test_dates[0]} .. {test_dates[-1]} ({len(test_dates)} days)")

    print("\nRunning validation tuning experiments...")
    tuning_log = run_tuning_experiments(df, val_dates)
    with open(DATA_PROCESSED_DIR / "tuning_results.json", "w", encoding="utf-8") as f:
        json.dump(tuning_log, f, indent=2)

    for group, rows in tuning_log.items():
        print(f"\n--- Tuning: {group} ---")
        for r in rows:
            print(r)

    # Pick tuned hyperparameters from validation results
    best_win = min(tuning_log["history_window"], key=lambda x: x["mae"])["window_days"]
    best_fs = min(tuning_log["feature_set"], key=lambda x: x["mae"])["setting"]
    best_tree = min(tuning_log["tree_depth_regularization"], key=lambda x: x["mae"])
    best_ridge = min(
        [r for r in tuning_log["baseline_and_linear_and_sarimax"] if r["model"] == "Ridge"],
        key=lambda x: x["mae"],
    )
    best_ridge_alpha = float(best_ridge["setting"].split("=")[1])
    best_sarimax = min(
        [r for r in tuning_log["baseline_and_linear_and_sarimax"] if r["model"] == "SARIMAX"],
        key=lambda x: x["mae"],
    )
    best_sarimax_w = int(best_sarimax["window_days"])

    print(
        f"\nSelected from validation -> LightGBM(window={best_win}, fs={best_fs}, "
        f"depth={best_tree['max_depth']}, leaves={best_tree['num_leaves']}), "
        f"Ridge(alpha={best_ridge_alpha}), SARIMAX(window={best_sarimax_w}d)"
    )

    # Evaluate all 4 models on held-out 28-day test period
    print("\nRunning rolling 24h evaluation on held-out 28-day test set...")
    base_pred, base_sec = run_rolling_baseline(df, test_dates, strategy="lag_168")
    ridge_pred, ridge_sec = run_rolling_ridge(
        df, test_dates, FEATURE_SETS[best_fs], alpha=best_ridge_alpha, window_days=best_win
    )
    sarimax_pred, sarimax_sec = run_rolling_sarimax(df, test_dates, window_days=best_sarimax_w)
    gbm_pred, gbm_sec = run_rolling_gbm(
        df,
        test_dates,
        FEATURE_SETS[best_fs],
        window_days=best_win,
        max_depth=best_tree["max_depth"],
        num_leaves=best_tree["num_leaves"],
        min_child_samples=best_tree["min_child_samples"],
        learning_rate=best_tree["learning_rate"],
        n_estimators=best_tree["n_estimators"],
    )

    # Weather Oracle Sensitivity Check (diagnostic only, NOT a deployed model)
    oracle_df = df.copy()
    oracle_df["fcst_temp"] = oracle_df["temp_filled"]
    oracle_df["fcst_atemp"] = oracle_df["atemp_filled"]
    oracle_df["fcst_hum"] = oracle_df["hum_filled"]
    oracle_df["fcst_windspeed"] = oracle_df["windspeed_filled"]
    oracle_df["fcst_weathersit"] = oracle_df["weathersit_filled"]
    oracle_df["fcst_is_precip"] = (oracle_df["weathersit_filled"] >= 3).astype(int)
    oracle_df["fcst_temp_minus_prev_day"] = oracle_df["temp_filled"] - oracle_df["prev_day_temp"]
    oracle_pred, _ = run_rolling_gbm(
        oracle_df,
        test_dates,
        FEATURE_SETS[best_fs],
        window_days=best_win,
        max_depth=best_tree["max_depth"],
        num_leaves=best_tree["num_leaves"],
        min_child_samples=best_tree["min_child_samples"],
        learning_rate=best_tree["learning_rate"],
        n_estimators=best_tree["n_estimators"],
    )

    comparison = [
        {
            "model_key": "baseline",
            "model_name": "Same Hour Last Week (Baseline)",
            "category": "Simple Baseline",
            **eval_observed(base_pred),
            "runtime_sec": round(base_sec, 3),
            "key_tuning": "Compared t-24h, t-168h, and 4-wk mean; t-168h preserves day-of-week shape.",
        },
        {
            "model_key": "ridge",
            "model_name": "Ridge Regression (Calendar + Lags + Forecast Weather)",
            "category": "Linear Feature Model",
            **eval_observed(ridge_pred),
            "runtime_sec": round(ridge_sec, 2),
            "key_tuning": f"alpha={best_ridge_alpha}, hour x workingday interaction.",
        },
        {
            "model_key": "sarimax",
            "model_name": "SARIMAX (1,0,1)(1,0,0,24) + Exogenous",
            "category": "Classical Time-Series",
            **eval_observed(sarimax_pred),
            "runtime_sec": round(sarimax_sec, 2),
            "key_tuning": f"Sliding {best_sarimax_w}-day window + 24h harmonics & forecast weather.",
        },
        {
            "model_key": "lightgbm",
            "model_name": "LightGBM Regressor (Selected)",
            "category": "Feature-Based Gradient Boosting",
            **eval_observed(gbm_pred),
            "runtime_sec": round(gbm_sec, 2),
            "key_tuning": (
                f"Window={best_win or 'All'}, features={best_fs}, "
                f"depth={best_tree['max_depth']}, leaves={best_tree['num_leaves']}."
            ),
        },
    ]

    summary = {
        "selected_model": "lightgbm",
        "best_config": {
            "window_days": best_win,
            "feature_set": best_fs,
            "max_depth": best_tree["max_depth"],
            "num_leaves": best_tree["num_leaves"],
            "min_child_samples": best_tree["min_child_samples"],
            "learning_rate": best_tree["learning_rate"],
            "n_estimators": best_tree["n_estimators"],
            "ridge_alpha": best_ridge_alpha,
            "sarimax_window_days": best_sarimax_w,
        },
        "comparison": comparison,
        "weather_oracle_sensitivity": {
            "realistic_forecast_weather": eval_observed(gbm_pred),
            "oracle_observed_weather_diagnostic": eval_observed(oracle_pred),
        },
    }

    with open(DATA_PROCESSED_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save combined hourly predictions for test period
    merged = gbm_pred.rename(columns={"pred": "pred_lightgbm"}).copy()
    merged["pred_baseline"] = base_pred["pred"].to_numpy()
    merged["pred_ridge"] = ridge_pred["pred"].to_numpy()
    merged["pred_sarimax"] = sarimax_pred["pred"].to_numpy()
    merged.to_csv(DATA_PROCESSED_DIR / "test_predictions.csv", index=False)

    print("\n=== TEST SET COMPARISON (2012-12-04 to 2012-12-31) ===")
    for row in comparison:
        print(
            f"{row['model_name']:52s} | MAE={row['mae']:6.2f} | RMSE={row['rmse']:6.2f} | "
            f"Time={row['runtime_sec']:6.2f}s"
        )
    print("\nWeather Oracle Sensitivity (Diagnostic):", summary["weather_oracle_sensitivity"])


if __name__ == "__main__":
    main()
