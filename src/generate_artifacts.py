"""Generate precomputed faithful explanations, counterfactual checks, and calibrated uncertainty."""

from __future__ import annotations

import json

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
from src.explainability import (
    build_day_explanation_package,
    validate_explanation_counterfactuals,
)
from src.features import FEATURE_SETS, build_features
from src.models.baseline import SeasonalBaselineModel
from src.models.gbm_model import LightGBMForecaster
from src.models.ridge_model import RidgeForecaster
from src.models.ts_model import SARIMAXForecaster
from src.pipeline import (
    _filter_window,
    run_rolling_baseline,
    run_rolling_gbm,
    run_rolling_ridge,
    run_rolling_sarimax,
)


def compute_pretest_regime_mae(df: pd.DataFrame, val_pred_df: pd.DataFrame) -> tuple[float, float]:
    """Calibrate normal vs unusual hourly MAE strictly on the pre-test validation set."""
    merged = val_pred_df.merge(
        df[
            [
                "timestamp",
                "holiday",
                "is_day_before_holiday",
                "is_day_after_holiday",
                "fcst_weathersit",
                "fcst_wind_kmh",
                "fcst_temp_c",
            ]
        ],
        on="timestamp",
        how="left",
    )
    obs = merged[merged["is_observed"]].copy()
    abs_err = np.abs(obs["pred"].to_numpy() - obs["cnt_obs"].to_numpy())
    unusual_mask = (
        (obs["holiday"] == 1)
        | (obs["is_day_before_holiday"] == 1)
        | (obs["is_day_after_holiday"] == 1)
        | (obs["fcst_weathersit"] >= 3)
        | (obs["fcst_wind_kmh"] >= 30.0)
        | (obs["fcst_temp_c"] <= 4.0)
    ).to_numpy()
    normal_mae = float(abs_err[~unusual_mask].mean()) if (~unusual_mask).any() else float(abs_err.mean())
    unusual_mae = float(abs_err[unusual_mask].mean()) if unusual_mask.any() else float(normal_mae * 1.6)
    return normal_mae, max(unusual_mae, normal_mae * 1.25)


def compute_comparable_hourly_means(train_df: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Compute recent 90-day non-holiday mean rentals by (hr, workingday) strictly from train_df."""
    non_hol = train_df[train_df["holiday"] == 0]
    if non_hol["timestamp"].nunique() > 90 * 24:
        cutoff = non_hol["timestamp"].max() - pd.Timedelta(days=90)
        non_hol = non_hol[non_hol["timestamp"] >= cutoff]
    means = non_hol.groupby(["hr", "workingday"])["cnt_obs"].mean()
    return {(int(hr), int(wd)): float(v) for (hr, wd), v in means.items()}


def main() -> None:
    with open(DATA_PROCESSED_DIR / "model_comparison.json", "r", encoding="utf-8") as f:
        comp = json.load(f)
    cfg = comp["best_config"]
    feature_cols = FEATURE_SETS[cfg["feature_set"]]

    grid = load_hourly_grid()
    df = build_features(grid)
    all_dates = sorted(df["dteday"].unique())
    val_dates = [d for d in all_dates if VAL_START_DATE <= d <= VAL_END_DATE]
    test_dates = [d for d in all_dates if TEST_START_DATE <= d <= TEST_END_DATE]

    # Calibrate regime uncertainty strictly from pre-test validation residuals per model
    print("Calibrating regime uncertainty bands on pre-test validation set...", flush=True)
    val_gbm, _ = run_rolling_gbm(
        df,
        val_dates,
        feature_cols,
        window_days=cfg["window_days"],
        max_depth=cfg["max_depth"],
        num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        learning_rate=cfg["learning_rate"],
        n_estimators=cfg["n_estimators"],
    )
    val_ridge, _ = run_rolling_ridge(
        df, val_dates, feature_cols, alpha=cfg["ridge_alpha"], window_days=cfg["window_days"]
    )
    val_base, _ = run_rolling_baseline(df, val_dates, strategy="lag_168")
    val_sarimax, _ = run_rolling_sarimax(df, val_dates, window_days=cfg["sarimax_window_days"])

    regime_bands = {
        "lightgbm": compute_pretest_regime_mae(df, val_gbm),
        "ridge": compute_pretest_regime_mae(df, val_ridge),
        "sarimax": compute_pretest_regime_mae(df, val_sarimax),
        "baseline": compute_pretest_regime_mae(df, val_base),
    }

    explanations_by_date: dict[str, dict] = {}
    sarimax_model: SARIMAXForecaster | None = None

    print("Generating faithful explanations & counterfactual checks for 28 test days...", flush=True)
    for idx, d in enumerate(test_dates):
        day_ts = pd.Timestamp(d)
        day_df = df[df["dteday"] == d].sort_values("hr").reset_index(drop=True)
        hist = df[(df["timestamp"] < day_ts) & (df["is_observed"]) & (df["lag_168"].notna())]
        hist_win = _filter_window(hist, day_ts, cfg["window_days"])
        comp_means = compute_comparable_hourly_means(hist)

        # 1. LightGBM + SHAP TreeExplainer
        gbm = LightGBMForecaster(
            feature_cols=feature_cols,
            max_depth=cfg["max_depth"],
            num_leaves=cfg["num_leaves"],
            min_child_samples=cfg["min_child_samples"],
            learning_rate=cfg["learning_rate"],
            n_estimators=cfg["n_estimators"],
        ).fit(hist_win, prepare_explainer=True)
        gbm_raw_expl = gbm.explain_day(day_df, comp_means)
        gbm_pkg = build_day_explanation_package(
            day_df,
            gbm_raw_expl,
            "lightgbm",
            "LightGBM Regressor (Selected)",
            *regime_bands["lightgbm"],
        )
        gbm_pkg["counterfactual_checks"] = validate_explanation_counterfactuals(
            gbm, day_df, hist_win, gbm_pkg, "lightgbm"
        )

        # 2. Ridge Regression
        ridge = RidgeForecaster(feature_cols=feature_cols, alpha=cfg["ridge_alpha"]).fit(hist_win)
        ridge_raw_expl = ridge.explain_day(day_df, comp_means)
        ridge_pkg = build_day_explanation_package(
            day_df,
            ridge_raw_expl,
            "ridge",
            "Ridge Regression",
            *regime_bands["ridge"],
        )
        ridge_pkg["counterfactual_checks"] = validate_explanation_counterfactuals(
            ridge, day_df, hist_win, ridge_pkg, "ridge"
        )

        # 3. SARIMAX
        hist_grid = df[df["timestamp"] < day_ts].sort_values("timestamp")
        if sarimax_model is None or (idx % 7 == 0):
            sarimax_model = SARIMAXForecaster(window_days=cfg["sarimax_window_days"]).fit(hist_grid)
        else:
            sarimax_model.filter_with_latest(hist_grid)
        sarimax_raw_expl = sarimax_model.explain_day(day_df, comp_means)
        sarimax_pkg = build_day_explanation_package(
            day_df,
            sarimax_raw_expl,
            "sarimax",
            "SARIMAX (1,0,1)(1,0,0,24)",
            *regime_bands["sarimax"],
        )
        sarimax_pkg["counterfactual_checks"] = validate_explanation_counterfactuals(
            sarimax_model, day_df, hist_win, sarimax_pkg, "sarimax"
        )

        # 4. Same Hour Last Week Baseline
        base = SeasonalBaselineModel(strategy="lag_168")
        base_raw_expl = base.explain_day(day_df, comp_means)
        base_pkg = build_day_explanation_package(
            day_df,
            base_raw_expl,
            "baseline",
            "Same Hour Last Week (Baseline)",
            *regime_bands["baseline"],
        )
        base_pkg["counterfactual_checks"] = validate_explanation_counterfactuals(
            base, day_df, hist_win, base_pkg, "baseline"
        )

        explanations_by_date[d] = {
            "lightgbm": gbm_pkg,
            "ridge": ridge_pkg,
            "sarimax": sarimax_pkg,
            "baseline": base_pkg,
        }
        print(f"  Explained {d} ({idx + 1}/{len(test_dates)})", flush=True)

    with open(DATA_PROCESSED_DIR / "test_explanations.json", "w", encoding="utf-8") as f:
        json.dump(explanations_by_date, f, indent=2)

    with open(DATA_PROCESSED_DIR / "regime_uncertainty.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                k: {"normal_mae": round(v[0], 2), "unusual_mae": round(v[1], 2)}
                for k, v in regime_bands.items()
            },
            f,
            indent=2,
        )
    print("Saved test_explanations.json and regime_uncertainty.json.")


if __name__ == "__main__":
    main()
