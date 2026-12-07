"""Tests verifying explanation faithfulness, plain-language rules, and model-switch behavior."""

from __future__ import annotations

import pandas as pd

from src.data_loader import load_hourly_grid
from src.explainability import build_day_explanation_package, validate_explanation_counterfactuals
from src.features import FULL_FEATURES, build_features
from src.generate_artifacts import compute_comparable_hourly_means
from src.models.baseline import SeasonalBaselineModel
from src.models.gbm_model import LightGBMForecaster


BANNED_RAW_IDENTIFIERS = [
    "lag_168",
    "lag_24",
    "lag_48",
    "lag_336",
    "weathersit",
    "fcst_temp",
    "fcst_hum",
    "workingday",
    "atemp",
    "same_hour_4wk",
]


def test_shap_cohort_decomposition_is_mathematically_exact():
    df = build_features(load_hourly_grid())
    day_ts = pd.Timestamp("2012-12-12")
    hist = df[(df["timestamp"] < day_ts) & (df["is_observed"]) & (df["lag_168"].notna())].tail(3000)
    day_df = df[df["dteday"] == "2012-12-12"].sort_values("hr").reset_index(drop=True)

    gbm = LightGBMForecaster(FULL_FEATURES, n_estimators=80).fit(hist, prepare_explainer=True)
    raw_expl = gbm.explain_day(day_df)

    for i, row in enumerate(day_df.itertuples()):
        key = (int(row.hr), int(row.workingday))
        cohort_pred = gbm._cohort_pred[key]
        sum_contribs = sum(raw_expl["hourly_group_contribs"][i].values())
        expected_diff = float(raw_expl["raw_preds"][i] - cohort_pred)
        assert abs(sum_contribs - expected_diff) < 1e-5


def test_explanations_plain_language_and_faithful_across_models():
    df = build_features(load_hourly_grid())
    day_ts = pd.Timestamp("2012-12-25")  # Christmas Day (holiday)
    hist = df[(df["timestamp"] < day_ts) & (df["is_observed"]) & (df["lag_168"].notna())].tail(3000)
    day_df = df[df["dteday"] == "2012-12-25"].sort_values("hr").reset_index(drop=True)
    comp_means = compute_comparable_hourly_means(hist)

    gbm = LightGBMForecaster(FULL_FEATURES, n_estimators=120).fit(hist, prepare_explainer=True)
    gbm_pkg = build_day_explanation_package(
        day_df, gbm.explain_day(day_df, comp_means), "lightgbm", "LightGBM Regressor"
    )
    assert gbm_pkg["uncertainty"]["confidence_level"] == "Low"

    base = SeasonalBaselineModel("lag_168")
    base_pkg = build_day_explanation_package(
        day_df, base.explain_day(day_df, comp_means), "baseline", "Same Hour Last Week"
    )
    assert gbm_pkg["day_summary"] != base_pkg["day_summary"]
    assert "copying" in base_pkg["day_summary"].lower()

    for pkg in (gbm_pkg, base_pkg):
        all_text = " ".join(
            [pkg["day_summary"], pkg["uncertainty"]["summary_text"]]
            + [p["text"] for p in pkg["peak_explanations"]]
            + pkg["recommendation"]["actions"]
        ).lower()
        for bad_tok in BANNED_RAW_IDENTIFIERS:
            assert bad_tok not in all_text, f"Raw token {bad_tok} leaked into operator text"

    checks_gbm = validate_explanation_counterfactuals(gbm, day_df, hist, gbm_pkg, "lightgbm")
    assert len(checks_gbm) >= 1
    assert all(c["Faithful?"] for c in checks_gbm)

    checks_base = validate_explanation_counterfactuals(base, day_df, hist, base_pkg, "baseline")
    assert all(c["Faithful?"] for c in checks_base)
