"""Tests for data cleaning audit, pre-test EDA summaries, and custom demand predictor."""

from __future__ import annotations

from datetime import date

import numpy as np

from src.eda import compute_data_cleaning_audit, compute_eda_summaries
from src.predictor import predict_custom_scenario, train_custom_predictor_models
from tests.test_explainability import BANNED_RAW_IDENTIFIERS


def test_data_cleaning_audit_and_pretest_eda():
    audit = compute_data_cleaning_audit()
    assert audit["raw_rows"] == 17379
    assert audit["total_nulls_in_raw"] == 0
    assert audit["duplicate_timestamp_rows"] == 0
    assert audit["continuous_grid_rows"] == 17544
    assert audit["missing_clock_hours_filled"] == 165
    assert set(audit["dropped_leakage_columns"]) == {"casual", "registered"}

    eda = compute_eda_summaries()
    assert eda["pretest_observed_rows"] == 16709
    assert len(eda["hourly_profile"]) > 0
    assert len(eda["monthly_trend"]) == 24
    assert len(eda["weather_impact"]) >= 3
    assert "cnt" in eda["correlations"]


def test_custom_predictor_responds_to_weather_and_holiday():
    bundle = train_custom_predictor_models(n_estimators=120)

    clear_workday = predict_custom_scenario(
        models_bundle=bundle,
        target_date=date(2012, 12, 19),
        selected_hour=17,
        temp_c=18.0,
        atemp_c=18.0,
        hum_pct=45.0,
        wind_kmh=10.0,
        weathersit=1,
        holiday=False,
        workingday=True,
    )
    stormy_holiday = predict_custom_scenario(
        models_bundle=bundle,
        target_date=date(2012, 12, 25),
        selected_hour=17,
        temp_c=2.0,
        atemp_c=0.0,
        hum_pct=92.0,
        wind_kmh=35.0,
        weathersit=3,
        holiday=True,
        workingday=False,
    )

    assert len(clear_workday["gbm_hourly"]) == 24
    assert np.all(clear_workday["gbm_hourly"] >= 0.0)
    assert clear_workday["gbm_hourly"].sum() > stormy_holiday["gbm_hourly"].sum()
    assert stormy_holiday["explanation_package"]["uncertainty"]["confidence_level"] == "Low"

    pkg = clear_workday["explanation_package"]
    all_text = " ".join(
        [pkg["day_summary"], pkg["uncertainty"]["summary_text"]]
        + [p["text"] for p in pkg["peak_explanations"]]
        + pkg["recommendation"]["actions"]
    ).lower()
    for bad_tok in BANNED_RAW_IDENTIFIERS:
        assert bad_tok not in all_text, f"Raw token {bad_tok} leaked into custom predictor text"
