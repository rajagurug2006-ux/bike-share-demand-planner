"""Custom scenario demand predictor connected to the trained LightGBM & Ridge models."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.config import (
    ATEMP_SCALE_C,
    HUM_SCALE_PCT,
    TEST_START_DATE,
    TEMP_SCALE_C,
    WIND_SCALE_KMH,
)
from src.data_loader import _season_from_month, load_hourly_grid
from src.explainability import build_day_explanation_package
from src.features import FEATURE_SETS, build_features
from src.generate_artifacts import compute_comparable_hourly_means
from src.models.gbm_model import LightGBMForecaster
from src.models.ridge_model import RidgeForecaster


def train_custom_predictor_models(
    max_depth: int = 6,
    num_leaves: int = 31,
    min_child_samples: int = 25,
    learning_rate: float = 0.05,
    n_estimators: int = 350,
    ridge_alpha: float = 1.0,
) -> dict:
    """Train LightGBM and Ridge models on all pre-test observed rows using calendar+weather features."""
    df = build_features(load_hourly_grid())
    feature_cols = FEATURE_SETS["calendar_weather"]
    train_df = df[(df["dteday"] < TEST_START_DATE) & (df["is_observed"])].copy()

    gbm = LightGBMForecaster(
        feature_cols=feature_cols,
        max_depth=max_depth,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
    ).fit(train_df, prepare_explainer=True)

    ridge = RidgeForecaster(feature_cols=feature_cols, alpha=ridge_alpha).fit(train_df)
    comp_means = compute_comparable_hourly_means(train_df)

    non_hol = train_df[train_df["holiday"] == 0]
    typical_daily_total = float(non_hol.groupby("dteday")["cnt_obs"].sum().tail(90).mean())

    return {
        "gbm": gbm,
        "ridge": ridge,
        "comp_means": comp_means,
        "typical_daily_total": typical_daily_total,
    }


def build_custom_day_frame(
    target_date: date,
    temp_c: float,
    atemp_c: float,
    hum_pct: float,
    wind_kmh: float,
    weathersit: int,
    holiday: bool,
    workingday: bool,
    typical_daily_total: float = 4500.0,
    apply_diurnal_temp_curve: bool = True,
) -> pd.DataFrame:
    """Build a 24-hour feature DataFrame from user-provided forecast inputs."""
    ts = pd.Timestamp(target_date)
    mnth = int(ts.month)
    yr = 1 if ts.year >= 2012 else 0
    # UCI weekday convention: 0 = Sunday, 1 = Monday, ..., 6 = Saturday
    weekday = int((ts.dayofweek + 1) % 7)
    season = _season_from_month(mnth)
    doy = int(ts.dayofyear)

    hrs = np.arange(24, dtype=int)
    if apply_diurnal_temp_curve:
        # Realistic diurnal swing (~±3 C peaking at 15:00, coolest at 03:00) centered on temp_c
        swing = 3.0 * np.sin(2.0 * np.pi * (hrs - 9) / 24.0)
        hr_temps_c = np.clip(temp_c + swing, -5.0, 41.0)
        hr_atemps_c = np.clip(atemp_c + swing, -5.0, 50.0)
    else:
        hr_temps_c = np.full(24, temp_c, dtype=float)
        hr_atemps_c = np.full(24, atemp_c, dtype=float)

    df_day = pd.DataFrame(
        {
            "dteday": [ts.strftime("%Y-%m-%d")] * 24,
            "hr": hrs,
            "weekday": [weekday] * 24,
            "workingday": [1 if (workingday and not holiday) else 0] * 24,
            "holiday": [1 if holiday else 0] * 24,
            "mnth": [mnth] * 24,
            "season": [season] * 24,
            "yr": [yr] * 24,
            "is_weekend": [1 if weekday in (0, 6) else 0] * 24,
            "is_day_before_holiday": [0] * 24,
            "is_day_after_holiday": [0] * 24,
            "hr_sin": np.sin(2 * np.pi * hrs / 24.0),
            "hr_cos": np.cos(2 * np.pi * hrs / 24.0),
            "dow_sin": [np.sin(2 * np.pi * weekday / 7.0)] * 24,
            "dow_cos": [np.cos(2 * np.pi * weekday / 7.0)] * 24,
            "doy_sin": [np.sin(2 * np.pi * doy / 365.25)] * 24,
            "doy_cos": [np.cos(2 * np.pi * doy / 365.25)] * 24,
            "fcst_temp_c": hr_temps_c,
            "fcst_temp": np.clip(hr_temps_c / TEMP_SCALE_C, 0.0, 1.0),
            "fcst_atemp": np.clip(hr_atemps_c / ATEMP_SCALE_C, 0.0, 1.0),
            "fcst_hum_pct": np.full(24, float(hum_pct)),
            "fcst_hum": np.full(24, np.clip(hum_pct / HUM_SCALE_PCT, 0.0, 1.0)),
            "fcst_wind_kmh": np.full(24, float(wind_kmh)),
            "fcst_windspeed": np.full(24, np.clip(wind_kmh / WIND_SCALE_KMH, 0.0, 1.0)),
            "fcst_weathersit": np.full(24, int(weathersit), dtype=int),
            "fcst_is_precip": np.full(24, 1 if int(weathersit) >= 3 else 0, dtype=int),
            # Neutral historical placeholders for uncertainty/context formatting only
            "prev_day_total_cnt": np.full(24, typical_daily_total),
            "recent_7d_vs_28d_ratio": np.ones(24),
            "prev_day_weathersit": np.full(24, int(weathersit), dtype=int),
        }
    )
    return df_day


def predict_custom_scenario(
    models_bundle: dict,
    target_date: date,
    selected_hour: int,
    temp_c: float,
    atemp_c: float,
    hum_pct: float,
    wind_kmh: float,
    weathersit: int,
    holiday: bool,
    workingday: bool,
    apply_diurnal_temp_curve: bool = True,
) -> dict:
    """Predict 24-hour demand, selected-hour demand, and faithful SHAP explanation."""
    df_day = build_custom_day_frame(
        target_date=target_date,
        temp_c=temp_c,
        atemp_c=atemp_c,
        hum_pct=hum_pct,
        wind_kmh=wind_kmh,
        weathersit=weathersit,
        holiday=holiday,
        workingday=workingday,
        typical_daily_total=models_bundle["typical_daily_total"],
        apply_diurnal_temp_curve=apply_diurnal_temp_curve,
    )

    gbm: LightGBMForecaster = models_bundle["gbm"]
    ridge: RidgeForecaster = models_bundle["ridge"]
    comp_means = models_bundle["comp_means"]

    raw_expl = gbm.explain_day(df_day, comp_means)
    pkg = build_day_explanation_package(
        df_day=df_day,
        raw_expl=raw_expl,
        model_key="lightgbm",
        model_label="LightGBM Regressor (Live Custom Prediction)",
    )
    ridge_preds = ridge.predict(df_day)
    gbm_preds = np.asarray(raw_expl["preds"], dtype=float)
    comparable = np.asarray(raw_expl["comparable_hourly"], dtype=float)

    hour_idx = int(selected_hour)
    hour_drivers = sorted(
        raw_expl["hourly_group_contribs"][hour_idx].items(),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )

    return {
        "df_day": df_day,
        "gbm_hourly": gbm_preds,
        "ridge_hourly": ridge_preds,
        "comparable_hourly": comparable,
        "selected_hour": hour_idx,
        "selected_hour_gbm": float(gbm_preds[hour_idx]),
        "selected_hour_ridge": float(ridge_preds[hour_idx]),
        "selected_hour_typical": float(comparable[hour_idx]),
        "selected_hour_drivers": [
            {"driver": g, "delta": round(float(v), 1)}
            for g, v in hour_drivers
            if abs(v) >= 1.0
        ][:4],
        "explanation_package": pkg,
    }
