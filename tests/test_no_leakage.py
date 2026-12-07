"""Tests verifying zero future leakage and exact clock-hour lag alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import load_hourly_grid
from src.features import FEATURE_SETS, FORBIDDEN_ORACLE_COLUMNS, FULL_FEATURES, build_features


def test_no_forbidden_oracle_columns_in_features():
    for name, cols in FEATURE_SETS.items():
        overlap = set(cols) & FORBIDDEN_ORACLE_COLUMNS
        assert not overlap, f"Forbidden oracle columns in {name}: {overlap}"


def test_day_ahead_weather_is_noisy_and_valid():
    grid = load_hourly_grid()
    # Day-ahead forecast must differ from realized actual weather (no oracle copy)
    assert not np.allclose(grid["fcst_temp"], grid["temp_filled"])
    assert not np.allclose(grid["fcst_hum"], grid["hum_filled"])
    assert (grid["fcst_weathersit"] != grid["weathersit_filled"]).mean() > 0.05
    assert grid["fcst_temp"].between(0.0, 1.0).all()
    assert grid["fcst_hum"].between(0.0, 1.0).all()
    assert grid["fcst_windspeed"].between(0.0, 1.0).all()
    assert grid["fcst_weathersit"].isin([1, 2, 3, 4]).all()


def test_clock_hour_lags_survive_missing_hours():
    grid = load_hourly_grid()
    df = build_features(grid)
    # 2012-12-24 is missing hr=4; verify 2012-12-25 hr=5 still aligns lag_24 to 2012-12-24 hr=5
    row_dec25_h5 = df[(df["dteday"] == "2012-12-25") & (df["hr"] == 5)].iloc[0]
    row_dec24_h5 = df[(df["dteday"] == "2012-12-24") & (df["hr"] == 5)].iloc[0]
    assert row_dec25_h5["lag_24"] == row_dec24_h5["cnt_history"]

    row_dec25_h4 = df[(df["dteday"] == "2012-12-25") & (df["hr"] == 4)].iloc[0]
    # Dec 24 hr=4 was unobserved -> cnt_history is 0.0
    assert row_dec25_h4["lag_24"] == 0.0


def test_future_target_perturbation_causes_zero_feature_leakage():
    grid_orig = load_hourly_grid()
    df_orig = build_features(grid_orig)

    grid_mod = grid_orig.copy()
    mask_future = grid_mod["dteday"] >= "2012-12-15"
    grid_mod.loc[mask_future, "cnt_history"] = 9999.0
    grid_mod.loc[mask_future, "cnt_obs"] = 9999.0
    df_mod = build_features(grid_mod)

    # All features on 2012-12-15 must remain identical despite massive target perturbation on >= 2012-12-15
    sub_orig = df_orig[df_orig["dteday"] == "2012-12-15"][FULL_FEATURES].reset_index(drop=True)
    sub_mod = df_mod[df_mod["dteday"] == "2012-12-15"][FULL_FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(sub_orig, sub_mod)
