"""Classical time-series SARIMAX forecaster with daily seasonality and exogenous covariates."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.features import FEATURE_GROUP_MAP


def _build_sarimax_exog(df: pd.DataFrame) -> pd.DataFrame:
    """Build compact exogenous matrix capturing work/weekend hourly shapes and forecast weather."""
    exog = pd.DataFrame(index=df.index)
    hr_rad = 2.0 * np.pi * df["hr"].to_numpy(dtype=float) / 24.0
    wd = df["workingday"].to_numpy(dtype=float)

    for k in (1, 2):
        s = np.sin(k * hr_rad)
        c = np.cos(k * hr_rad)
        exog[f"hr_sin_{k}"] = s
        exog[f"hr_cos_{k}"] = c
        exog[f"hr_sin_{k}_wd"] = s * wd
        exog[f"hr_cos_{k}_wd"] = c * wd

    exog["workingday"] = wd
    exog["holiday"] = df["holiday"].to_numpy(dtype=float)
    exog["fcst_temp"] = df["fcst_temp"].to_numpy(dtype=float)
    exog["fcst_hum"] = df["fcst_hum"].to_numpy(dtype=float)
    exog["fcst_windspeed"] = df["fcst_windspeed"].to_numpy(dtype=float)
    exog["fcst_is_precip"] = df["fcst_is_precip"].to_numpy(dtype=float)
    return exog


_EXOG_GROUP_MAP = {
    "workingday": "Time-of-day & weekday pattern",
    "holiday": "Holiday & adjacent-day schedule",
    "fcst_temp": "Forecasted temperature",
    "fcst_hum": "Forecasted humidity & wind",
    "fcst_windspeed": "Forecasted humidity & wind",
    "fcst_is_precip": "Forecasted rain / sky conditions",
}


class SARIMAXForecaster:
    """Classical SARIMAX(1,0,1)(1,0,0,24) model on a recent continuous hourly window."""

    def __init__(
        self,
        window_days: int = 60,
        order: tuple[int, int, int] = (1, 0, 1),
        seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 24),
        maxiter: int = 25,
    ):
        self.window_days = window_days
        self.order = order
        self.seasonal_order = seasonal_order
        self.maxiter = maxiter
        self.result = None
        self.exog_cols: list[str] = []
        self._cohort_exog_mean: dict[tuple[int, int], np.ndarray] = {}
        self._global_exog_mean: np.ndarray | None = None
        self._exog_betas: np.ndarray | None = None

    def _update_cohort_stats(self, sub: pd.DataFrame, exog: pd.DataFrame) -> None:
        non_hol = sub[sub["holiday"] == 0]
        exog_non_hol = exog.loc[non_hol.index].to_numpy(dtype=float)
        self._global_exog_mean = exog_non_hol.mean(axis=0)
        self._cohort_exog_mean = {}
        keys = non_hol[["hr", "workingday"]].reset_index(drop=True)
        for (hr, wd), idx in keys.groupby(["hr", "workingday"]).groups.items():
            self._cohort_exog_mean[(int(hr), int(wd))] = exog_non_hol[list(idx)].mean(axis=0)

    def fit(self, grid_before_day: pd.DataFrame) -> "SARIMAXForecaster":
        """Fit SARIMAX parameters on the trailing `window_days` of the continuous hourly grid."""
        n_hours = self.window_days * 24
        sub = grid_before_day.tail(n_hours).copy()
        y = sub["cnt_history"].to_numpy(dtype=float)
        exog = _build_sarimax_exog(sub)
        self.exog_cols = list(exog.columns)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = SARIMAX(
                y,
                exog=exog.to_numpy(dtype=float),
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self.result = mod.fit(disp=False, maxiter=self.maxiter)

        self._exog_betas = self.result.params[: len(self.exog_cols)]
        self._update_cohort_stats(sub, exog)
        return self

    def filter_with_latest(self, grid_before_day: pd.DataFrame) -> "SARIMAXForecaster":
        """Update Kalman filter state through D-1 23:00 keeping learned parameters fixed."""
        assert self.result is not None
        n_hours = self.window_days * 24
        sub = grid_before_day.tail(n_hours).copy()
        y = sub["cnt_history"].to_numpy(dtype=float)
        exog = _build_sarimax_exog(sub)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = SARIMAX(
                y,
                exog=exog[self.exog_cols].to_numpy(dtype=float),
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            self.result = mod.filter(self.result.params)
        self._update_cohort_stats(sub, exog)
        return self

    def predict(self, df_day: pd.DataFrame) -> np.ndarray:
        assert self.result is not None
        exog_fut = _build_sarimax_exog(df_day)[self.exog_cols].to_numpy(dtype=float)
        fcst = self.result.forecast(steps=len(df_day), exog=exog_fut)
        return np.clip(np.asarray(fcst, dtype=float), 0.0, None)

    def explain_day(
        self, df_day: pd.DataFrame, comparable_hourly_means: dict[tuple[int, int], float]
    ) -> dict:
        """Decompose SARIMAX into exogenous drivers + AR/seasonal carryover dynamics."""
        assert self.result is not None and self._exog_betas is not None
        exog_fut = _build_sarimax_exog(df_day)[self.exog_cols].to_numpy(dtype=float)
        raw_preds = np.asarray(self.result.forecast(steps=len(df_day), exog=exog_fut), dtype=float)
        preds = np.clip(raw_preds, 0.0, None)

        exog_level = exog_fut @ self._exog_betas
        ar_seasonal_residual = raw_preds - exog_level

        hourly_groups: list[dict[str, float]] = []
        ref_vals = np.empty(len(df_day), dtype=float)
        daily_totals: dict[str, float] = {}

        for i, row in enumerate(df_day.itertuples()):
            key = (int(row.hr), int(row.workingday))
            typ_total = comparable_hourly_means.get(key, float(preds.mean()))
            ref_vals[i] = typ_total

            cohort_x = self._cohort_exog_mean.get(key, self._global_exog_mean)
            diff_x = (exog_fut[i] - cohort_x) * self._exog_betas

            grouped: dict[str, float] = {}
            exog_sum = 0.0
            for val, col in zip(diff_x, self.exog_cols):
                if col.startswith("hr_"):
                    grp = "Time-of-day & weekday pattern"
                else:
                    grp = _EXOG_GROUP_MAP.get(col, FEATURE_GROUP_MAP.get(col, "Time-of-day & weekday pattern"))
                grouped[grp] = grouped.get(grp, 0.0) + float(val)
                exog_sum += float(val)

            total_delta = float(preds[i] - typ_total)
            ar_contrib = total_delta - exog_sum
            grouped["Recent ridership momentum"] = grouped.get("Recent ridership momentum", 0.0) + ar_contrib

            for grp, v in grouped.items():
                daily_totals[grp] = daily_totals.get(grp, 0.0) + v
            hourly_groups.append(grouped)

        return {
            "preds": preds,
            "raw_preds": raw_preds,
            "ar_seasonal_component": ar_seasonal_residual,
            "comparable_hourly": ref_vals,
            "hourly_group_contribs": hourly_groups,
            "daily_group_contribs": daily_totals,
            "model_kind": "sarimax",
        }
