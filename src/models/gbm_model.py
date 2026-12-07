"""LightGBM gradient boosting forecaster with exact cohort-centered SHAP attribution."""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from src.config import RANDOM_SEED
from src.features import FEATURE_GROUP_MAP


class LightGBMForecaster:
    """Feature-based LightGBM regressor with faithful TreeExplainer attributions."""

    def __init__(
        self,
        feature_cols: list[str],
        max_depth: int = 6,
        num_leaves: int = 31,
        learning_rate: float = 0.05,
        n_estimators: int = 350,
        min_child_samples: int = 25,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 1.0,
    ):
        self.feature_cols = list(feature_cols)
        self.params = {
            "max_depth": max_depth,
            "num_leaves": num_leaves,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "min_child_samples": min_child_samples,
            "subsample": subsample,
            "subsample_freq": 1,
            "colsample_bytree": colsample_bytree,
            "reg_lambda": reg_lambda,
            "random_state": RANDOM_SEED,
            "n_jobs": 4,
            "verbose": -1,
        }
        self.model: lgb.LGBMRegressor | None = None
        self.explainer: shap.TreeExplainer | None = None
        self._cohort_shap: dict[tuple[int, int], np.ndarray] = {}
        self._cohort_pred: dict[tuple[int, int], float] = {}
        self._global_shap: np.ndarray | None = None
        self._global_pred: float = 0.0

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "cnt_obs",
        prepare_explainer: bool = False,
    ) -> "LightGBMForecaster":
        X = train_df[self.feature_cols]
        y = train_df[target_col].to_numpy(dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = lgb.LGBMRegressor(**self.params)
            self.model.fit(X, y)

        if prepare_explainer:
            self.build_explainer(train_df)
        return self

    def build_explainer(self, train_df: pd.DataFrame) -> "LightGBMForecaster":
        """Build TreeExplainer and cohort SHAP baseline lazily when needed for explanations."""
        assert self.model is not None
        self.explainer = shap.TreeExplainer(self.model)

        non_hol = train_df[train_df["holiday"] == 0]
        if len(non_hol) > 1500:
            non_hol = non_hol.tail(1500)
        X_ref = non_hol[self.feature_cols]
        ref_preds = self.model.predict(X_ref)
        ref_shap = self.explainer.shap_values(X_ref)

        self._global_shap = ref_shap.mean(axis=0)
        self._global_pred = float(ref_preds.mean())
        self._cohort_shap = {}
        self._cohort_pred = {}

        keys = non_hol[["hr", "workingday"]].reset_index(drop=True)
        for (hr, wd), idx in keys.groupby(["hr", "workingday"]).groups.items():
            idx_list = list(idx)
            self._cohort_shap[(int(hr), int(wd))] = ref_shap[idx_list].mean(axis=0)
            self._cohort_pred[(int(hr), int(wd))] = float(ref_preds[idx_list].mean())
        return self

    def predict(self, df_day: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        raw = self.model.predict(df_day[self.feature_cols])
        return np.clip(raw, 0.0, None)

    def explain_day(
        self, df_day: pd.DataFrame, comparable_hourly_means: dict[tuple[int, int], float] | None = None
    ) -> dict:
        """Compute exact cohort-centered SHAP values grouped into operator concepts."""
        assert self.model is not None and self.explainer is not None
        X_day = df_day[self.feature_cols]
        raw_preds = self.model.predict(X_day)
        preds = np.clip(raw_preds, 0.0, None)
        shap_vals = self.explainer.shap_values(X_day)

        hourly_groups: list[dict[str, float]] = []
        ref_vals = np.empty(len(df_day), dtype=float)
        daily_totals: dict[str, float] = {}

        for i, row in enumerate(df_day.itertuples()):
            key = (int(row.hr), int(row.workingday))
            base_shap = self._cohort_shap.get(key, self._global_shap)
            base_pred = self._cohort_pred.get(key, self._global_pred)
            ref_vals[i] = max(0.0, float(base_pred))
            diff = shap_vals[i] - base_shap

            grouped: dict[str, float] = {}
            for val, col in zip(diff, self.feature_cols):
                grp = FEATURE_GROUP_MAP.get(col, "Time-of-day & weekday pattern")
                grouped[grp] = grouped.get(grp, 0.0) + float(val)
                daily_totals[grp] = daily_totals.get(grp, 0.0) + float(val)
            hourly_groups.append(grouped)

        return {
            "preds": preds,
            "raw_preds": raw_preds,
            "comparable_hourly": ref_vals,
            "hourly_group_contribs": hourly_groups,
            "daily_group_contribs": daily_totals,
            "model_kind": "lightgbm",
        }
