"""Regularized linear regression baseline with hour-by-workingday structure."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import FEATURE_GROUP_MAP


class RidgeForecaster:
    """Ridge regression with categorical hour x workingday interactions."""

    def __init__(self, feature_cols: list[str], alpha: float = 10.0):
        self.feature_cols = list(feature_cols)
        self.alpha = alpha
        self.pipeline: Pipeline | None = None
        self.categorical_cols: list[str] = []
        self.numeric_cols: list[str] = []
        self._cohort_lookup: dict[tuple[int, int], np.ndarray] = {}
        self._global_mean_contrib: np.ndarray | None = None

    def _prepare_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[self.feature_cols].copy()
        out["hr_work_slot"] = (df["hr"].astype(int) * 2 + df["workingday"].astype(int)).astype(int)
        return out

    def fit(self, train_df: pd.DataFrame, target_col: str = "cnt_obs") -> "RidgeForecaster":
        X_raw = self._prepare_frame(train_df)
        y = train_df[target_col].to_numpy(dtype=float)

        cat_candidates = ["hr_work_slot", "weekday", "mnth", "season", "fcst_weathersit"]
        self.categorical_cols = [c for c in cat_candidates if c in X_raw.columns]
        self.numeric_cols = [c for c in X_raw.columns if c not in self.categorical_cols]

        pre = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.categorical_cols),
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), self.numeric_cols),
            ],
            remainder="drop",
        )
        self.pipeline = Pipeline([("pre", pre), ("ridge", Ridge(alpha=self.alpha, random_state=42))])
        self.pipeline.fit(X_raw, y)

        # Precompute cohort mean feature contributions for faithful comparable-day explanations
        Z = self.pipeline.named_steps["pre"].transform(X_raw)
        coefs = self.pipeline.named_steps["ridge"].coef_
        contrib_matrix = Z * coefs  # shape (n_samples, n_transformed_features)

        non_hol = train_df["holiday"] == 0
        key_df = train_df.loc[non_hol, ["hr", "workingday"]].reset_index(drop=True)
        non_hol_contrib = contrib_matrix[non_hol.to_numpy()]
        self._global_mean_contrib = non_hol_contrib.mean(axis=0)
        self._cohort_lookup = {}
        for (hr, wd), idx in key_df.groupby(["hr", "workingday"]).groups.items():
            self._cohort_lookup[(int(hr), int(wd))] = non_hol_contrib[list(idx)].mean(axis=0)
        return self

    def predict(self, df_day: pd.DataFrame) -> np.ndarray:
        assert self.pipeline is not None
        X_raw = self._prepare_frame(df_day)
        raw_pred = self.pipeline.predict(X_raw)
        return np.clip(raw_pred, 0.0, None)

    def explain_day(
        self, df_day: pd.DataFrame, comparable_hourly_means: dict[tuple[int, int], float]
    ) -> dict:
        assert self.pipeline is not None
        X_raw = self._prepare_frame(df_day)
        pre = self.pipeline.named_steps["pre"]
        ridge = self.pipeline.named_steps["ridge"]
        Z = pre.transform(X_raw)
        raw_preds = self.pipeline.predict(X_raw)
        preds = np.clip(raw_preds, 0.0, None)
        contrib_matrix = Z * ridge.coef_

        # Map transformed columns back to source columns -> plain-language groups
        cat_encoder = pre.named_transformers_["cat"]
        cat_out_names = cat_encoder.get_feature_names_out(self.categorical_cols)
        source_cols: list[str] = []
        for out_name in cat_out_names:
            matched = next(
                (c for c in self.categorical_cols if out_name.startswith(f"{c}_")),
                "hr_work_slot",
            )
            source_cols.append("hr" if matched == "hr_work_slot" else matched)
        source_cols.extend(self.numeric_cols)

        hourly_groups: list[dict[str, float]] = []
        ref_vals = np.empty(len(df_day), dtype=float)
        daily_totals: dict[str, float] = {}

        for i, row in enumerate(df_day.itertuples()):
            key = (int(row.hr), int(row.workingday))
            cohort_c = self._cohort_lookup.get(key, self._global_mean_contrib)
            diff_c = contrib_matrix[i] - cohort_c
            ref_vals[i] = float(ridge.intercept_ + cohort_c.sum())
            grouped: dict[str, float] = {}
            for val, src_col in zip(diff_c, source_cols):
                grp = FEATURE_GROUP_MAP.get(src_col, "Time-of-day & weekday pattern")
                grouped[grp] = grouped.get(grp, 0.0) + float(val)
                daily_totals[grp] = daily_totals.get(grp, 0.0) + float(val)
            hourly_groups.append(grouped)

        return {
            "preds": preds,
            "raw_preds": raw_preds,
            "comparable_hourly": np.clip(ref_vals, 0.0, None),
            "hourly_group_contribs": hourly_groups,
            "daily_group_contribs": daily_totals,
            "model_kind": "ridge",
        }
