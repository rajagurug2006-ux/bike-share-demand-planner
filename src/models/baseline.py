"""Simple seasonal baseline models (Same Hour Last Week, etc.)."""

from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonalBaselineModel:
    """Predicts tomorrow's hourly demand from a historical lag column."""

    def __init__(self, strategy: str = "lag_168"):
        self.strategy = strategy
        self.name = {
            "lag_168": "Same Hour Last Week (Baseline)",
            "lag_24": "Same Hour Yesterday",
            "same_hour_4wk_mean": "4-Week Same-Weekday-Hour Mean",
        }.get(strategy, strategy)

    def predict(self, df_day: pd.DataFrame) -> np.ndarray:
        vals = df_day[self.strategy].fillna(df_day["same_daytype_hour_4wk_median"]).fillna(0.0)
        return np.clip(vals.to_numpy(dtype=float), 0.0, None)

    def explain_day(
        self, df_day: pd.DataFrame, comparable_hourly_means: dict[tuple[int, int], float]
    ) -> dict:
        """Return faithful explanation artifacts matching exactly how the baseline works."""
        preds = self.predict(df_day)
        ref_vals = np.array(
            [
                comparable_hourly_means.get((int(r.hr), int(r.workingday)), float(preds.mean()))
                for r in df_day.itertuples()
            ],
            dtype=float,
        )
        delta_vs_typical = preds - ref_vals
        # Baseline has only ONE driver: the copied historical lag value
        return {
            "preds": preds,
            "comparable_hourly": ref_vals,
            "hourly_group_contribs": [
                {"Copied historical value (ignores weather & holidays)": float(d)}
                for d in delta_vs_typical
            ],
            "daily_group_contribs": {
                "Copied historical value (ignores weather & holidays)": float(delta_vs_typical.sum())
            },
            "model_kind": "baseline",
            "strategy": self.strategy,
        }
