"""Operational rebalancing and staffing recommendations derived from hourly forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def format_hour_window(hr: int) -> str:
    """Format 24-hour integer into readable 12-hour window for operations staff."""
    start = pd.Timestamp(year=2012, month=1, day=1, hour=hr).strftime("%I:%M %p").lstrip("0")
    end_hr = (hr + 1) % 24
    end = pd.Timestamp(year=2012, month=1, day=1, hour=end_hr).strftime("%I:%M %p").lstrip("0")
    return f"{start} - {end}"


def generate_operator_recommendation(
    df_day: pd.DataFrame,
    preds: np.ndarray,
    comparable_hourly: np.ndarray,
    confidence_level: str,
    unusual_reasons: list[str],
    model_label: str,
) -> dict:
    """Create practical rebalancing timing, staffing posture, and peak-hour actions."""
    hrs = df_day["hr"].to_numpy(dtype=int)
    workingday = int(df_day["workingday"].iloc[0])
    holiday = int(df_day["holiday"].iloc[0])

    total_pred = float(np.sum(preds))
    total_typ = float(np.sum(comparable_hourly))
    pct_diff = ((total_pred - total_typ) / max(total_typ, 1.0)) * 100.0

    order = np.argsort(-preds)[:3]
    top_hours = [int(hrs[i]) for i in order]
    top_preds = [float(preds[i]) for i in order]

    morning_mask = (hrs >= 6) & (hrs <= 10)
    evening_mask = (hrs >= 16) & (hrs <= 20)
    midday_mask = (hrs >= 11) & (hrs <= 15)

    morning_peak_hr = int(hrs[morning_mask][np.argmax(preds[morning_mask])])
    morning_peak_val = float(np.max(preds[morning_mask]))
    evening_peak_hr = int(hrs[evening_mask][np.argmax(preds[evening_mask])])
    evening_peak_val = float(np.max(preds[evening_mask]))
    midday_peak_hr = int(hrs[midday_mask][np.argmax(preds[midday_mask])])
    midday_peak_val = float(np.max(preds[midday_mask]))

    actions: list[str] = []

    if total_pred < 1200:
        actions.append(
            f"Low-demand posture (~{total_pred:,.0f} expected rentals across the day): "
            "run a skeleton rebalancing crew and focus trucks only on major transit hubs "
            f"around {format_hour_window(top_hours[0])} (~{top_preds[0]:,.0f} rentals/hr)."
        )
    elif workingday == 1 and holiday == 0:
        prep_am = max(0, morning_peak_hr - 2)
        prep_pm = max(0, evening_peak_hr - 2)
        actions.append(
            f"Morning commute wave peaks around {format_hour_window(morning_peak_hr)} "
            f"(~{morning_peak_val:,.0f} rentals): stage bikes at residential & transit stations "
            f"between {format_hour_window(prep_am)} and {format_hour_window(morning_peak_hr - 1)}."
        )
        actions.append(
            f"Evening return surge peaks around {format_hour_window(evening_peak_hr)} "
            f"(~{evening_peak_val:,.0f} rentals): clear full downtown docks and restock "
            f"office corridors between {format_hour_window(prep_pm)} and {format_hour_window(evening_peak_hr - 1)}."
        )
    else:
        prep_mid = max(0, midday_peak_hr - 2)
        actions.append(
            f"Leisure / weekend-style curve peaks around {format_hour_window(midday_peak_hr)} "
            f"(~{midday_peak_val:,.0f} rentals): position bikes near parks, waterfronts, and "
            f"neighborhood hubs between {format_hour_window(prep_mid)} and {format_hour_window(midday_peak_hr - 1)}."
        )

    if pct_diff >= 15.0:
        actions.append(
            f"Volume is {pct_diff:+.0f}% above a typical comparable day; schedule an extra midday sweep "
            "and prioritize battery/dock checks before peak hours."
        )
    elif pct_diff <= -20.0:
        actions.append(
            f"Volume is {pct_diff:+.0f}% below a typical comparable day; hold extra van shifts on standby "
            "and avoid over-staging bikes outdoors."
        )

    if confidence_level == "Low":
        reason_str = "; ".join(unusual_reasons) if unusual_reasons else "unusual operating conditions"
        actions.append(
            f"Caution ({model_label}): lower forecast reliability due to {reason_str}. "
            "Monitor live morning checkouts at 7:00-9:00 AM and adjust afternoon van routes dynamically."
        )
    elif confidence_level == "Moderate":
        actions.append(
            "Moderate forecast uncertainty: verify midday station fill levels around 11:00 AM before final afternoon dispatch."
        )

    return {
        "headline": f"Operational Plan ({confidence_level} Confidence)",
        "actions": actions,
        "primary_rebalance_window": (
            format_hour_window(max(0, top_hours[0] - 2))
            if total_pred >= 1200
            else "Minimal / on-demand only"
        ),
    }
