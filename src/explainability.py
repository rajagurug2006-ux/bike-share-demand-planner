"""Faithful, plain-language, uncertainty-aware explanation engine and counterfactual validator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import WEATHER_LABELS, WEEKDAY_NAMES
from src.recommendations import format_hour_window, generate_operator_recommendation


def _day_type_label(df_day: pd.DataFrame) -> str:
    wd = int(df_day["weekday"].iloc[0])
    wkday_name = WEEKDAY_NAMES.get(wd, "day")
    if int(df_day["holiday"].iloc[0]) == 1:
        return f"typical non-holiday weekend-schedule {wkday_name}"
    if int(df_day["workingday"].iloc[0]) == 1:
        return f"typical workweek {wkday_name}"
    return f"typical weekend {wkday_name}"


def assess_forecast_uncertainty(
    df_day: pd.DataFrame,
    typical_daily_total: float,
    model_key: str,
    regime_mae_normal: float = 38.0,
    regime_mae_unusual: float = 72.0,
) -> dict:
    """Assess forecast reliability using ONLY information available at forecast time."""
    reasons: list[str] = []

    is_holiday = int(df_day["holiday"].max()) == 1
    is_before_hol = int(df_day["is_day_before_holiday"].max()) == 1
    is_after_hol = int(df_day["is_day_after_holiday"].max()) == 1

    max_ws = int(df_day["fcst_weathersit"].max())
    min_temp_c = float(df_day["fcst_temp_c"].min())
    max_temp_c = float(df_day["fcst_temp_c"].max())
    mean_hum_pct = float(df_day["fcst_hum_pct"].mean())
    max_wind_kmh = float(df_day["fcst_wind_kmh"].max())

    prev_day_tot = float(df_day["prev_day_total_cnt"].iloc[0])
    ratio_7v28 = float(df_day["recent_7d_vs_28d_ratio"].iloc[0])

    if is_holiday:
        reasons.append(
            "today is a public holiday, which appears in fewer than 3% of historical days and shifts ridership sharply away from normal patterns"
        )
    elif is_before_hol or is_after_hol:
        adj = "day before a public holiday" if is_before_hol else "day after a public holiday"
        reasons.append(
            f"today is the {adj}, when commuter and school travel often behaves unpredictably"
        )

    if max_ws >= 4:
        reasons.append("severe storm / heavy precipitation is forecasted (extremely rare in historical records)")
    elif max_ws == 3:
        reasons.append("rain or snow showers are forecasted, and weather forecasts 24 hours ahead carry precipitation timing uncertainty")

    if max_wind_kmh >= 30.0:
        reasons.append(f"strong winds up to {max_wind_kmh:.0f} km/h are forecasted")
    if mean_hum_pct >= 88.0:
        reasons.append(f"very high humidity averaging {mean_hum_pct:.0f}% is forecasted")
    if min_temp_c <= 4.0:
        reasons.append(f"near-freezing temperatures down to {min_temp_c:.0f}°C are forecasted")
    elif max_temp_c >= 34.0:
        reasons.append(f"extreme heat up to {max_temp_c:.0f}°C is forecasted")

    if typical_daily_total > 0 and prev_day_tot < 0.55 * typical_daily_total:
        reasons.append(
            f"yesterday's demand ({prev_day_tot:,.0f} rentals) dropped sharply below typical levels ({typical_daily_total:,.0f})"
        )
    elif ratio_7v28 < 0.72:
        reasons.append("overall ridership over the past 7 days has dropped steeply compared to the prior month")

    if model_key == "baseline":
        # Baseline is additionally fragile whenever last week's weather/holiday differs from today
        prev_wk_tot = float(df_day["lag_168"].sum())
        if typical_daily_total > 0 and abs(prev_wk_tot - typical_daily_total) > 0.35 * typical_daily_total:
            reasons.append(
                f"the baseline simply copies last week's {prev_wk_tot:,.0f} rentals without adjusting for weather or schedule changes"
            )
        if not reasons and (max_ws >= 2 or max_wind_kmh >= 25.0):
            reasons.append("the baseline ignores tomorrow's weather forecast completely")

    if len(reasons) >= 2 or is_holiday or max_ws >= 4 or (typical_daily_total > 0 and prev_day_tot < 0.45 * typical_daily_total):
        confidence = "Low"
        band_mae = regime_mae_unusual
    elif len(reasons) == 1:
        confidence = "Moderate"
        band_mae = 0.5 * (regime_mae_normal + regime_mae_unusual)
    else:
        confidence = "High"
        band_mae = regime_mae_normal

    return {
        "confidence_level": confidence,
        "unusual_reasons": reasons,
        "expected_hourly_band": round(band_mae, 0),
        "summary_text": (
            f"Forecast reliability is **{confidence}**"
            + (f" — {'; '.join(reasons)}." if reasons else " — normal seasonal schedule and steady weather expected.")
        ),
    }


def _describe_group_context(group: str, df_row_or_day: pd.DataFrame, is_day: bool = True) -> str:
    """Attach plain-language forecast-time context (no raw column names) to a driver."""
    if is_day:
        mean_temp = float(df_row_or_day["fcst_temp_c"].mean())
        max_ws = int(df_row_or_day["fcst_weathersit"].max())
        mean_hum = float(df_row_or_day["fcst_hum_pct"].mean())
        max_wind = float(df_row_or_day["fcst_wind_kmh"].max())
        prev_tot = float(df_row_or_day["prev_day_total_cnt"].iloc[0])
        is_hol = int(df_row_or_day["holiday"].max()) == 1
        is_bef = int(df_row_or_day["is_day_before_holiday"].max()) == 1
        is_aft = int(df_row_or_day["is_day_after_holiday"].max()) == 1
        prev_ws = int(df_row_or_day["prev_day_weathersit"].max())
    else:
        row = df_row_or_day.iloc[0]
        mean_temp = float(row["fcst_temp_c"])
        max_ws = int(row["fcst_weathersit"])
        mean_hum = float(row["fcst_hum_pct"])
        max_wind = float(row["fcst_wind_kmh"])
        prev_tot = float(row["prev_day_total_cnt"])
        is_hol = int(row["holiday"]) == 1
        is_bef = int(row["is_day_before_holiday"]) == 1
        is_aft = int(row["is_day_after_holiday"]) == 1
        prev_ws = int(row["prev_day_weathersit"])

    if group == "Forecasted temperature":
        return f"forecasted temperature around {mean_temp:.0f}°C"
    if group == "Forecasted rain / sky conditions":
        label = WEATHER_LABELS.get(max_ws, "changing skies").lower()
        return f"forecasted {label}"
    if group == "Forecasted humidity & wind":
        return f"forecasted humidity (~{mean_hum:.0f}%) and wind (~{max_wind:.0f} km/h)"
    if group == "Recent ridership momentum":
        return f"recent daily/weekly ridership level (yesterday had {prev_tot:,.0f} total rentals)"
    if group == "Holiday & adjacent-day schedule":
        if is_hol:
            return "public holiday schedule"
        if is_bef:
            return "day before a public holiday"
        if is_aft:
            return "day after a public holiday"
        return "regular non-holiday calendar"
    if group == "Yesterday's weather carryover":
        return f"yesterday's weather ({WEATHER_LABELS.get(prev_ws, 'observed').lower()})"
    if group == "Seasonal & year-over-year level":
        return "late-fall / winter seasonal ridership level"
    return "expected daily commute/leisure curve"


def _format_delta_phrase(delta: float, unit_label: str = "rentals") -> str:
    mag = abs(delta)
    if mag < 1.0:
        return f"almost no change (<1 {unit_label})"
    direction = "more" if delta > 0 else "fewer"
    return f"about {mag:,.0f} {direction} {unit_label}"


def build_day_explanation_package(
    df_day: pd.DataFrame,
    raw_expl: dict,
    model_key: str,
    model_label: str,
    regime_mae_normal: float = 38.0,
    regime_mae_unusual: float = 72.0,
) -> dict:
    """Convert raw model attributions into operator-ready day & peak-hour explanations."""
    df_day = df_day.sort_values("hr").reset_index(drop=True)
    preds = np.asarray(raw_expl["preds"], dtype=float)
    comparable = np.asarray(raw_expl["comparable_hourly"], dtype=float)

    day_pred_total = float(preds.sum())
    day_typ_total = float(comparable.sum())
    day_delta = day_pred_total - day_typ_total
    day_type = _day_type_label(df_day)

    uncertainty = assess_forecast_uncertainty(
        df_day=df_day,
        typical_daily_total=day_typ_total,
        model_key=model_key,
        regime_mae_normal=regime_mae_normal,
        regime_mae_unusual=regime_mae_unusual,
    )

    # Top 3 peak hours by predicted demand
    top_idx = np.argsort(-preds)[:3]
    peak_rows = []
    peak_explanations = []

    if model_key == "baseline":
        prev_week_date = (pd.Timestamp(df_day["dteday"].iloc[0]) - pd.Timedelta(days=7)).strftime("%b %d, %Y")
        wk_name = WEEKDAY_NAMES.get(int(df_day["weekday"].iloc[0]), "same weekday")
        day_summary = (
            f"The **{model_label}** predicts **{day_pred_total:,.0f} total rentals** "
            f"({_format_delta_phrase(day_delta)} than a {day_type}, ~{day_typ_total:,.0f}). "
            f"This model works purely by copying hourly counts from **last {wk_name} ({prev_week_date})** "
            "and does not react to tomorrow's forecasted weather, temperature, or holiday status."
        )
        day_drivers = [
            {
                "driver": f"Copied directly from {wk_name}, {prev_week_date}",
                "delta": round(day_delta, 1),
                "context": "No weather or calendar adjustments applied",
            }
        ]
        for rank, idx in enumerate(top_idx, start=1):
            row = df_day.iloc[[idx]]
            hr = int(row["hr"].iloc[0])
            p_val = float(preds[idx])
            t_val = float(comparable[idx])
            d_val = p_val - t_val
            peak_rows.append(
                {
                    "Rank": rank,
                    "Hour Window": format_hour_window(hr),
                    "Expected Rentals": round(p_val),
                    "Typical Comparable Hour": round(t_val),
                    "Difference vs Typical": f"{d_val:+.0f}",
                    "Main Driver": f"Copied from {prev_week_date} ({p_val:.0f} rentals)",
                }
            )
            peak_explanations.append(
                {
                    "rank": rank,
                    "hour": hr,
                    "hour_window": format_hour_window(hr),
                    "expected": round(p_val),
                    "typical": round(t_val),
                    "delta": round(d_val),
                    "text": (
                        f"**{format_hour_window(hr)} — {p_val:,.0f} expected rentals** "
                        f"({_format_delta_phrase(d_val)} than a typical comparable hour of ~{t_val:,.0f}): "
                        f"the baseline predicts {p_val:,.0f} simply because {wk_name}, {prev_week_date} "
                        f"recorded {p_val:,.0f} rentals at this hour."
                    ),
                    "drivers": [
                        {
                            "driver": f"Last week's count ({prev_week_date})",
                            "delta": round(d_val, 1),
                        }
                    ],
                }
            )
    else:
        # Rank daily driver groups by absolute contribution
        daily_contribs: dict[str, float] = raw_expl["daily_group_contribs"]
        sorted_daily = sorted(daily_contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)
        significant_daily = [(g, v) for g, v in sorted_daily if abs(v) >= 15.0][:4]
        if not significant_daily and sorted_daily:
            significant_daily = sorted_daily[:2]

        day_drivers = [
            {
                "driver": g,
                "delta": round(v, 1),
                "context": _describe_group_context(g, df_day, is_day=True),
            }
            for g, v in significant_daily
        ]

        reasons_clauses = [
            f"**{_format_delta_phrase(v)}** from {_describe_group_context(g, df_day, is_day=True)}"
            for g, v in significant_daily[:3]
        ]
        reasons_joined = "; ".join(reasons_clauses) if reasons_clauses else "normal seasonal conditions"

        day_summary = (
            f"The **{model_label}** forecasts **{day_pred_total:,.0f} total rentals**, which is "
            f"**{_format_delta_phrase(day_delta)}** than a {day_type} (~{day_typ_total:,.0f}). "
            f"The main model drivers are {reasons_joined}."
        )

        hourly_contribs: list[dict[str, float]] = raw_expl["hourly_group_contribs"]
        for rank, idx in enumerate(top_idx, start=1):
            row = df_day.iloc[[idx]]
            hr = int(row["hr"].iloc[0])
            p_val = float(preds[idx])
            t_val = float(comparable[idx])
            d_val = p_val - t_val

            h_map = hourly_contribs[idx]
            h_sorted = sorted(h_map.items(), key=lambda kv: abs(kv[1]), reverse=True)
            h_top = [(g, v) for g, v in h_sorted if abs(v) >= 3.0][:3]
            if not h_top and h_sorted:
                h_top = h_sorted[:2]

            top_driver_summary = (
                f"{h_top[0][0]} ({h_top[0][1]:+.0f})" if h_top else "Normal hourly profile"
            )
            peak_rows.append(
                {
                    "Rank": rank,
                    "Hour Window": format_hour_window(hr),
                    "Expected Rentals": round(p_val),
                    "Typical Comparable Hour": round(t_val),
                    "Difference vs Typical": f"{d_val:+.0f}",
                    "Main Driver": top_driver_summary,
                }
            )

            bullet_parts = [
                f"{_describe_group_context(g, row, is_day=False)} ({_format_delta_phrase(v)})"
                for g, v in h_top
            ]
            commute_note = ""
            if int(row["workingday"].iloc[0]) == 1 and int(row["holiday"].iloc[0]) == 0:
                if 7 <= hr <= 9:
                    commute_note = "This is a peak morning commuter hour, "
                elif 17 <= hr <= 19:
                    commute_note = "This is a peak evening return-commute hour, "
                else:
                    commute_note = "During this workday window, "
            else:
                commute_note = "During this afternoon leisure window, " if 11 <= hr <= 16 else "At this hour, "

            peak_explanations.append(
                {
                    "rank": rank,
                    "hour": hr,
                    "hour_window": format_hour_window(hr),
                    "expected": round(p_val),
                    "typical": round(t_val),
                    "delta": round(d_val),
                    "text": (
                        f"**{format_hour_window(hr)} — {p_val:,.0f} expected rentals** "
                        f"({_format_delta_phrase(d_val)} than a typical comparable hour of ~{t_val:,.0f}). "
                        f"{commute_note}the model shifts this hour mainly due to: "
                        + "; ".join(bullet_parts)
                        + "."
                    ),
                    "drivers": [{"driver": g, "delta": round(v, 1)} for g, v in h_top],
                }
            )

    recs = generate_operator_recommendation(
        df_day=df_day,
        preds=preds,
        comparable_hourly=comparable,
        confidence_level=uncertainty["confidence_level"],
        unusual_reasons=uncertainty["unusual_reasons"],
        model_label=model_label,
    )

    return {
        "model_key": model_key,
        "model_label": model_label,
        "date": str(df_day["dteday"].iloc[0]),
        "day_type": day_type,
        "day_pred_total": round(day_pred_total),
        "day_typical_total": round(day_typ_total),
        "day_delta": round(day_delta),
        "day_summary": day_summary,
        "day_drivers": day_drivers,
        "peak_table": peak_rows,
        "peak_explanations": peak_explanations,
        "uncertainty": uncertainty,
        "recommendation": recs,
    }


def validate_explanation_counterfactuals(
    model,
    df_day: pd.DataFrame,
    train_reference: pd.DataFrame,
    explanation_pkg: dict,
    model_key: str,
) -> list[dict]:
    """Perturb cited forecast-time factors and verify the model moves as claimed.

    For example, if the explanation says colder forecasted temperature reduced rentals
    by -X, warming forecasted temperature back to the seasonal typical level should
    increase the model's predicted rentals (+).
    """
    df_day = df_day.sort_values("hr").reset_index(drop=True)
    base_preds = model.predict(df_day)
    base_total = float(base_preds.sum())

    if model_key == "baseline":
        # Verify faithfulness of the baseline: changing weather/holiday leaves forecast unchanged,
        # while changing last week's count moves it 1-for-1.
        cf_weather = df_day.copy()
        cf_weather["fcst_temp"] = 0.85
        cf_weather["fcst_weathersit"] = 3
        cf_weather["holiday"] = 1
        delta_weather = float(model.predict(cf_weather).sum() - base_total)

        cf_lag = df_day.copy()
        cf_lag["lag_168"] = np.maximum(cf_lag["lag_168"] + 50.0, 0.0)
        delta_lag = float(model.predict(cf_lag).sum() - base_total)

        return [
            {
                "Factor Tested": "Forecasted weather & holiday change",
                "Claimed Behavior": "Baseline ignores weather & holidays (0 change expected)",
                "Counterfactual Perturbation": "Changed forecasted temp/rain/holiday",
                "Actual Model Shift": f"{delta_weather:+.0f} rentals/day",
                "Faithful?": abs(delta_weather) < 1e-6,
            },
            {
                "Factor Tested": "Last week's hourly count (+50/hr)",
                "Claimed Behavior": "Baseline copies last week 1-for-1 (+1,200 expected)",
                "Counterfactual Perturbation": "Increased last week's rentals by +50/hr",
                "Actual Model Shift": f"{delta_lag:+.0f} rentals/day",
                "Faithful?": delta_lag > 1000.0,
            },
        ]

    # Non-holiday typical reference values matching each model's baseline cohort
    non_hol_all = train_reference[train_reference["holiday"] == 0]
    non_hol = non_hol_all.tail(1500) if model_key == "lightgbm" else non_hol_all
    typ_temp = float(non_hol["fcst_temp"].mean())
    typ_hum = float(non_hol["fcst_hum"].mean())
    typ_wind = float(non_hol["fcst_windspeed"].mean())

    checks: list[dict] = []
    tested_groups: set[str] = set()

    for drv in explanation_pkg["day_drivers"]:
        grp = drv["driver"]
        stated_delta = float(drv["delta"])
        if grp in tested_groups or abs(stated_delta) < 15.0:
            continue

        cf = df_day.copy()
        perturbation_desc = ""
        expect_reverse_of_delta = True

        if grp == "Forecasted temperature":
            cf["fcst_temp"] = typ_temp
            cf["fcst_atemp"] = typ_temp
            if "fcst_temp_minus_prev_day" in cf.columns:
                cf["fcst_temp_minus_prev_day"] = typ_temp - cf["prev_day_temp"]
            perturbation_desc = f"Set forecasted temp to typical ({typ_temp * 41:.1f}°C vs {df_day['fcst_temp_c'].mean():.1f}°C)"
        elif grp == "Forecasted rain / sky conditions":
            if int(df_day["fcst_weathersit"].max()) >= 3:
                cf["fcst_weathersit"] = 1
                cf["fcst_is_precip"] = 0
                perturbation_desc = "Changed forecasted rain/snow to Clear skies"
            else:
                cf["fcst_weathersit"] = 3
                cf["fcst_is_precip"] = 1
                perturbation_desc = "Changed dry forecast to Light Rain/Snow"
                if stated_delta > 0:
                    expect_reverse_of_delta = True
                else:
                    expect_reverse_of_delta = False  # adding rain should lower forecast further
        elif grp == "Forecasted humidity & wind":
            cf["fcst_hum"] = typ_hum
            cf["fcst_windspeed"] = typ_wind
            perturbation_desc = f"Set humidity/wind to typical ({typ_hum * 100:.0f}%, {typ_wind * 67:.0f} km/h)"
        elif grp == "Holiday & adjacent-day schedule":
            has_hol_flag = (
                int(df_day["holiday"].max()) == 1
                or int(df_day["is_day_before_holiday"].max()) == 1
                or int(df_day["is_day_after_holiday"].max()) == 1
            )
            if has_hol_flag:
                cf["holiday"] = 0
                cf["is_day_before_holiday"] = 0
                cf["is_day_after_holiday"] = 0
                if int(df_day["weekday"].iloc[0]) in (1, 2, 3, 4, 5):
                    cf["workingday"] = 1
                perturbation_desc = "Removed public holiday / adjacent-holiday flag"
            else:
                cf["holiday"] = 1
                cf["workingday"] = 0
                perturbation_desc = "Toggled public holiday flag ON (vs regular day)"
        elif grp == "Recent ridership momentum":
            if model_key == "sarimax":
                continue  # SARIMAX momentum lives in the Kalman state history rather than df_day lag columns
            for col in ["lag_24", "lag_48", "lag_168", "lag_336", "same_hour_4wk_mean"]:
                if col in cf.columns:
                    cf[col] = cf["same_daytype_hour_4wk_median"]
            if "prev_day_total_cnt" in cf.columns:
                typ_day_tot = float(non_hol.groupby("dteday")["cnt_obs"].sum().median())
                cf["prev_day_total_cnt"] = typ_day_tot
                cf["recent_7d_daily_mean"] = typ_day_tot
                cf["recent_7d_vs_28d_ratio"] = 1.0
            perturbation_desc = "Reset recent ridership lags to typical non-holiday levels"
        elif grp == "Seasonal & year-over-year level":
            cf["mnth"] = int(round(non_hol["mnth"].mean()))
            cf["season"] = int(round(non_hol["season"].mean()))
            cf["doy_sin"] = float(non_hol["doy_sin"].mean())
            cf["doy_cos"] = float(non_hol["doy_cos"].mean())
            perturbation_desc = "Shifted calendar month/season toward reference baseline"
        else:
            continue

        tested_groups.add(grp)
        new_total = float(model.predict(cf).sum())
        actual_shift = new_total - base_total

        if not expect_reverse_of_delta:
            expected_sign = -1.0
            claim_str = "Adding rain/snow to dry forecast should lower forecast"
        else:
            expected_sign = -np.sign(stated_delta)
            direction_word = "Removing a negative drag should raise" if stated_delta < 0 else "Removing a positive boost should lower"
            claim_str = f"Cited {stated_delta:+.0f} rentals -> {direction_word} forecast"

        faithful = bool(actual_shift * expected_sign > 5.0)
        checks.append(
            {
                "Factor Tested": grp,
                "Claimed Behavior": claim_str,
                "Counterfactual Perturbation": perturbation_desc,
                "Actual Model Shift": f"{actual_shift:+.0f} rentals/day",
                "Faithful?": faithful,
            }
        )

    return checks
