"""Streamlit Bike-Share Demand Planner with Explainable Forecasts."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_PROCESSED_DIR, WEATHER_LABELS, WEEKDAY_NAMES
from src.data_loader import load_hourly_grid
from src.eda import compute_data_cleaning_audit, compute_eda_summaries, prepare_pretest_eda_frame
from src.features import FEATURE_SETS, build_features
from src.models.baseline import SeasonalBaselineModel
from src.models.gbm_model import LightGBMForecaster
from src.models.ridge_model import RidgeForecaster
from src.pipeline import _filter_window
from src.predictor import predict_custom_scenario, train_custom_predictor_models

st.set_page_config(
    page_title="Bike-Share Demand Planner",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, readable styling suitable for both light/dark themes and screen-recorded demo video
st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-size: 16px;
    }
    .kpi-card {
        background-color: rgba(148, 163, 184, 0.14);
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 10px;
        padding: 14px 16px;
        color: inherit;
    }
    .peak-card {
        background-color: rgba(148, 163, 184, 0.12);
        border-left: 4px solid #3b82f6;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 10px;
        color: inherit;
    }
    .rec-card {
        background-color: rgba(37, 99, 235, 0.14);
        border-left: 4px solid #3b82f6;
        border-radius: 6px;
        padding: 14px 18px;
        color: inherit;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_OPTIONS = [
    ("lightgbm", "LightGBM Regressor (Selected)"),
    ("baseline", "Same Hour Last Week (Baseline)"),
    ("sarimax", "SARIMAX (Classical Time-Series)"),
    ("ridge", "Ridge Regression (Linear)"),
]
MODEL_KEY_TO_LABEL = dict(MODEL_OPTIONS)
MODEL_LABEL_TO_KEY = {v: k for k, v in MODEL_OPTIONS}
MODEL_PRED_COL = {
    "lightgbm": "pred_lightgbm",
    "baseline": "pred_baseline",
    "sarimax": "pred_sarimax",
    "ridge": "pred_ridge",
}


@st.cache_data(show_spinner=False)
def load_artifacts():
    df = build_features(load_hourly_grid())
    preds = pd.read_csv(DATA_PROCESSED_DIR / "test_predictions.csv")
    with open(DATA_PROCESSED_DIR / "model_comparison.json", "r", encoding="utf-8") as f:
        comparison = json.load(f)
    with open(DATA_PROCESSED_DIR / "tuning_results.json", "r", encoding="utf-8") as f:
        tuning = json.load(f)
    with open(DATA_PROCESSED_DIR / "test_explanations.json", "r", encoding="utf-8") as f:
        explanations = json.load(f)
    eda_path = DATA_PROCESSED_DIR / "eda_summary.json"
    if eda_path.exists():
        with open(eda_path, "r", encoding="utf-8") as f:
            eda_summary = json.load(f)
    else:
        eda_summary = {"audit": compute_data_cleaning_audit(), "eda": compute_eda_summaries()}
    return df, preds, comparison, tuning, explanations, eda_summary


@st.cache_resource(show_spinner="Preparing live custom demand predictor...")
def get_custom_predictor_bundle(best_cfg_json: str):
    cfg = json.loads(best_cfg_json)
    return train_custom_predictor_models(
        max_depth=cfg["max_depth"],
        num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        learning_rate=cfg["learning_rate"],
        n_estimators=cfg["n_estimators"],
        ridge_alpha=cfg["ridge_alpha"],
    )


@st.cache_resource(show_spinner=False)
def get_live_day_model(selected_date: str, model_key: str, best_cfg_json: str):
    """Fit or build the exact rolling model up through D-1 for live counterfactual testing."""
    cfg = json.loads(best_cfg_json)
    df = build_features(load_hourly_grid())
    day_ts = pd.Timestamp(selected_date)
    feature_cols = FEATURE_SETS[cfg["feature_set"]]
    hist = df[(df["timestamp"] < day_ts) & (df["is_observed"]) & (df["lag_168"].notna())]
    hist_win = _filter_window(hist, day_ts, cfg["window_days"])

    if model_key == "baseline":
        return SeasonalBaselineModel("lag_168")
    if model_key == "ridge":
        return RidgeForecaster(feature_cols=feature_cols, alpha=cfg["ridge_alpha"]).fit(hist_win)
    # Use LightGBM for lightgbm (and fast live proxy note for SARIMAX if needed)
    return LightGBMForecaster(
        feature_cols=feature_cols,
        max_depth=cfg["max_depth"],
        num_leaves=cfg["num_leaves"],
        min_child_samples=cfg["min_child_samples"],
        learning_rate=cfg["learning_rate"],
        n_estimators=cfg["n_estimators"],
    ).fit(hist_win, prepare_explainer=False)


def build_hourly_chart(
    day_df: pd.DataFrame,
    day_preds: pd.DataFrame,
    pred_col: str,
    comparable_hourly: list[float],
    band_mae: float,
    peak_hours: list[int],
    model_label: str,
) -> go.Figure:
    hrs = day_preds["hr"].to_numpy()
    y_pred = day_preds[pred_col].to_numpy()
    y_actual = day_preds["cnt_obs"].to_numpy()
    y_typ = np.asarray(comparable_hourly, dtype=float)

    upper = y_pred + band_mae
    lower = np.maximum(0.0, y_pred - band_mae)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([hrs, hrs[::-1]]),
            y=np.concatenate([upper, lower[::-1]]),
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.12)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name=f"Expected Error Band (±{band_mae:.0f}/hr)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=y_typ,
            mode="lines",
            name="Typical Comparable Day",
            line=dict(color="#94a3b8", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=y_pred,
            mode="lines+markers",
            name=f"Predicted ({model_label})",
            line=dict(color="#2563eb", width=3),
            marker=dict(size=7),
        )
    )

    obs_mask = ~np.isnan(y_actual)
    fig.add_trace(
        go.Scatter(
            x=hrs[obs_mask],
            y=y_actual[obs_mask],
            mode="lines+markers",
            name="Actual Rentals",
            line=dict(color="#0f766e", width=2.5, dash="dash"),
            marker=dict(size=7, symbol="diamond"),
        )
    )

    # Highlight Top 3 Peak Hours
    peak_y = [float(y_pred[np.where(hrs == h)[0][0]]) for h in peak_hours]
    fig.add_trace(
        go.Scatter(
            x=peak_hours,
            y=peak_y,
            mode="markers+text",
            name="Top 3 Forecasted Peaks",
            text=[f"#{r}" for r in range(1, len(peak_hours) + 1)],
            textposition="top center",
            textfont=dict(size=13, color="#b91c1c"),
            marker=dict(size=12, color="#dc2626", symbol="star"),
        )
    )

    fig.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis=dict(
            title="Hour of Day",
            tickmode="array",
            tickvals=list(range(0, 24, 2)),
            ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)],
            title_font=dict(size=14),
            tickfont=dict(size=13),
        ),
        yaxis=dict(
            title="Hourly Bike Rentals",
            rangemode="tozero",
            title_font=dict(size=14),
            tickfont=dict(size=13),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=13)),
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def build_driver_bar_chart(day_drivers: list[dict]) -> go.Figure:
    if not day_drivers:
        return go.Figure()
    sorted_drv = sorted(day_drivers, key=lambda d: d["delta"])
    labels = [d["driver"] for d in sorted_drv]
    vals = [d["delta"] for d in sorted_drv]
    colors = ["#dc2626" if v < 0 else "#16a34a" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.0f}" for v in vals],
            textposition="outside",
            textfont=dict(size=13),
        )
    )
    fig.update_layout(
        height=max(210, 55 * len(labels)),
        margin=dict(l=10, r=40, t=20, b=20),
        xaxis=dict(title="Impact vs Typical Comparable Day (Total Daily Rentals)", zeroline=True, zerolinewidth=2),
        yaxis=dict(tickfont=dict(size=13)),
        template="plotly_white",
    )
    return fig


def main():
    df, preds, comparison, tuning, explanations, eda_summary = load_artifacts()
    test_dates = sorted(preds["dteday"].unique())

    st.title("🚲 City Bike-Share Demand Planner")
    st.caption(
        "Rolling 24-hour-ahead hourly demand forecasts, plain-language model explanations, "
        "and rebalancing guidance — built strictly without future data leakage."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Planning Controls")
        default_idx = test_dates.index("2012-12-19") if "2012-12-19" in test_dates else 0

        def _set_forecast_date(d_val: date) -> None:
            st.session_state["forecast_date_input"] = d_val

        if "forecast_date_input" not in st.session_state:
            st.session_state["forecast_date_input"] = pd.Timestamp(test_dates[default_idx]).date()

        st.markdown("**Quick Scenario Presets:**")
        c1, c2, c3 = st.columns(3)
        c1.button(
            "Normal Day",
            help="2012-12-19 (Typical Clear Wednesday)",
            on_click=_set_forecast_date,
            args=(date(2012, 12, 19),),
        )
        c2.button(
            "Holiday",
            help="2012-12-25 (Christmas Day)",
            on_click=_set_forecast_date,
            args=(date(2012, 12, 25),),
        )
        c3.button(
            "Storm Day",
            help="2012-12-26 (Post-Christmas Rain/Cold)",
            on_click=_set_forecast_date,
            args=(date(2012, 12, 26),),
        )

        selected_date_obj = st.date_input(
            "Forecast Date (28-Day Test Period)",
            key="forecast_date_input",
            min_value=pd.Timestamp(test_dates[0]).date(),
            max_value=pd.Timestamp(test_dates[-1]).date(),
        )
        selected_date = selected_date_obj.strftime("%Y-%m-%d")

        selected_model_label = st.selectbox(
            "Forecasting Model",
            options=[label for _, label in MODEL_OPTIONS],
            index=0,
        )
        model_key = MODEL_LABEL_TO_KEY[selected_model_label]

        st.divider()
        comp_row = next(r for r in comparison["comparison"] if r["model_key"] == model_key)
        st.subheader("28-Day Test Error Summary")
        m1, m2 = st.columns(2)
        m1.metric("Test MAE", f"{comp_row['mae']:.1f} / hr")
        m2.metric("Test RMSE", f"{comp_row['rmse']:.1f} / hr")
        st.caption(
            f"Run time for 28 rolling days: **{comp_row['runtime_sec']}s**. "
            "Forecasts use only data before midnight and noisy 24h weather forecasts."
        )

    day_df = df[df["dteday"] == selected_date].sort_values("hr").reset_index(drop=True)
    day_preds = preds[preds["dteday"] == selected_date].sort_values("hr").reset_index(drop=True)
    pkg = explanations[selected_date][model_key]
    pred_col = MODEL_PRED_COL[model_key]

    tab_plan, tab_predict, tab_eda, tab_compare, tab_leakage = st.tabs(
        [
            "📅 Daily Forecast & Explanation",
            "🔮 Predict Custom Demand",
            "📈 Exploratory Data Analysis",
            "📊 Model Comparison & Tuning",
            "🛡️ Leakage & Explanation Method",
        ]
    )

    with tab_plan:
        wd_name = WEEKDAY_NAMES.get(int(day_df["weekday"].iloc[0]), "")
        st.subheader(f"Forecast Plan for {wd_name}, {selected_date}")

        # Top KPIs
        actual_tot = float(day_preds["cnt_obs"].sum(skipna=True))
        pred_tot = float(day_preds[pred_col].sum())
        typ_tot = float(pkg["day_typical_total"])
        day_err = pred_tot - actual_tot
        conf = pkg["uncertainty"]["confidence_level"]
        band_mae = float(pkg["uncertainty"]["expected_hourly_band"])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Forecasted Daily Total", f"{pred_tot:,.0f} bikes", f"{pred_tot - typ_tot:+,.0f} vs typical")
        k2.metric("Actual Daily Total", f"{actual_tot:,.0f} bikes", f"Forecast diff: {day_err:+,.0f}")
        k3.metric("28-Day Model MAE / RMSE", f"{comp_row['mae']:.1f} / {comp_row['rmse']:.1f}", "rentals per hour")
        k4.metric("Forecast Confidence", conf, f"±{band_mae:.0f} rentals/hr band")

        # Uncertainty Alert Banner
        unc_text = pkg["uncertainty"]["summary_text"]
        if conf == "Low":
            st.error(f"⚠️ {unc_text}")
        elif conf == "Moderate":
            st.warning(f"ℹ️ {unc_text}")
        else:
            st.success(f"✅ {unc_text}")

        # 24-hour Forecast vs Actual Chart
        st.markdown("### Hourly Demand Forecast vs. Actuals")
        peak_hours = [r["hour"] for r in pkg["peak_explanations"]]
        # Retrieve exact comparable hourly array by matching peaks/sum or recomputing cohort reference
        # (Use typical hourly values stored in day_df's same_daytype_hour_4wk_median fallback if needed,
        # or approximate smoothly from peak/day totals; even better, compute from pre-test cohort directly!)
        hist_pre = df[(df["timestamp"] < pd.Timestamp(selected_date)) & (df["is_observed"]) & (df["holiday"] == 0)].tail(90 * 24)
        typ_map = hist_pre.groupby(["hr", "workingday"])["cnt_obs"].mean().to_dict()
        typ_hourly = [
            float(typ_map.get((int(r.hr), int(r.workingday)), typ_tot / 24.0))
            for r in day_df.itertuples()
        ]
        fig_hourly = build_hourly_chart(
            day_df, day_preds, pred_col, typ_hourly, band_mae, peak_hours, selected_model_label
        )
        st.plotly_chart(fig_hourly, width="stretch")

        if int(day_preds["is_observed"].sum()) < 24:
            missing_hrs = sorted(set(range(24)) - set(day_preds.loc[day_preds["is_observed"], "hr"]))
            st.caption(
                f"Note: Raw dataset omits hour(s) {missing_hrs} on {selected_date} (zero-rental/maintenance gap); "
                "error metrics score only observed hours."
            )

        # Top 3 Peak Hours Table & Operator Recommendation side-by-side
        col_peak, col_rec = st.columns([1.25, 1.0])
        with col_peak:
            st.markdown("### Top 3 Peak Hours")
            peak_df = pd.DataFrame(pkg["peak_table"])
            st.dataframe(peak_df, width="stretch", hide_index=True)

        with col_rec:
            st.markdown("### Operator Rebalancing Recommendation")
            rec_bullets = "".join([f"<li>{act}</li>" for act in pkg["recommendation"]["actions"]])
            st.markdown(
                f"<div class='rec-card'><strong>{pkg['recommendation']['headline']}</strong>"
                f"<ul style='margin-top:8px;margin-bottom:0;'>{rec_bullets}</ul></div>",
                unsafe_allow_html=True,
            )

        st.divider()

        # Plain-Language Explanation Panel
        st.markdown("### Why the Model Predicts This Forecast")
        exp_left, exp_right = st.columns([1.15, 0.85])
        with exp_left:
            st.markdown("#### Day-Level Overview")
            st.markdown(pkg["day_summary"])

            st.markdown("#### Top 3 Peak-Hour Explanations")
            for p_exp in pkg["peak_explanations"]:
                st.markdown(
                    f"<div class='peak-card'><strong>Peak #{p_exp['rank']}</strong> — {p_exp['text']}</div>",
                    unsafe_allow_html=True,
                )

        with exp_right:
            st.markdown("#### Quantified Daily Drivers (vs. Typical Day)")
            if pkg["day_drivers"]:
                st.plotly_chart(build_driver_bar_chart(pkg["day_drivers"]), width="stretch")

            with st.expander("Forecast-Time Inputs Available Before Midnight (No Future Leakage)"):
                fcst_temp_avg = float(day_df["fcst_temp_c"].mean())
                fcst_hum_avg = float(day_df["fcst_hum_pct"].mean())
                fcst_wind_max = float(day_df["fcst_wind_kmh"].max())
                fcst_ws_max = int(day_df["fcst_weathersit"].max())
                prev_tot = float(day_df["prev_day_total_cnt"].iloc[0])
                last_wk_tot = float(day_df["lag_168"].sum())
                st.markdown(
                    f"""
                    - **Calendar Schedule:** {pkg['day_type'].capitalize()}
                    - **Day-Ahead Weather Forecast:** Avg {fcst_temp_avg:.1f}°C, Humidity {fcst_hum_avg:.0f}%, Peak Wind {fcst_wind_max:.0f} km/h, Worst Sky State: {WEATHER_LABELS.get(fcst_ws_max)}
                    - **Yesterday's Observed Total:** {prev_tot:,.0f} rentals
                    - **Same Day Last Week Total:** {last_wk_tot:,.0f} rentals
                    """
                )

        st.divider()

        # Explanation Validation & Live What-If Verification
        st.markdown("### Explanation Trust Check (Counterfactual Validation)")
        st.caption(
            "To verify explanations are faithful rather than generic text, we perturb each cited forecast-time "
            "factor and check that the actual model forecast moves in the direction claimed."
        )
        cf_df = pd.DataFrame(pkg["counterfactual_checks"])
        if not cf_df.empty:
            cf_df["Faithful?"] = cf_df["Faithful?"].map(lambda v: "✅ Yes" if v else "❌ No")
            st.dataframe(cf_df, width="stretch", hide_index=True)

        with st.expander("Interactive Live Check: Change a Forecast Factor & Watch the Model Respond"):
            if model_key == "sarimax":
                st.info(
                    "Live perturbation uses the feature-based LightGBM/Ridge/Baseline models directly; "
                    "select LightGBM or Baseline in the sidebar to test live what-if factor shifts."
                )
            else:
                w1, w2, w3 = st.columns(3)
                temp_shift_c = w1.slider("Shift Forecasted Temperature (°C)", -10, 10, 0, step=1)
                force_rain = w2.checkbox(
                    "Force Forecasted Rain / Snow",
                    value=bool(int(day_df["fcst_weathersit"].max()) >= 3),
                )
                toggle_holiday = w3.checkbox(
                    "Treat Day as Public Holiday",
                    value=bool(int(day_df["holiday"].max()) == 1),
                )

                live_model = get_live_day_model(selected_date, model_key, json.dumps(comparison["best_config"]))
                cf_day = day_df.copy()
                if temp_shift_c != 0:
                    cf_day["fcst_temp"] = np.clip(cf_day["fcst_temp"] + temp_shift_c / 41.0, 0.0, 1.0)
                    cf_day["fcst_atemp"] = np.clip(cf_day["fcst_atemp"] + temp_shift_c / 50.0, 0.0, 1.0)
                    cf_day["fcst_temp_minus_prev_day"] = cf_day["fcst_temp"] - cf_day["prev_day_temp"]
                if force_rain:
                    cf_day["fcst_weathersit"] = np.maximum(cf_day["fcst_weathersit"], 3)
                    cf_day["fcst_is_precip"] = 1
                else:
                    cf_day["fcst_weathersit"] = np.minimum(cf_day["fcst_weathersit"], 2)
                    cf_day["fcst_is_precip"] = 0
                cf_day["holiday"] = 1 if toggle_holiday else 0
                if toggle_holiday:
                    cf_day["workingday"] = 0
                elif int(cf_day["weekday"].iloc[0]) in (1, 2, 3, 4, 5):
                    cf_day["workingday"] = 1

                orig_live = live_model.predict(day_df)
                new_live = live_model.predict(cf_day)
                delta_live = float(new_live.sum() - orig_live.sum())

                c_a, c_b = st.columns([0.35, 0.65])
                c_a.metric(
                    "Live Counterfactual Daily Total",
                    f"{new_live.sum():,.0f} bikes",
                    f"{delta_live:+,.0f} vs original forecast",
                )
                if model_key == "baseline":
                    c_a.caption("Notice: Baseline shows 0 change because it ignores weather and holidays!")

                fig_cf = go.Figure()
                fig_cf.add_trace(
                    go.Scatter(x=day_df["hr"], y=orig_live, mode="lines", name="Original Forecast", line=dict(color="#2563eb", width=2.5))
                )
                fig_cf.add_trace(
                    go.Scatter(x=day_df["hr"], y=new_live, mode="lines+markers", name="Perturbed Forecast", line=dict(color="#ea580c", width=2.5, dash="dash"))
                )
                fig_cf.update_layout(
                    height=260,
                    margin=dict(l=10, r=10, t=20, b=10),
                    xaxis_title="Hour of Day",
                    yaxis_title="Predicted Rentals",
                    template="plotly_white",
                )
                c_b.plotly_chart(fig_cf, width="stretch")

    with tab_predict:
        st.subheader("Predict Bike Demand for Any Custom Scenario")
        st.caption(
            "Enter calendar and weather forecast inputs below to run the live trained LightGBM Regressor "
            "(with Ridge Regression comparison) and generate an explainable 24-hour forecast."
        )

        with st.form("custom_demand_form"):
            in_col1, in_col2, in_col3 = st.columns(3)
            with in_col1:
                custom_date = st.date_input(
                    "Target Date",
                    value=date(2012, 12, 19),
                    min_value=date(2011, 1, 1),
                    max_value=date(2015, 12, 31),
                )
                custom_hour = st.slider("Focus Hour of Day (0–23)", 0, 23, 8, step=1)
                default_is_workday = custom_date.weekday() < 5
                custom_holiday = st.checkbox("Public Holiday?", value=False)
                custom_workingday = st.checkbox(
                    "Working Day (office/school day)?",
                    value=default_is_workday and not custom_holiday,
                )

            with in_col2:
                custom_temp_c = st.slider("Forecasted Temperature (°C)", -5.0, 40.0, 14.0, step=0.5)
                custom_atemp_c = st.slider("Feels-Like Temperature (°C)", -5.0, 45.0, 14.0, step=0.5)
                diurnal_curve = st.checkbox(
                    "Apply realistic day/night temperature swing (±3°C)",
                    value=True,
                )

            with in_col3:
                weather_choice = st.selectbox(
                    "Forecasted Sky / Weather Condition",
                    options=list(WEATHER_LABELS.keys()),
                    format_func=lambda k: f"{k}. {WEATHER_LABELS[k]}",
                    index=0,
                )
                custom_hum_pct = st.slider("Forecasted Humidity (%)", 10, 100, 55, step=1)
                custom_wind_kmh = st.slider("Forecasted Wind Speed (km/h)", 0, 65, 12, step=1)

            submitted = st.form_submit_button("Predict Bike Demand", type="primary")

        # Run automatically on initial load as well as on submit so dashboard always displays live output
        _ = submitted
        bundle = get_custom_predictor_bundle(json.dumps(comparison["best_config"]))
        custom_res = predict_custom_scenario(
            models_bundle=bundle,
            target_date=custom_date,
            selected_hour=custom_hour,
            temp_c=custom_temp_c,
            atemp_c=custom_atemp_c,
            hum_pct=custom_hum_pct,
            wind_kmh=custom_wind_kmh,
            weathersit=weather_choice,
            holiday=custom_holiday,
            workingday=custom_workingday,
            apply_diurnal_temp_curve=diurnal_curve,
        )
        c_pkg = custom_res["explanation_package"]
        c_unc = c_pkg["uncertainty"]

        ck1, ck2, ck3, ck4 = st.columns(4)
        ck1.metric(
            f"Predicted at {custom_hour:02d}:00 (LightGBM)",
            f"{custom_res['selected_hour_gbm']:,.0f} bikes/hr",
            f"{custom_res['selected_hour_gbm'] - custom_res['selected_hour_typical']:+.0f} vs typical",
        )
        ck2.metric(
            f"Ridge Comparison at {custom_hour:02d}:00",
            f"{custom_res['selected_hour_ridge']:,.0f} bikes/hr",
        )
        ck3.metric(
            "24-Hour Day Total (LightGBM)",
            f"{custom_res['gbm_hourly'].sum():,.0f} bikes",
            f"{c_pkg['day_delta']:+,d} vs typical",
        )
        ck4.metric("Confidence Level", c_unc["confidence_level"], f"±{c_unc['expected_hourly_band']:.0f}/hr band")

        if c_unc["confidence_level"] == "Low":
            st.error(f"⚠️ {c_unc['summary_text']}")
        elif c_unc["confidence_level"] == "Moderate":
            st.warning(f"ℹ️ {c_unc['summary_text']}")
        else:
            st.success(f"✅ {c_unc['summary_text']}")

        fig_custom = go.Figure()
        hrs_arr = np.arange(24)
        fig_custom.add_trace(
            go.Scatter(
                x=hrs_arr,
                y=custom_res["comparable_hourly"],
                mode="lines",
                name="Typical Comparable Day",
                line=dict(color="#94a3b8", width=2, dash="dot"),
            )
        )
        fig_custom.add_trace(
            go.Scatter(
                x=hrs_arr,
                y=custom_res["gbm_hourly"],
                mode="lines+markers",
                name="LightGBM Forecast",
                line=dict(color="#2563eb", width=3),
            )
        )
        fig_custom.add_trace(
            go.Scatter(
                x=hrs_arr,
                y=custom_res["ridge_hourly"],
                mode="lines",
                name="Ridge Comparison",
                line=dict(color="#f59e0b", width=2, dash="dash"),
            )
        )
        fig_custom.add_trace(
            go.Scatter(
                x=[custom_hour],
                y=[custom_res["selected_hour_gbm"]],
                mode="markers+text",
                name="Selected Hour",
                text=[f"{custom_res['selected_hour_gbm']:.0f}"],
                textposition="top center",
                marker=dict(size=14, color="#dc2626", symbol="star"),
            )
        )
        fig_custom.update_layout(
            height=360,
            margin=dict(l=20, r=20, t=30, b=20),
            xaxis=dict(
                title="Hour of Day",
                tickmode="array",
                tickvals=list(range(0, 24, 2)),
                ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)],
            ),
            yaxis=dict(title="Predicted Rentals / Hour", rangemode="tozero"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            hovermode="x unified",
            template="plotly_white",
        )
        st.plotly_chart(fig_custom, width="stretch")

        ce_left, ce_right = st.columns([1.15, 0.85])
        with ce_left:
            st.markdown(f"#### Why LightGBM Predicts {custom_res['selected_hour_gbm']:,.0f} Bikes at {custom_hour:02d}:00")
            if custom_res["selected_hour_drivers"]:
                for drv in custom_res["selected_hour_drivers"]:
                    st.markdown(f"- **{drv['driver']}:** `{drv['delta']:+.1f}` rentals/hr vs typical comparable hour")
            st.markdown("#### Full-Day Explanation & Rebalancing Plan")
            st.markdown(c_pkg["day_summary"])
            rec_bullets_c = "".join([f"<li>{act}</li>" for act in c_pkg["recommendation"]["actions"]])
            st.markdown(
                f"<div class='rec-card'><strong>{c_pkg['recommendation']['headline']}</strong>"
                f"<ul style='margin-top:8px;margin-bottom:0;'>{rec_bullets_c}</ul></div>",
                unsafe_allow_html=True,
            )
        with ce_right:
            st.markdown("#### Top 3 Peak Hours for Custom Scenario")
            st.dataframe(pd.DataFrame(c_pkg["peak_table"]), width="stretch", hide_index=True)

    with tab_eda:
        st.subheader("Data Cleaning, Preprocessing & Exploratory Data Analysis (EDA)")
        audit = eda_summary["audit"]
        eda = eda_summary["eda"]

        ak1, ak2, ak3, ak4 = st.columns(4)
        ak1.metric("Raw Dataset Rows", f"{audit['raw_rows']:,}", f"{audit['raw_cols']} columns")
        ak2.metric("Missing Values / Duplicates", f"{audit['total_nulls_in_raw']} / {audit['duplicate_timestamp_rows']}", "Clean raw CSV")
        ak3.metric("Continuous Hourly Grid", f"{audit['continuous_grid_rows']:,} hrs", f"+{audit['missing_clock_hours_filled']} gap hours filled")
        ak4.metric("Hourly Demand Range", f"{audit['target_stats']['min']:.0f} – {audit['target_stats']['max']:.0f}", f"Mean {audit['target_stats']['mean']:.1f} / hr")

        st.info(
            "**Preprocessing Summary:** We reindexed `hour.csv` onto a continuous 24/7 hourly clock (filling 165 omitted "
            "night/maintenance hours so `t-24h` and `t-168h` lags never misalign), dropped `casual` and `registered` to "
            "prevent target leakage, and computed all EDA visuals strictly on pre-test observations "
            f"(`{eda['pretest_observed_rows']:,}` hours before `{audit['splits']['test_range'][:10]}`)."
        )

        eda_c1, eda_c2 = st.columns(2)
        with eda_c1:
            hr_df = pd.DataFrame(eda["hourly_profile"])
            fig_hr_eda = px.line(
                hr_df,
                x="hr",
                y="mean_cnt",
                color="day_schedule",
                markers=True,
                title="1. Hourly Demand Curve: Workdays vs. Weekends vs. Holidays",
                labels={"hr": "Hour of Day", "mean_cnt": "Average Rentals / Hour", "day_schedule": "Schedule"},
            )
            fig_hr_eda.update_layout(template="plotly_white", height=360)
            st.plotly_chart(fig_hr_eda, width="stretch")

        with eda_c2:
            mo_df = pd.DataFrame(eda["monthly_trend"])
            fig_mo_eda = px.bar(
                mo_df,
                x="mnth",
                y="mean_cnt",
                color="year_label",
                barmode="group",
                title="2. Seasonal & Year-over-Year Growth (2011 vs. 2012)",
                labels={"mnth": "Month (1-12)", "mean_cnt": "Mean Hourly Rentals", "year_label": "Year"},
            )
            fig_mo_eda.update_layout(template="plotly_white", height=360)
            st.plotly_chart(fig_mo_eda, width="stretch")

        eda_c3, eda_c4 = st.columns(2)
        with eda_c3:
            ws_df = pd.DataFrame(eda["weather_impact"])
            fig_ws_eda = px.bar(
                ws_df,
                x="weather_label",
                y="mean_cnt",
                text="hours",
                color="mean_cnt",
                color_continuous_scale="Blues",
                title="3. Weather Condition Impact (bar labels = observed hours)",
                labels={"weather_label": "Weather Condition", "mean_cnt": "Mean Hourly Rentals"},
            )
            fig_ws_eda.update_layout(template="plotly_white", height=360, showlegend=False)
            st.plotly_chart(fig_ws_eda, width="stretch")

        with eda_c4:
            tc_df = pd.DataFrame(eda["temp_curve"])
            fig_tc_eda = px.line(
                tc_df,
                x="temp_bin_c",
                y="mean_cnt",
                markers=True,
                title="4. Average Bike Rentals by Temperature (°C)",
                labels={"temp_bin_c": "Temperature Bin (°C)", "mean_cnt": "Mean Hourly Rentals"},
            )
            fig_tc_eda.update_layout(template="plotly_white", height=360)
            st.plotly_chart(fig_tc_eda, width="stretch")

        eda_c5, eda_c6 = st.columns(2)
        with eda_c5:
            pre_df = prepare_pretest_eda_frame()
            fig_dist = px.histogram(
                pre_df,
                x="cnt",
                nbins=40,
                title="5. Distribution of Hourly Bike Rentals (Right-Skewed Commute Peaks)",
                labels={"cnt": "Hourly Rentals (cnt)"},
                color_discrete_sequence=["#2563eb"],
            )
            fig_dist.update_layout(template="plotly_white", height=360)
            st.plotly_chart(fig_dist, width="stretch")

        with eda_c6:
            corr_df = pd.DataFrame(eda["correlations"])
            fig_corr = px.imshow(
                corr_df,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="6. Feature Correlation Heatmap (Pre-Test Data)",
            )
            fig_corr.update_layout(template="plotly_white", height=360)
            st.plotly_chart(fig_corr, width="stretch")

    with tab_compare:
        st.subheader("28-Day Held-Out Test Model Comparison (2012-12-04 to 2012-12-31)")
        comp_df = pd.DataFrame(comparison["comparison"])[
            ["model_name", "category", "mae", "rmse", "bias", "runtime_sec", "key_tuning"]
        ].rename(
            columns={
                "model_name": "Model",
                "category": "Approach",
                "mae": "Test MAE (bikes/hr)",
                "rmse": "Test RMSE (bikes/hr)",
                "bias": "Mean Bias",
                "runtime_sec": "28-Day CPU Time (s)",
                "key_tuning": "Main Tuning Results",
            }
        )
        comp_df["Test MAE (bikes/hr)"] = comp_df["Test MAE (bikes/hr)"].round(2)
        comp_df["Test RMSE (bikes/hr)"] = comp_df["Test RMSE (bikes/hr)"].round(2)
        comp_df["Mean Bias"] = comp_df["Mean Bias"].round(2)
        st.dataframe(comp_df, width="stretch", hide_index=True)

        # Visual MAE / RMSE Comparison
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(name="Test MAE", x=comp_df["Model"], y=comp_df["Test MAE (bikes/hr)"], marker_color="#2563eb"))
        fig_comp.add_trace(go.Bar(name="Test RMSE", x=comp_df["Model"], y=comp_df["Test RMSE (bikes/hr)"], marker_color="#64748b"))
        fig_comp.update_layout(barmode="group", height=340, yaxis_title="Error (Rentals per Hour)", template="plotly_white")
        st.plotly_chart(fig_comp, width="stretch")

        st.markdown("### Model Selection Justification")
        st.info(
            "**Selected Model: LightGBM Regressor.** "
            "It achieves the lowest error (MAE & RMSE) across the 28-day test period, trains and forecasts all 28 rolling "
            "days in seconds on CPU (well under the 10-minute budget), captures non-linear interactions between commute "
            "hours, weather, and recent demand momentum, and supports exact additive Shapley explanations via TreeExplainer."
        )

        st.markdown("### Pre-Test Validation Tuning Evidence (2012-11-06 to 2012-12-03)")
        t1, t2, t3, t4 = st.tabs(
            ["1. History Window", "2. Feature Sets", "3. Tree Depth & Leaves", "4. Baseline / Ridge / SARIMAX"]
        )
        with t1:
            st.dataframe(pd.DataFrame(tuning["history_window"]), width="stretch", hide_index=True)
        with t2:
            st.dataframe(pd.DataFrame(tuning["feature_set"]), width="stretch", hide_index=True)
        with t3:
            st.dataframe(pd.DataFrame(tuning["tree_depth_regularization"]), width="stretch", hide_index=True)
        with t4:
            st.dataframe(pd.DataFrame(tuning["baseline_and_linear_and_sarimax"]), width="stretch", hide_index=True)

    with tab_leakage:
        st.subheader("Forecast-Time Inputs, Anti-Leakage Guarantees & Explanation Methodology")
        st.markdown(
            """
            #### 1. How Future Data Leakage Is Prevented
            - **Strict Temporal Cutoff (`D 00:00`):** When forecasting all 24 hours of day `D`, training rows, rolling baselines,
              and lagged ridership features only access observed history strictly before midnight (`<= D-1 23:00`).
            - **Clock-Hour Grid Reindexing:** Because `hour.csv` omits 165 hours (including 2 night hours during the test period),
              we reindex onto a continuous hourly clock before computing 24h, 48h, and 168h lags so lags never misalign.
            - **No Oracle Target Breakdowns:** `casual` and `registered` are excluded entirely.
            - **Legitimate Day-Ahead Weather (No Weather Oracle):** In production, operators receive a noisy 24-hour weather
              forecast rather than realized weather. We simulate calibrated NWP forecast errors (temperature RMSE ~1.7°C,
              humidity ~8.5%, wind ~5.2 km/h, and probabilistic precipitation transitions) and never pass day `D`'s actual observed
              weather into the models.
            """
        )
        sens = comparison["weather_oracle_sensitivity"]
        sens_df = pd.DataFrame(
            [
                {"Weather Input Regime": "Realistic Day-Ahead Weather Forecast (Deployed)", **sens["realistic_forecast_weather"]},
                {"Weather Input Regime": "Oracle Actual Weather (Diagnostic Benchmark Only)", **sens["oracle_observed_weather_diagnostic"]},
            ]
        )
        st.dataframe(sens_df[["Weather Input Regime", "mae", "rmse", "bias"]], width="stretch", hide_index=True)

        st.markdown(
            """
            #### 2. How Explanations Stay Faithful & Operator-Friendly
            - **Comparable-Day Cohort Centering:** Instead of comparing 5:00 PM against a 24-hour global average, we center
              TreeExplainer Shapley values (for LightGBM), linear coefficients (for Ridge), or exogenous/AR components (for SARIMAX)
              against a **typical non-holiday day at the same hour and workday/weekend type**.
            - **Exact Additivity:** The daily and hourly rental impacts sum to the exact difference between the model's prediction
              and a typical comparable day, translated into plain language without raw feature names.
            - **Model-Specific Behavior:** Switching to the *Same Hour Last Week* baseline faithfully drops all weather and holiday
              claims and explains that the prediction is copied directly from 7 days prior.
            - **Honest Uncertainty:** Holidays, adjacent holiday days, forecasted rain/snow, high winds, freezing temperatures,
              or steep recent ridership drops trigger a **Moderate** or **Low** confidence banner using pre-test calibrated error bands.
            """
        )


if __name__ == "__main__":
    main()
