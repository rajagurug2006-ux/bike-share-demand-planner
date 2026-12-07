# Explanation Methodology, Limitations, and Validation

## 1. Design Goal: Faithful, Operator-Ready Explanations Without Leakage

Operations staff need to know **why** tomorrow's forecast differs from a normal comparable day—especially during peak commute or leisure hours—without reading raw model variables (`hum`, `lag_168`, `weathersit`) or seeing explanations that contradict the model. Every explanation in this system is generated **directly from the active model** using **only inputs available before midnight (`D 00:00`)** on the forecast issue date.

---

## 2. How Explanations Are Derived Per Model

### A. Selected Model (`LightGBM Regressor`): Cohort-Centered Additive SHAP
Standard SHAP values explain how a prediction differs from a *global* 24-hour mean (~190 rentals/hr). For an hourly bike-share planner, that is unhelpful because it trivially tells the operator that *"5:00 PM is higher than 3:00 AM"* every single day.

Instead, we compute **exact `shap.TreeExplainer` attributions** on the rolling LightGBM model trained up through `D - 1 23:00` and center them against the **recent non-holiday cohort of the exact same `(hour, workingday)` slot**:

$$\hat{y}(x_{D,h}) - \bar{\hat{y}}_{\mathcal{R}(h, w)} = \sum_{j} \Big(\phi_j(x_{D,h}) - \bar{\phi}_{j,\mathcal{R}(h,w)}\Big)$$

By linearity of expectation, these centered Shapley differences **sum exactly** to the gap between tomorrow's raw prediction and a typical comparable day at that exact hour (verified to $< 10^{-5}$ rentals in automated unit tests). We aggregate the 22 model features into plain-language operator concepts (*Forecasted temperature*, *Forecasted rain / sky conditions*, *Forecasted humidity & wind*, *Holiday & adjacent-day schedule*, *Seasonal & year-over-year level*, and *Time-of-day & weekday pattern*), summing across the 24 hours for the day-level overview and reading individual hours for the top 3 peak-hour cards.

### B. Alternative Models (Model-Switch Faithfulness)
When the user switches the model selector in the app, the explanation engine switches too:
- **Same Hour Last Week (Baseline):** Faithfully states that the prediction is copied verbatim from 7 days prior (`D - 7`) and **never cites weather or holidays**, because the baseline ignores them.
- **Ridge Regression:** Uses exact linear feature-weight differences $w_j (x_{D,h,j} - \bar{x}_{\mathcal{R}(h,w),j})$ grouped into the same operator concepts.
- **SARIMAX:** Decomposes forecasts into exact exogenous regression contributions (weather, holiday, calendar) plus the autoregressive/24h-seasonal state carryover from recent days.

---

## 3. Honest Uncertainty Signaling

Before issuing any forecast, `assess_forecast_uncertainty` inspects **strictly forecast-time signals**:
- Public holidays (`holiday == 1`, $<3\%$ of historical days) or holiday-adjacent days (e.g., Dec 24 & Dec 26)
- Forecasted rain/snow, peak wind $\ge 30\text{ km/h}$, average humidity $\ge 88\%$, or near-freezing temperatures $\le 4^\circ\text{C}$
- Sharp prior-day ridership drops ($< 55\%$ of typical comparable volume) or steep 7-day vs. 28-day slowdowns

Unusual conditions lower the confidence badge to **Moderate** or **Low** and widen the displayed `± MAE` error band using empirical error regimes calibrated strictly on the **pre-test validation month (`2012-11-06` to `2012-12-03`)**: `±32 rentals/hr` on normal days vs. `±66 rentals/hr` on unusual days for LightGBM.

---

## 4. Validation & Observed Limitations

### Counterfactual Perturbation Validation
To verify that explanations reflect actual model behavior rather than post-hoc boilerplate, `validate_explanation_counterfactuals` perturbs each cited day-level driver in `test_explanations.json` (e.g., warming forecasted temperature back to the seasonal reference, clearing forecasted precipitation, or toggling the holiday flag) and re-runs `model.predict()`:
- **Same Hour Last Week (Baseline):** **56 / 56 (100.0%)** checks passed (changing weather/holidays causes 0 shift; shifting last week's count moves the forecast 1-for-1).
- **Ridge Regression:** **93 / 98 (94.9%)** checks passed.
- **LightGBM Regressor (Selected):** **80 / 92 (87.0%)** checks passed (including **4 / 4** on the normal day `2012-12-19`, **3 / 3** on Christmas `2012-12-25`, and **4 / 4** on storm day `2012-12-26`).
- **SARIMAX:** **64 / 80 (80.0%)** checks passed across exogenous perturbations.

### Known Limitations
1. **Day-aggregated vs. hourly mixed-sign effects:** The 12/92 LightGBM counterfactual mismatches occur when a single day contains mixed hourly states (e.g., 23 dry hours and 1 noisy simulated rain hour), or when collinear calendar/temperature splits interact non-linearly across trees when perturbed one group at a time.
2. **Unencoded calendar regimes (Dec 26–31):** The UCI dataset marks Dec 25 as a holiday, but not Dec 24 or Dec 26–31 when offices and schools remain closed. Although our model flags Dec 26 as *Low Confidence* due to holiday adjacency, forecasted rain, and Dec 25's low volume, its point forecast (`1,513`) still over-predicts the realized total (`441`) because the training features exclude raw ridership lags (tuned out on November validation due to Hurricane Sandy shock propagation).
3. **24-hour weather simulation vs. real NWP archives:** Because `hour.csv` stores observed weather rather than historical weather forecasts, we evaluate using calibrated NWP forecast noise rather than an oracle weather table.
