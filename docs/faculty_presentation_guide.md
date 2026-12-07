# College Faculty Presentation Guide: Bike-Share Demand Planner

This guide explains every stage of the **Bike-Share Demand Planner** project in simple, non-technical language so you can present the project clearly to your faculty panel.

---

## 1. Problem Statement (Why This Project Matters)
City bike-sharing services lose rides when popular stations run empty (e.g., residential neighborhoods at 8:00 AM) or fill completely (e.g., downtown offices at 8:30 AM). Operations teams move bikes between stations using vans, so they need:
1. **Accurate hourly forecasts** for all 24 hours of tomorrow.
2. **Clear plain-language explanations** of *why* demand is expected to be high or low (operations staff will not trust a black-box number).
3. **Honest confidence alerts** on unusual days such as holidays or storms.

---

## 2. Dataset & Preprocessing (`src/data_loader.py`, `src/eda.py`)
- **Dataset:** UCI Bike Sharing Dataset (`data/raw/hour.csv`), covering **17,379 hourly records** across **2011 and 2012** (target column: `cnt` = total hourly rentals).
- **Data Quality Audit:**
  - `0` missing values and `0` duplicate timestamps in the raw CSV.
  - However, **165 late-night/maintenance hours** are omitted from `hour.csv`. If we naively shifted rows by 24 or 168 positions, lags would shift onto the wrong clock hour!
  - **Fix:** We reindex the data onto a continuous **17,544-hour clock grid** before creating any lag features.
- **Anti-Leakage Rules:**
  - Dropped `casual` and `registered` because their sum equals `cnt`.
  - Enforced a strict **midnight (`D 00:00`) cutoff**: predicting tomorrow only uses historical ridership up to `D - 1 23:00`.
  - Replaced tomorrow's actual observed weather with a **realistic noisy 24-hour weather forecast** (calibrated ~1.7°C temperature RMSE, ~8.5% humidity RMSE, ~5.2 km/h wind RMSE, and stochastic weather-state transitions).

---

## 3. Exploratory Data Analysis (EDA) Findings (`notebooks/01_eda_and_modeling.ipynb`)
- **Workdays vs. Weekends:** Workdays have two sharp rush-hour peaks (**8:00 AM** and **5:00–6:00 PM**), while weekends and holidays peak gently around **12:00 PM – 3:00 PM**.
- **Year-over-Year Growth:** 2012 rentals are roughly **60% higher** than 2011 due to fleet expansion.
- **Weather Impact:** Warm, clear weather drives high demand; rain, snow, high humidity, and freezing temperatures sharply reduce ridership.

---

## 4. Model Comparison & Tuning (`src/pipeline.py`)
We evaluated four models in **rolling 24-hour-ahead mode** over the held-out **last 28 days (`2012-12-04` to `2012-12-31`)**:
1. **Same Hour Last Week (Baseline):** Copies `t - 168h` (`MAE = 62.88`, `RMSE = 110.18`, `0.10 s`).
2. **Ridge Regression:** Regularized linear regression with `hour × workingday` interactions (`MAE = 58.23`, `RMSE = 86.50`, `4.40 s`).
3. **SARIMAX `(1,0,1)(1,0,0,24)`:** Classical time-series model with daily seasonality and exogenous weather (`MAE = 58.53`, `RMSE = 85.27`, `31.85 s`).
4. **LightGBM Regressor (Selected Best Model):** Gradient boosted trees (`MAE = 32.43`, `RMSE = 52.68`, `14.90 s`).

**Hyperparameter Tuning (done strictly on November 2012 validation data):**
- Tested **History Window** (`180d`, `365d`, `All ~675d`) -> **All history** performed best.
- Tested **Feature Sets** (`calendar_weather` 22 features, `basic_lags` 29 features, `full_features` 35 features) -> **`calendar_weather`** performed best because raw lags propagated Hurricane Sandy shocks from late October into November.
- Tested **Tree Depth & Regularization** -> Balanced **`max_depth=6`, `num_leaves=31`, `min_child_samples=25`** beat shallow (`depth=4`) and overfitted deep (`depth=8`) trees.

---

## 5. Explainable AI & Trust Validation (`src/explainability.py`)
- **Cohort-Centered SHAP:** Standard SHAP compares 5:00 PM against the 24-hour average (~190 bikes/hr), which is unhelpful. Instead, we center LightGBM's exact `TreeExplainer` SHAP values against a **typical non-holiday day at the exact same `(hour, workingday)` slot**.
- **Plain-Language Mapping:** Raw feature names like `hum` or `lag_168` never appear in the dashboard—everything is mapped to human concepts (*Forecasted temperature*, *Forecasted rain / sky conditions*, *Holiday & adjacent-day schedule*, etc.).
- **Model-Switch Faithfulness:** Switching to *Same Hour Last Week* removes weather/holiday claims and states it simply copied last week's count.
- **Counterfactual Validation:** Automatically perturbs cited factors (e.g., warming temperature or adding rain) and checks that `model.predict()` shifts in the exact direction claimed.

---

## 6. Common Faculty Viva Questions & Answers
- **Q: Why did you choose LightGBM over SARIMAX or Deep Learning?**  
  A: LightGBM cuts MAE by **48%** vs. the baseline, runs 28 daily rolling refits in **14.9 seconds on CPU**, naturally captures non-linear commute × weather interactions, and provides exact additive Shapley explanations.
- **Q: How do you prove there is no data leakage?**  
  A: We run automated unit tests (`pytest`) that verify zero oracle columns (`casual`, `registered`, realized next-day weather) enter the models and that corrupting future counts on or after day `D` leaves day `D` features completely unchanged.
- **Q: Why does the model over-predict on Dec 26 (`2012-12-26`)?**  
  A: The dataset marks Dec 25 as a holiday, but not the Dec 26–31 office/school holiday week. Our uncertainty detector honestly flags Dec 26 as **Low Confidence** due to holiday adjacency, forecasted rain, and Dec 25's low ridership.
