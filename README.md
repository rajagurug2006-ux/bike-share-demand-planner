# Bike-Share Demand Planner with Explainable Forecasts

An end-to-end 24-hour-ahead hourly bike-share demand forecasting and rebalancing planning tool built on the **UCI Bike Sharing Dataset (2011–2012)** with strict anti-leakage guarantees, rolling evaluation over the held-out 28-day test period (`2012-12-04` to `2012-12-31`), and faithful plain-language explanations for operations staff.

> **Demo Video:** `[Link to 3–5 minute demo video — add YouTube/Loom link or MP4 path before submission]`  
> A complete step-by-step recording script covering all 6 required demo checkpoints is provided in [docs/demo_video_script.md](docs/demo_video_script.md).

---

## Key Results (Held-Out 28-Day Test Period: `2012-12-04` to `2012-12-31`)

All models run in rolling 24-hour-ahead mode on CPU (total test runtime under 1 minute) using only information available strictly before midnight (`D 00:00`) and simulated noisy 24-hour weather forecasts:

| Model | Approach | Test MAE (bikes/hr) | Test RMSE (bikes/hr) | 28-Day CPU Time | Key Tuning |
| --- | --- | ---: | ---: | ---: | --- |
| **LightGBM Regressor (Selected)** | Feature-Based Gradient Boosting | **32.43** | **52.68** | 14.90 s | All history (~675d), `calendar_weather` (22 features), `depth=6`, `leaves=31` |
| **Ridge Regression** | Regularized Linear Model | 58.23 | 86.50 | 4.40 s | `alpha=1.0`, `hour x workingday` interaction |
| **SARIMAX (1,0,1)(1,0,0,24)** | Classical Time-Series | 58.53 | 85.27 | 31.85 s | Sliding 45-day window + 24h harmonics & forecast weather |
| **Same Hour Last Week** | Simple Baseline (`t - 168h`) | 62.88 | 110.18 | 0.10 s | Compared `t-24h`, `t-168h`, and 4-week mean |

**Why LightGBM was selected:** It cuts MAE by **48%** and RMSE by **52%** relative to the operational baseline, finishes 28 daily rolling refits in **14.9 seconds** on CPU, models non-linear commute × weather interactions naturally, and produces exact additive Shapley attributions via `TreeExplainer`.

---

## Project Structure

```text
bike-share-demand-planner/
├── app/
│   └── streamlit_app.py             # Interactive planning web app
├── data/
│   ├── raw/                         # UCI Bike Sharing Dataset (hour.csv, day.csv, Readme.txt)
│   └── processed/                   # Generated forecasts, tuning logs, comparison, explanations
├── docs/
│   ├── explanation_methodology.md   # ~1-page explanation method, limitations, and validation
│   ├── demo_video_script.md         # 3–5 min video walkthrough guide
│   └── faculty_presentation_guide.md # Beginner-friendly viva & presentation walkthrough
├── notebooks/
│   └── 01_eda_and_modeling.ipynb    # Step-by-step data cleaning, EDA, and modeling notebook
├── src/
│   ├── config.py                    # Chronological splits, physical scales, constants
│   ├── data_loader.py               # Clock-hour grid alignment & noisy 24h weather simulation
│   ├── eda.py                       # Data cleaning audit, pre-test EDA summaries & CSV export
│   ├── features.py                  # Strictly leakage-free feature engineering & operator groups
│   ├── models/
│   │   ├── baseline.py              # Seasonal baseline (Same Hour Last Week)
│   │   ├── ridge_model.py           # Ridge regression with hour x workingday slots
│   │   ├── ts_model.py              # SARIMAX with weekly/daily Kalman filtering
│   │   └── gbm_model.py             # LightGBM + cohort-centered SHAP TreeExplainer
│   ├── explainability.py            # Plain-language narrator, uncertainty flags & counterfactual check
│   ├── predictor.py                 # Live custom scenario predictor connected to LightGBM & Ridge
│   ├── recommendations.py           # Rebalancing windows & fleet dispatch guidance
│   ├── pipeline.py                  # Validation tuning & 28-day rolling test evaluation
│   └── generate_artifacts.py        # Precompute explanations & pre-test calibrated uncertainty
└── tests/
    ├── test_no_leakage.py           # Anti-leakage, lag-alignment, and forecast-weather tests
    ├── test_explainability.py       # SHAP additivity, plain-language, and faithfulness tests
    └── test_eda_and_predictor.py    # Data cleaning audit, pre-test EDA & custom predictor tests
```

---

## Quickstart & Run Instructions

### 1. Create Environment and Install Dependencies
From the project root (`bike-share-demand-planner/`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(On Linux/macOS, activate `.venv/bin/activate` and run `pip install -r requirements.txt`.)*

### 2. Run Data Cleaning/EDA, Validation Tuning & 28-Day Rolling Evaluation (Optional — artifacts included)
```powershell
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe -m src.pipeline
.\.venv\Scripts\python.exe -m src.generate_artifacts
```

### 3. Run Automated Anti-Leakage & Explainability Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 4. Launch the Web App
```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.

The dashboard includes five interactive tabs:
1. **Daily Forecast & Explanation** — Date picker, normal/holiday/storm presets, model selector, predicted vs. actual hourly chart, top 3 peak hours, plain-language SHAP explanations, rebalancing actions, and counterfactual trust checks.
2. **Predict Custom Demand** — Interactive input form (date, hour, weather, temperature, humidity, wind, holiday) connected live to the trained LightGBM and Ridge models.
3. **Exploratory Data Analysis** — Data cleaning audit and interactive charts covering hourly commute vs. weekend curves, seasonal growth, weather sensitivity, demand distribution, and correlations.
4. **Model Comparison & Tuning** — Full 28-day test comparison table and November validation tuning results.
5. **Leakage & Explanation Method** — Anti-leakage guarantees, weather forecast vs. oracle sensitivity, and explanation design.

---

## Anti-Leakage & Forecast-Time Input Decisions

1. **Strict `D 00:00` Cutoff:** Predictions for all 24 hours of day `D` only use ridership history strictly before midnight (`<= D - 1 23:00`).
2. **Clock-Hour Grid Reindexing:** `hour.csv` omits 165 hours across 2011–2012 (including 2 night hours in December 2012). We reindex onto a complete hourly clock before shifting lags so `t - 24h` and `t - 168h` never misalign across gaps.
3. **Excluded Columns:** `casual` and `registered` are completely excluded.
4. **No Weather Oracle:** Realized next-day weather is never fed into the models. Instead, we generate a reproducible noisy 24-hour weather forecast (calibrated to realistic NWP errors: ~1.7°C temperature RMSE, ~8.5% humidity RMSE, ~5.2 km/h wind RMSE, and stochastic weather-state transitions).
