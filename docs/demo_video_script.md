# Demo Video Recording Guide (Target Length: 3:30 – 4:30)

This script walks through all 6 required items using the running Streamlit app (`streamlit run app/streamlit_app.py`). Make sure your browser zoom is 100% and window width is at least 1280px so all charts and tables are crisp.

---

## 0:00 – 0:30 | 1. Normal Day Walkthrough (2012-12-19, Wednesday)
- **Action:** Keep the sidebar preset on **Normal Day (`2012-12-19`)** and model on **LightGBM Regressor (Selected)**.
- **Show:**
  1. Top KPI strip (Forecasted Daily Total, Actual Daily Total, 28-day MAE/RMSE, and **High Confidence** banner).
  2. **Predicted vs. Actual Hourly Chart** (highlight the morning ~8 AM and evening ~5–6 PM commute peaks with red stars and shaded error band).
  3. **Top 3 Peak Hours Table** and **Operator Rebalancing Recommendation** (point out when crews should stage bikes before 8 AM and clear downtown docks before 5 PM).
  4. **Day-Level Overview & Peak-Hour Explanations** — read 1–2 quantified reasons aloud (e.g., *"about X more/fewer rentals due to forecasted temperature / recent ridership momentum"*), explaining what that means for van dispatch.

## 0:30 – 1:10 | 2. Model Switch to Baseline
- **Action:** In the sidebar, switch **Forecasting Model** from **LightGBM Regressor (Selected)** to **Same Hour Last Week (Baseline)**.
- **Show:**
  1. Point out the **28-Day Test Error Summary** in the sidebar jumping up (MAE & RMSE roughly double vs LightGBM).
  2. Show how the **predicted curve** shifts to copy last Wednesday (`2012-12-05`) verbatim.
  3. Read the **Explanation Panel** — highlight that the explanation faithfully updates: it drops all weather/temperature claims and explicitly states it is copying last week's count directly.
- **Action:** Switch back to **LightGBM Regressor (Selected)**.

## 1:10 – 2:00 | 3. Unusual Day (Holiday & Bad Weather)
- **Action:** Click **Holiday (`2012-12-25`, Christmas Day)** in the sidebar, then click **Storm Day (`2012-12-26`)**.
- **Show:**
  1. On **Christmas Day (`2012-12-25`)**: show the red **Low Confidence** alert banner explaining *why* (public holiday appears in <3% of training days + forecasted cold/rain + low prior-day demand), the wider expected error band, and the cautious skeleton-crew recommendation.
  2. On **Storm Day (`2012-12-26`)**: show how LightGBM predicts much lower demand due to forecasted rain/snow and Christmas-week momentum, and explain honestly why the model still slightly over-predicts (the dataset does not encode the post-Christmas retail/office slowdown explicitly).

## 2:00 – 2:50 | 4. Model Comparison & Tuning View
- **Action:** Click the **📊 Model Comparison & Tuning** tab.
- **Show:**
  1. Walk through all 4 models in the comparison table: *Same Hour Last Week*, *Ridge Regression*, *SARIMAX*, and *LightGBM* (compare MAE, RMSE, and 28-day CPU runtime).
  2. State why **LightGBM Regressor** was selected: lowest MAE and RMSE, fast (~20s for 28 rolling days on CPU), handles non-linear hour × weather interactions cleanly, and provides exact additive TreeExplainer attributions.
  3. Click through 1–2 tabs in **Pre-Test Validation Tuning Evidence** (History Window, Feature Sets, Tree Depth) to show how settings were chosen on the November validation month before touching December test data.

## 2:50 – 3:40 | 5. Explanation Validation Check
- **Action:** Switch back to **📅 Daily Forecast & Explanation** tab (pick `2012-12-12` or `2012-12-25`) and scroll to **Explanation Trust Check (Counterfactual Validation)**.
- **Show:**
  1. Point to the automated **Counterfactual Validation Table** confirming every cited driver moves the model in the claimed direction (`✅ Yes`).
  2. Open **Interactive Live Check: Change a Forecast Factor & Watch the Model Respond**.
  3. Toggle **Force Forecasted Rain / Snow** or shift **Forecasted Temperature** by `-8°C` — show the orange dashed counterfactual curve dropping live in the direction stated by the explanation. (Optionally switch to Baseline to show it stays at `0` shift!)

## 3:40 – 4:15 | 6. Leakage Statement (30 seconds)
- **Action:** Click **🛡️ Leakage & Explanation Method** tab.
- **Say clearly:**
  - Every forecast for day `D` is issued strictly at midnight (`D 00:00`) using only ridership lags `>= 24 hours` on a continuous clock-hour grid (`casual` and `registered` are excluded).
  - Because an operator does not know tomorrow's exact realized weather, we simulate a realistic 24-hour weather forecast with calibrated NWP errors (~1.7°C temp RMSE, ~8.5% humidity RMSE, probabilistic rain transitions) and show the benchmark gap against oracle weather right in the table.
