# HelioCast TR — demo

Hourly output forecast for licensed YEKDEM solar plants in Türkiye, 1–3 days ahead, with a calibrated 80% interval.
The demo replays the test year (November 2025 – October 2026) from saved result files in `data/`; it needs no EPİAŞ login.

Tabs (Turkish / English):
- **Forecast:** actual output vs LightGBM and CLIPER for any week; hard hours (zero price, after snow, missing weather) are shaded; CSV download.
- **Accuracy:** error and skill by horizon, month and season; interval coverage; standard evaluation (RMSE skill, CRPS, reliability, Diebold–Mariano; `11_evaluation`).
- **Where is it hard?:** error analysis (weather type, zero-price holidays, snow, missing weather data, worst days).
- **Why this forecast?:** SHAP contribution of each feature group for a chosen hour.
- **Cost and impact:** approximate imbalance cost in TL and SDG 7/13 indicators.
- **Bidding strategy:** D+1 bid strategies under the Turkish imbalance rules (asymmetric prices, 10% tolerance) vs the median bid (`12_bidding`).
- **Live forecast:** the daily forecast made by `live_forecast.py` (GitHub Actions, 10:05 Türkiye time) and, when EPİAŞ secrets are set, a live scorecard.
- **Project and data:** map of the 12 weather locations and how the model works.
- **Try your own plant (prototype):** upload hourly output (CSV) and plant locations; the app downloads archived DWD ICON forecasts
  from Open-Meteo, trains a plant-specific LightGBM quantile model, back-tests it against persistence and forecasts the next 3 days.
  Example data: the national series with its 12 locations (`prep_example_data.py` rebuilds it). Open-Meteo's free API is for non-commercial use.

`tools/prep_demo_data.py` rebuilds the extra demo files (`demo_flags.parquet`, `demo_zero_price_profile.csv`,
`weather_points.csv`, copies of `error_*.csv`) from the project Drive. Turkey outline: Natural Earth (public domain).

SIC AI Capstone, Group 2 · Hilal Yiğit, Resul Argın, Barış Uyğun, Büşra Gündoğdu · Instructor: Eda Nur Saruhan
