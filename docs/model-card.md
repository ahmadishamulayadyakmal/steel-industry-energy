# Model Card — Steel Industry Energy Consumption Forecast

## Model details

- **Task:** regression — predict `Usage_kWh` (energy per 15-minute interval)
  for a steel plant, from information available before the interval.
- **Recommended final model:** HistGradientBoosting regressor (Notebook 02
  baseline, trained Jan–Sep 2018) — test RMSE 8.36 kWh, MAE 4.09 kWh,
  R² 0.9278. It beats the tuned model below on the test set in both
  environments (local 8.36, Kaggle CPU 8.43), so it is the model to use.
- **Tuned model (reported outcome, not the final pick):** XGBoost regressor,
  500 trees, learning rate 0.05, max depth 6, `random_state=0`. Selected on
  October 2018 validation (RMSE 10.55, MAE 5.16, R² 0.9002), then refit on
  train + validation (Jan–Oct 2018) — but its test RMSE (8.52) did not beat
  the HistGB baseline, so the tuning edge did not generalise to Nov–Dec.
- **Features (16, forecast set only):** hour, day-of-week, month, weekend
  flag, cyclical hour (sin/cos), NSM, usage lags (15 min, 1 h, 24 h, 1 week),
  lagged CO2 (15 min, 24 h), rolling mean/std of past usage (1 h, 24 h).
  Top gain importances: lagged CO2 (15 min) 0.789, usage lag 15 min 0.149.
- **Training data:** 28,512 intervals (Jan–Oct 2018) after dropping the first
  7 days for lag history; test data: 5,856 intervals (Nov–Dec 2018).

## Intended use

Day-ahead load scheduling for a steel plant: which hours can take flexible
load, and how much reserve to hold during working hours. Not intended for
real-time control or for peak-demand billing (15-minute resolution hides
sub-interval peaks).

## Metrics (tuned XGBoost — time-based test, Nov–Dec 2018)

| Metric | Value |
|---|---:|
| RMSE | 8.52 kWh per 15-min interval |
| MAE | 4.25 kWh |
| R² | 0.9251 |
| Bias (pred − actual) | +0.12 kWh |
| Test mean usage | 24.9 kWh (n = 5,856) |

The tuned XGBoost does **not** beat the baseline on this test set: the
recommended final model, HistGB (Notebook 02), scores test RMSE **8.36** /
MAE 4.09 / R² 0.9278 locally and 8.43 / 4.15 / 0.9268 on Kaggle CPU. Use
HistGB for scheduling; the XGBoost numbers above are the reported
tuned-model outcome.

Comparison points (same test set unless noted): HistGB baseline 8.36 / 4.09 /
0.9278 (trained Jan–Sep only); hour-of-week mean 20.14 / 12.30 / 0.5816;
persistence 26.66 / 14.36 / 0.2667. Random 80/20 split, same features and
model: RMSE 9.58, R² 0.9158 — shown for comparison only; the time-based
number above is the headline.

## What was deliberately excluded (leakage)

- **`Load_Type`** (Light / Medium / Maximum Load): derived from `Usage_kWh`
  itself. A calendar-only model gains R² 0.71 → 0.78 from it on a random
  split — leakage, not skill. Excluded from every feature set.
- **Same-interval CO2, reactive power, power factors:** measured in the same
  15 minutes as the target; a model fed them scores test R² = 0.9982
  (RMSE 1.32 kWh) but can only "predict" an interval after it happened.
  Kept as a diagnostic only (Notebooks 02 and 04).

## Error analysis

- By hour: RMSE ~1 kWh at night (00:00–07:00), 12–14 kWh at 09:00–17:00.
- By load level (MAE): idle (<10 kWh) 1.05; low (10–40) 8.36; mid (40–80)
  7.83; high (>80) 18.63.
- By month: bias −0.24 kWh (Nov), +0.46 kWh (Dec).
- Worst days (daily RMSE): 2018-11-27 (17.97), 2018-12-19 (17.19),
  2018-11-17 (15.08).

## Limitations

- Single plant, single year (2018). No weather, production-schedule or
  tariff data — the model learns the plant's own rhythm, not why it changes.
- Monthly means drift (Jan 42 kWh vs Dec 20 kWh); retrain on a rolling
  window in production if the plant's regime changes.
- CO2 is exactly 0 in 59.9% of intervals (idle hours).
- October validation (RMSE ≈ 10.6) is harder than the Nov–Dec test (≈ 8.5);
  do not compare validation and test numbers as if they were the same
  difficulty.

## Data

UCI Steel Industry Energy Consumption, dataset 851, DOI 10.24432/C52G8C,
DAEWOO Steel Co. Ltd, Gwangyang, South Korea, 2018, 35,040 rows, 11 columns.
SHA-256 of `data.csv`:
`9b1cee6f9cb9cd9df2b95814ca90a9a2ff15b7f5f1fba0fae3c643e82072eacc`.
License: CC BY 4.0 per the UCI repository-wide policy, with the caveat that
dataset 851 itself has no explicit license field (API returns `license:
null`). Creators attributed; DOI cited. Data is downloaded by the notebooks
from UCI and is not committed to the repository.

## Reproducibility

Notebooks `01`–`04` in `notebooks/` (executed, outputs included) and
`build_notebooks.py` (generates them). Requirements in `requirements.txt`
(includes `jupyter`). Result tables exported from the executed notebooks are
in `outputs/` and key figures in `figures/*.svg`. All notebooks were
executed end-to-end on the real data with zero errors (locally and on Kaggle
CPU); see the README and `outputs/kaggle_verification.md` for the Kaggle
evidence, including the one number that differs slightly across
environments (HistGB test RMSE 8.36 local vs 8.43 Kaggle).
