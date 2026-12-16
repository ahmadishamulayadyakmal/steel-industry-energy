Moved to https://github.com/ahmadishamulayadyakmal/industrial-ml-benchmarks/tree/main/steel-energy

# Steel Industry Energy — Predicting a Steel Plant's Electricity Use

How much electricity will a steel plant use in the next 15 minutes — and can
that forecast help schedule heavy loads? This project predicts `Usage_kWh`
per 15-minute interval for a steel plant in Gwangyang, South Korea, from the
plant's own history and the calendar, so loads can be planned a day ahead
instead of reacted to after the fact.

Data: UCI Steel Industry Energy Consumption, dataset 851, DOI 10.24432/C52G8C
(Sathishkumar V E, Changsun Shin, Yongyun Cho) — DAEWOO Steel Co. Ltd, 2018,
15-minute resolution, 35,040 rows. See [`data/README.md`](data/README.md) for
the download and [`docs/REFERENCES.md`](docs/REFERENCES.md) for the citation.

## Headline results (honest evaluation)

The headline metric is a **time-based** test set: the final model is trained
on January–October 2018 and evaluated once on the untouched November–December
2018. Features use only information available *before* each interval (lags of
past usage and CO2, rolling means, calendar). `Load_Type` is excluded
everywhere — it is derived from the target — and same-interval CO2 / reactive
power are excluded from the forecast model (see below).

| Model | Test RMSE | Test MAE | Test R² | Bias |
|---|---:|---:|---:|---:|
| **HistGB baseline (recommended final model, Notebook 02)** | **8.36 kWh** | **4.09 kWh** | **0.9278** | −0.26 |
| XGBoost (tuned model, depth 6, lr 0.05, 500 trees) | 8.52 kWh | 4.25 kWh | 0.9251 | +0.12 |
| Hour-of-week mean (naive) | 20.14 kWh | 12.30 kWh | 0.5816 | +2.78 |
| Persistence, 24 h ago (naive) | 26.66 kWh | 14.36 kWh | 0.2667 | +0.62 |

RMSE in kWh per 15-minute interval; test mean usage is 24.9 kWh (n = 5,856).
The tuned XGBoost was selected on October validation (RMSE 10.55, R²
0.9002, ahead of LightGBM 10.57 and HistGB 10.68) and refit on Jan–Oct before
the single test evaluation — but it does **not** beat the HistGB baseline on
the test set: HistGB scores 8.36 locally and 8.43 on Kaggle CPU, against
XGBoost's 8.52 in both environments. The validation edge did not carry over
to November–December (which are easier months than October: val RMSE ≈ 10.6
vs test ≈ 8.5), so the honest reading is that all three boosters are
equivalent here and the signal lives in the lags and the daily rhythm, not
in the choice of booster — and HistGB, not the tuned XGBoost, is the
recommended final model. (Caveat: HistGB was trained Jan–Sep only while
XGBoost was refit Jan–Oct, yet HistGB still wins on test.) Full per-model
tables are in `outputs/nb02_baseline_results.csv`,
`outputs/nb03_tuning_results.csv` and `outputs/nb04_honest_evaluation.csv`;
residual analysis is in Notebook 04 and `figures/`.

Three findings matter more than the raw numbers:

1. **The near-perfect score is a meter reading, not a forecast.** Fed the
   same-interval CO2 and reactive-power measurements, the same model scores
   test R² = 0.9982 (RMSE 1.32 kWh) — the published ≈0.99, reproduced. But
   those measurements only exist after the interval ends, so they cannot
   drive a schedule decided in advance. The headline above uses only past
   information. Any R² ≈ 0.99 reported on this dataset with a random split
   is reporting the meter.
2. **`Load_Type` is target leakage.** It is a binning of `Usage_kWh` itself.
   On a calendar-only model it lifts random-split R² from 0.71 to 0.78 —
   seven points of "skill" from a label derived from the answer. It is
   excluded from every feature set in this project.
3. **Errors concentrate in working hours.** Test RMSE is ~1 kWh at night but
   12–14 kWh at 09:00–17:00, and MAE reaches 18.6 kWh in the high-load band
   (>80 kWh). The night trough is predictable; the working-day plateau is
   where the reserve margin belongs.

## What the forecast implies for load scheduling

- **The daily rhythm is the schedule.** Working hours run ~08:00–21:00 with a
  plateau near 55 kWh and a lunch dip at 12:00; nights idle near 4 kWh.
  Flexible loads (charging, pre-heating, batch preparation) belong in the
  night trough or the 12:00 dip, not on top of the 09:00–11:00 and 14:00–17:00
  plateaus.
- **A day-ahead forecast is good enough to plan on.** At ~8.5 kWh RMSE per
  15-minute interval against a 24.9 kWh mean, a schedule built on the forecast
  will rarely be surprised — except during working hours, where the margin
  should be larger.
- **Weekends are a different plant.** Weekend mean use (11.7 kWh) is roughly
  one-third of weekday use (33.6 kWh); weekend scheduling needs the weekend
  pattern, not a scaled-down weekday forecast.

## Notebooks

| Notebook | Contents |
|---|---|
| `01_eda.ipynb` | Load patterns, time structure, correlations, the BOM and sorting quirks, and both leakage traps |
| `02_baseline.ipynb` | Naive baselines + HistGB forecast model; nowcast diagnostic (R² ≈ 0.998) |
| `03_tuned_model.ipynb` | HistGB vs LightGBM vs XGBoost vs RandomForest on October validation; feature importance |
| `04_honest_evaluation.ipynb` | Final model on the untouched Nov–Dec test set, random-split comparison, `Load_Type` leakage demo, residuals, scheduling recommendations |

Each notebook is self-contained: it downloads `data.csv` from UCI itself
(with SHA-256 verification) when no local copy is present, so the same file
runs locally and on Kaggle (CPU, internet enabled, no Kaggle dataset needed).

## Reproduce

```bash
pip install -r requirements.txt
python -m jupyter execute notebooks/01_eda.ipynb  # or open in Jupyter
# data downloads automatically from UCI on first run (see data/README.md)
```

Shared logic also lives in `src/` (`load_data.py`, `features.py`); the
notebooks inline the same code so they run standalone on Kaggle.
`build_notebooks.py` regenerates the notebooks; `push_kaggle_cpu.py` is the
helper used to push them to Kaggle CPU.

## Kaggle verification

All four notebooks were also run on Kaggle CPU (private kernels, internet
enabled, data downloaded from UCI inside the notebook, 0 GPU seconds used):

- [01 — EDA](https://www.kaggle.com/code/ahmadishamul/steel-energy-01-eda) — COMPLETE
- [02 — Baseline](https://www.kaggle.com/code/ahmadishamul/steel-energy-02-baseline) — COMPLETE
- [03 — Tuned Model](https://www.kaggle.com/code/ahmadishamul/steel-energy-03-tuned-model) — COMPLETE
- [04 — Honest Evaluation](https://www.kaggle.com/code/ahmadishamul/steel-energy-04-honest-evaluation) — COMPLETE

The Kaggle runs reproduce the local headline and tuning numbers exactly
(test RMSE 8.52, MAE 4.25, R² 0.9251; validation winner XGBoost RMSE 10.55,
R² 0.9002) — with one exception: Notebook 02's HistGB baseline scores test
RMSE 8.43 on Kaggle vs 8.36 locally (val 10.66 vs 10.68), a small
cross-environment difference. Full evidence — kernel IDs, run times, session
logs and the local-vs-Kaggle table — is in
[`outputs/kaggle_verification.md`](outputs/kaggle_verification.md), re-checked
live 2026-12-02 (all four session logs complete, 0 errors).

Result tables exported from the executed notebooks live in `outputs/`
(`nb02_baseline_results.csv`, `nb03_tuning_results.csv`,
`nb03_feature_importance.csv`, `nb04_honest_evaluation.csv`,
`nb04_rmse_by_hour.csv`, `nb04_mae_by_load_level.csv`,
`nb04_bias_by_month.csv`, `nb04_worst_days.csv`); key figures are in
`figures/*.svg`.

## License

- Code in this repository: MIT (see `LICENSE`).
- Data: CC BY 4.0 under the UCI repository-wide policy — **with a caveat**:
  dataset 851 itself carries no explicit license field (the UCI API returns
  `license: null` for id 851). The repository policy is the basis for the
  CC BY 4.0 verdict. The creators (Sathishkumar V E, Changsun Shin, Yongyun
  Cho) are attributed and the DOI (10.24432/C52G8C) cited regardless. Data is
  not committed to this repository; the notebooks download it from UCI.
