# Kaggle verification — steel-energy-01 to 04

All four notebooks were run on Kaggle CPU (private kernels, internet enabled,
data downloaded from UCI inside the notebook, 0 GPU seconds used). Status was
re-checked live on **2026-12-02** via `list_notebook_session_output`: every
session log ran to completion with **0 error entries** (no
`PapermillExecutionError`, no traceback).

| Kernel | ID | Version | Last run (UTC) | Log entries | Errors |
|---|---|---:|---|---|---:|
| [01 — EDA](https://www.kaggle.com/code/ahmadishamul/steel-energy-01-eda) | 148579034 | v1 | 2026-11-29 02:51:05 | 149 | 0 |
| [02 — Baseline](https://www.kaggle.com/code/ahmadishamul/steel-energy-02-baseline) | 148579078 | v1 | 2026-11-29 02:51:07 | 36 | 0 |
| [03 — Tuned Model](https://www.kaggle.com/code/ahmadishamul/steel-energy-03-tuned-model) | 148579084 | v1 | 2026-11-29 02:51:08 | 57 | 0 |
| [04 — Honest Evaluation](https://www.kaggle.com/code/ahmadishamul/steel-energy-04-honest-evaluation) | 148579094 | v1 | 2026-11-29 02:51:10 | 84 | 0 |

All four kernels have `enable_gpu: false` and `machine_shape: None` (CPU).

## What reproduced exactly

- **Notebook 04 headline:** XGBoost test RMSE **8.52** kWh, MAE 4.25 kWh,
  R² 0.9251, bias +0.12 kWh (n = 5,856) — identical locally and on Kaggle.
- **Notebook 03 tuning:** the full validation table reproduces exactly on
  Kaggle, including the winner XGBoost depth6 lr.05 n500 (val RMSE 10.55,
  R² 0.9002) — see `nb03_tuning_results.csv`.
- **Notebook 04 comparisons:** random-split 9.58, calendar-only 17.89,
  calendar + `Load_Type` 15.53, nowcast R² 0.9982 — identical on Kaggle
  (nowcast RMSE 1.34 vs 1.32 locally; see below).

## What did NOT reproduce exactly (small cross-environment differences)

Notebook 02's HistGB baseline differs slightly between environments:

| Metric | Local | Kaggle CPU |
|---|---|---:|
| HistGB forecast, val RMSE | 10.68 | 10.66 |
| HistGB forecast, test RMSE | **8.36** | **8.43** |
| HistGB forecast, test R² | 0.9278 | 0.9268 |
| HistGB nowcast, test RMSE | 1.35 | 1.39 |

The difference (0.07 kWh on test RMSE) is consistent with library-version
nondeterminism in HistGradientBoosting between the local and Kaggle
environments, not with a code or data difference — the data SHA-256, splits
and feature sets are identical. Both environments are recorded side by side
in `nb02_baseline_results.csv`, `nb03_tuning_results.csv` and
`nb04_honest_evaluation.csv`.

## Consequence for the final model

The tuned XGBoost (test 8.52) does **not** beat the HistGB baseline on the
test set in either environment (local 8.36, Kaggle 8.43). XGBoost was
selected on October validation (10.55 vs HistGB 10.68), but that validation
edge did not carry over to November–December. The README and model card
therefore name **HistGB as the recommended final model** for test
performance, with the XGBoost tuning result retained as the reported
tuned-model outcome. (Caveat: HistGB was trained Jan–Sep only, XGBoost
refit Jan–Oct — the comparison is not on identical training windows, but
HistGB wins despite the shorter window.)
