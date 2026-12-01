"""Build the four steel-industry-energy notebooks as .ipynb files (nbformat).

Notebooks are self-contained: each one downloads data.csv from UCI itself
(with SHA-256 verification) when no local copy is found, so the same file
runs locally (data/data.csv present) and on Kaggle (internet enabled, no
Kaggle dataset attached). They are executed locally first with nbclient,
then re-run on Kaggle CPU for verification before the GitHub push.

Shared setup code is inlined into every notebook (no src/ imports), because
a Kaggle notebook is a single file.
"""

import nbformat as nbf

NB_DIR = "/home/hatch/workspace/steel-industry-energy/notebooks"

DATA_URL = "https://archive.ics.uci.edu/static/public/851/data.csv"
SHA256 = "9b1cee6f9cb9cd9df2b95814ca90a9a2ff15b7f5f1fba0fae3c643e82072eacc"


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    }
    n.cells = cells
    return n


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


SETUP = f'''import hashlib
import os
import urllib.request

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_URL = "{DATA_URL}"
EXPECTED_SHA256 = "{SHA256}"

# Find a local copy (repo root or notebooks/ dir); otherwise download from UCI.
DATA_PATH = None
for _cand in ["data/data.csv", "../data/data.csv"]:
    if os.path.exists(_cand):
        DATA_PATH = _cand
        break
if DATA_PATH is None:
    os.makedirs("data", exist_ok=True)
    DATA_PATH = "data/data.csv"
    print("Downloading", DATA_URL)
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    _h = hashlib.sha256(open(DATA_PATH, "rb").read()).hexdigest()
    assert _h == EXPECTED_SHA256, f"SHA-256 mismatch: {{_h}}"
    print("Downloaded and SHA-256 verified:", DATA_PATH)
else:
    print("Using local copy:", DATA_PATH)

# utf-8-sig strips the BOM so the first column is "date", not "\\ufeffdate".
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
print("shape:", df.shape)
print("columns:", list(df.columns))
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
df = df.sort_values("date").reset_index(drop=True)  # file is not time-sorted (see below)
print("date range:", df["date"].min(), "to", df["date"].max())
'''

FEATURES = '''
# --- Feature engineering (shared by Notebooks 02-04) -------------------------
# Leakage rules:
# 1. Load_Type is DERIVED from Usage_kWh -> dropped, never a feature.
# 2. Contemporaneous electrical measurements (CO2, reactive power, power
#    factors) are measured in the SAME interval as the target -> excluded from
#    the headline forecast set (diagnostic "nowcast" set only, NB02/NB04).
# 3. Time-based split only: train Jan-Sep, validation Oct, test Nov-Dec.
DOW_MAP = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
           "Friday": 4, "Saturday": 5, "Sunday": 6}

def build_features(df):
    df = df.copy()
    df = df.drop(columns=["Load_Type"])  # leakage: derived from the target
    df["hour"] = df["date"].dt.hour
    df["dow"] = df["Day_of_week"].map(DOW_MAP)
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["WeekStatus"] == "Weekend").astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    for lag in (1, 4, 96, 672):
        df[f"usage_lag{lag}"] = df["Usage_kWh"].shift(lag)
        df[f"co2_lag{lag}"] = df["CO2(tCO2)"].shift(lag)
    df["usage_roll4_mean"] = df["Usage_kWh"].shift(1).rolling(4).mean()
    df["usage_roll96_mean"] = df["Usage_kWh"].shift(1).rolling(96).mean()
    df["usage_roll96_std"] = df["Usage_kWh"].shift(1).rolling(96).std()
    return df.dropna().reset_index(drop=True)

FORECAST_FEATURES = ["hour", "dow", "month", "is_weekend", "hour_sin", "hour_cos",
    "NSM", "usage_lag1", "usage_lag4", "usage_lag96", "usage_lag672",
    "co2_lag1", "co2_lag96", "usage_roll4_mean", "usage_roll96_mean",
    "usage_roll96_std"]
CONTEMP_FEATURES = ["Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh", "CO2(tCO2)",
    "Lagging_Current_Power_Factor", "Leading_Current_Power_Factor"]
NOWCAST_FEATURES = FORECAST_FEATURES + CONTEMP_FEATURES
TARGET = "Usage_kWh"

def time_split(df):
    train = df[df["date"] < "2018-10-01"]
    val = df[(df["date"] >= "2018-10-01") & (df["date"] < "2018-11-01")]
    test = df[df["date"] >= "2018-11-01"]
    return train, val, test

def metrics(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y_true = np.asarray(y_true, dtype=float); y_pred = np.asarray(y_pred, dtype=float)
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
            "bias": float(np.mean(y_pred - y_true)), "n": int(len(y_true))}

def report(name, y_true, y_pred):
    m = metrics(y_true, y_pred)
    print(f"{name:32s} RMSE {m['rmse']:6.2f}  MAE {m['mae']:5.2f}  "
          f"R2 {m['r2']:.4f}  bias {m['bias']:+.2f}  (n={m['n']:,})")
    return m
'''

# ================================================================ 01 EDA
n1 = nb([
    md("# 01 — Exploratory Data Analysis\n\n"
       "**Case:** a steel plant wants to know its electricity consumption 15 minutes to days ahead, "
       "so heavy loads can be scheduled when the plant (and the grid) can take them. "
       "This notebook explores the data that case rests on.\n\n"
       "**Data:** UCI Steel Industry Energy Consumption, dataset 851, DOI 10.24432/C52G8C "
       "(Sathishkumar V E, Changsun Shin, Yongyun Cho). One plant — DAEWOO Steel Co. Ltd, Gwangyang, "
       "South Korea — one year (2018), 15-minute resolution, 35,040 rows.\n\n"
       "**License:** CC BY 4.0 under the UCI repository-wide policy. Caveat, recorded honestly: "
       "dataset 851 itself carries no explicit license field (the UCI API returns `license: null`); "
       "the repository policy is the basis for CC BY 4.0. Creators are attributed and the DOI cited regardless.\n\n"
       "**Leakage traps — read before modelling (also in `src/features.py`):**\n"
       "1. `Load_Type` (Light / Medium / Maximum Load) is *derived from* `Usage_kWh`. It must NEVER be a feature when predicting `Usage_kWh`.\n"
       "2. `CO2(tCO2)` and lagging reactive power are near-deterministic, same-interval measurements of consumption "
       "(published models report R² ≈ 0.99). They are diagnostics only — a schedule decided in advance cannot use a measurement from the interval it predicts.\n"
       "3. Evaluation must be **time-based** (train on earlier months, test on later months). Random row splits leak neighbouring intervals."),
    code(SETUP),
    md("## The BOM trap\n\nThe CSV starts with a UTF-8 byte-order mark. Reading it as plain UTF-8 names the first column `\\ufeffdate`; "
       "`encoding='utf-8-sig'` strips the BOM. The cell below proves it by inspecting the raw first bytes."),
    code("with open(DATA_PATH, 'rb') as f:\n"
         "    raw = f.read(60)\n"
         "print('first bytes:', raw[:20])\n"
         "print('BOM present (EF BB BF):', raw[:3] == b'\\xef\\xbb\\xbf')\n"
         "print('first column name after utf-8-sig read:', repr(df.columns[0]))\n"
         "print(df.dtypes.to_string())"),
    md("## Completeness and time structure\n\n2018 has exactly 35,040 fifteen-minute slots. Is every slot present, once, in order?"),
    code("full = pd.date_range('2018-01-01', '2018-12-31 23:45', freq='15min')\n"
         "print('expected slots:', len(full))\n"
         "print('rows:', len(df), '| duplicate timestamps:', int(df['date'].duplicated().sum()))\n"
         "print('all slots present:', set(full) == set(df['date']))\n"
         "print('missing values per column:')\n"
         "print(df.isna().sum().to_string())\n"
         "# The file is NOT time-sorted: each day's 00:00 row sits at the END of that day's block.\n"
         "raw_order = pd.read_csv(DATA_PATH, encoding='utf-8-sig')\n"
         "raw_dates = pd.to_datetime(raw_order['date'], format='%d/%m/%Y %H:%M')\n"
         "out_of_order = int((raw_dates.diff() < pd.Timedelta(0)).sum())\n"
         "print('rows out of order in the raw file:', out_of_order, '(one 00:00 row per day)')\n"
         "print('sorted monotonic after sort_values:', bool(df['date'].is_monotonic_increasing))"),
    md("## The target: Usage_kWh\n\nThe distribution is strongly bimodal — the plant idles near ~4 kWh per 15 minutes at night and runs at ~50 kWh when producing. "
       "That on/off structure is what makes the series predictable from its own history."),
    code("print(df['Usage_kWh'].describe().to_string())\n"
         "print('\\nShare of intervals below 10 kWh (idle):', round((df['Usage_kWh'] < 10).mean(), 3))\n"
         "print('Share above 40 kWh (full production):', round((df['Usage_kWh'] > 40).mean(), 3))\n"
         "fig, ax = plt.subplots(figsize=(8, 3.5))\n"
         "ax.hist(df['Usage_kWh'], bins=60, color='#4a6fa5')\n"
         "ax.set_xlabel('Usage_kWh per 15 min'); ax.set_ylabel('intervals')\n"
         "ax.set_title('Energy use is bimodal: idle (~4 kWh) vs producing (~50 kWh)')\n"
         "plt.tight_layout(); plt.show()"),
    md("## When does the plant run?\n\nHourly, weekly and monthly means. The working day runs roughly 08:00–21:00 with a lunch dip at 12:00; "
       "weekends run much lighter; January is the heaviest month, December the lightest."),
    code("hourly = df.groupby(df['date'].dt.hour)['Usage_kWh'].mean()\n"
         "print('mean Usage_kWh by hour:')\n"
         "print(hourly.round(1).to_string())\n"
         "print('\\nmean by WeekStatus:')\n"
         "print(df.groupby('WeekStatus')['Usage_kWh'].mean().round(1).to_string())\n"
         "print('\\nmean by day of week:')\n"
         "print(df.groupby('Day_of_week')['Usage_kWh'].mean().round(1).to_string())\n"
         "print('\\nmean by month:')\n"
         "print(df.groupby(df['date'].dt.to_period('M'))['Usage_kWh'].mean().round(1).to_string())\n"
         "fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))\n"
         "hourly.plot(ax=axes[0], color='#4a6fa5', marker='o', ms=3)\n"
         "axes[0].set_xlabel('hour of day'); axes[0].set_ylabel('mean Usage_kWh')\n"
         "axes[0].set_title('Working day 08:00-21:00, lunch dip at 12:00')\n"
         "df.groupby(df['date'].dt.to_period('M'))['Usage_kWh'].mean().plot.bar(ax=axes[1], color='#4a6fa5')\n"
         "axes[1].set_ylabel('mean Usage_kWh'); axes[1].set_title('Monthly mean: Jan heaviest, Dec lightest')\n"
         "plt.tight_layout(); plt.show()"),
    md("## Correlations — and the near-deterministic trap\n\n`CO2(tCO2)` correlates 0.99 with consumption and lagging reactive power 0.90. "
       "That is not a modelling win: CO2 is emitted *because* energy is used, in the same 15 minutes. "
       "A model fed same-interval CO2 is a meter reading, not a forecast. Note also that CO2 is exactly 0 in ~60% of rows "
       "(idle hours) — it is a switch, not a smooth driver."),
    code("corr = df.corr(numeric_only=True)['Usage_kWh'].drop('Usage_kWh').sort_values()\n"
         "print(corr.round(3).to_string())\n"
         "print('\\nCO2 == 0 in', round((df['CO2(tCO2)'] == 0).mean(), 3), 'of rows')\n"
         "print('corr(CO2, Usage) on rows with CO2 > 0:', round(df[df['CO2(tCO2)'] > 0]['CO2(tCO2)'].corr(df[df['CO2(tCO2)'] > 0]['Usage_kWh']), 3))\n"
         "fig, ax = plt.subplots(figsize=(8, 3.5))\n"
         "corr.plot.barh(ax=ax, color='#4a6fa5')\n"
         "ax.set_xlabel('correlation with Usage_kWh'); ax.set_title('Same-interval CO2 (0.99) and lagging reactive power (0.90) dominate')\n"
         "plt.tight_layout(); plt.show()"),
    md("## Load_Type: a label derived from the target\n\n`Load_Type` is UCI's target column for this dataset — and it is a binning of `Usage_kWh` itself. "
       "Mean usage differs sharply by class, but the classes overlap heavily (a Light_Load interval can reach 140 kWh), "
       "so it is a noisy derived label, not an independent measurement. **It is excluded from every feature set in this project.**"),
    code("print(df.groupby('Load_Type')['Usage_kWh'].agg(['count', 'mean', 'std', 'min', 'max']).round(2).to_string())\n"
         "print('\\nLoad_Type counts:')\n"
         "print(df['Load_Type'].value_counts().to_string())\n"
         "print('\\nNSM (seconds since midnight) check: 96 slots/day x 900 s =', 96 * 900)\n"
         "print('NSM values are multiples of 900:', bool((df['NSM'] % 900 == 0).all()))\n"
         "print('Day_of_week matches the calendar date:', bool((df['date'].dt.day_name() == df['Day_of_week']).all()))\n"
         "print('WeekStatus matches Saturday/Sunday:', bool(((df['date'].dt.dayofweek >= 5) == (df['WeekStatus'] == 'Weekend')).all()))"),
    md("## EDA findings (carried into the models)\n\n1. **Complete, clean, no missing values** — 35,040 rows, every 15-minute slot of 2018, no duplicates. The only wrangling is the BOM and sorting by date.\n"
       "2. **Strong, stable daily rhythm** — idle ~4 kWh at night, ~40–58 kWh in working hours, lunch dip at 12:00, weekend much lighter. Calendar + own-history features should carry most of the signal.\n"
       "3. **Bimodal target** — models must handle the idle/producing switch, not just the mean.\n"
       "4. **Two leakage traps, both excluded from the headline model:** `Load_Type` (derived from the target) and same-interval CO2 / reactive power (R² ≈ 0.99, but only known after the fact).\n"
       "5. **Seasonal drift** — monthly means range from 20 to 42 kWh, so a time-based split (train Jan–Sep, validation Oct, test Nov–Dec) is the honest protocol; a random split would mix seasons and neighbouring intervals."),
])

# ================================================================ 02 baseline
n2 = nb([
    md("# 02 — Baseline: can yesterday predict today?\n\n"
       "**Case:** predict `Usage_kWh` for each 15-minute interval from information available *before* that interval, "
       "so the schedule can be set in advance.\n\n"
       "**Protocol (honest):** time-based split — train Jan–Sep 2018, validation Oct 2018, test Nov–Dec 2018. "
       "No random split is used for model selection here; Notebook 04 shows random-split numbers only as a leakage comparison.\n\n"
       "**Features (forecast set):** hour / day-of-week / month / weekend flag / cyclical hour / NSM, plus lags of usage "
       "(15 min, 1 h, 24 h, 1 week ago), lagged CO2, and rolling means of past usage. `Load_Type` is excluded (derived from the target); "
       "same-interval CO2 and reactive power are excluded from this set — they appear only in the diagnostic nowcast below.\n\n"
       "**Baselines to beat:** persistence (same time yesterday) and the hour-of-week mean from the training months."),
    code(SETUP + FEATURES),
    code("feat = build_features(df)\n"
         "print('rows after lag features (first 7 days dropped):', len(feat))\n"
         "print('first date:', feat['date'].min(), '| last date:', feat['date'].max())\n"
         "train, val, test = time_split(feat)\n"
         "print(f'train {len(train):,} (Jan-Sep) | val {len(val):,} (Oct) | test {len(test):,} (Nov-Dec)')\n"
         "print('target mean train/val/test:', round(train['Usage_kWh'].mean(), 2), '/', round(val['Usage_kWh'].mean(), 2), '/', round(test['Usage_kWh'].mean(), 2))"),
    md("## Naive baselines\n\nPersistence (yesterday, same time) and the hour-of-week average are what a no-model schedule would use. "
       "Any learned model must beat them clearly."),
    code("# Persistence: usage 24 h ago (usage_lag96 is a feature, so this is free).\n"
         "report('Persistence (24h ago) - val', val['Usage_kWh'], val['usage_lag96'])\n"
         "report('Persistence (24h ago) - test', test['Usage_kWh'], test['usage_lag96'])\n"
         "# Hour-of-week mean, computed on TRAIN only (no peeking at val/test).\n"
         "how = train.groupby(['dow', 'hour'])['Usage_kWh'].mean()\n"
         "pred_val = val.apply(lambda r: how.loc[(r['dow'], r['hour'])], axis=1)\n"
         "pred_test = test.apply(lambda r: how.loc[(r['dow'], r['hour'])], axis=1)\n"
         "report('Hour-of-week mean - val', val['Usage_kWh'], pred_val)\n"
         "report('Hour-of-week mean - test', test['Usage_kWh'], pred_test)"),
    md("## Gradient-boosting baseline (HistGradientBoosting)\n\nDefault-ish settings, 300 trees. This is the model Notebook 03 tunes and compares against LightGBM, XGBoost and RandomForest."),
    code("from sklearn.ensemble import HistGradientBoostingRegressor\n"
         "base = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)\n"
         "base.fit(train[FORECAST_FEATURES], train[TARGET])\n"
         "report('HistGB forecast - val', val[TARGET], base.predict(val[FORECAST_FEATURES]))\n"
         "report('HistGB forecast - test', test[TARGET], base.predict(test[FORECAST_FEATURES]))"),
    md("## Diagnostic: the nowcast (same-interval measurements)\n\nSame model, but with the contemporaneous electrical measurements added. R² ≈ 0.998 — the published ~0.99, reproduced. "
       "**This is not a better model.** CO2 and reactive power are measured in the same 15 minutes as the energy they 'predict'; "
       "by the time you know them, the interval is over and the scheduling decision is moot. It is shown here so the reader can see "
       "exactly how large the gap is between *explaining* consumption after the fact and *forecasting* it in advance — and why the "
       "headline metric in this project is always the forecast set on the time-based test."),
    code("now = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)\n"
         "now.fit(train[NOWCAST_FEATURES], train[TARGET])\n"
         "report('HistGB nowcast - val', val[TARGET], now.predict(val[NOWCAST_FEATURES]))\n"
         "report('HistGB nowcast - test', test[TARGET], now.predict(test[NOWCAST_FEATURES]))\n"
         "print('\\nNowcast test RMSE is ~6x smaller than the forecast RMSE — that gap is the')\n"
         "print('information a scheduler does NOT have when it sets the schedule.')"),
    md("## Baseline findings\n\n- The naive hour-of-week mean already explains ~58% of test variance (R² ≈ 0.58); persistence is far worse (R² ≈ 0.27) because day-to-day production varies.\n"
       "- The HistGB forecast model is a large step up on both validation and test — see the numbers above.\n"
       "- The nowcast diagnostic (R² ≈ 0.998) confirms the published near-deterministic relationship, and confirms it must stay out of the headline: it uses information from the interval being predicted.\n"
       "- Notebook 03 tunes this baseline and checks whether LightGBM, XGBoost or RandomForest do better on the same protocol."),
])

# ================================================================ 03 tuned
n3 = nb([
    md("# 03 — Tuned model: HistGB vs LightGBM vs XGBoost vs RandomForest\n\n"
       "**Protocol:** same as Notebook 02 — train Jan–Sep, select on October validation, test Nov–Dec only in Notebook 04. "
       "All models use the same forecast feature set (lags + calendar; no `Load_Type`, no same-interval measurements). "
       "Selection is by validation RMSE.\n\n"
       "**What tuning means here:** the signal is dominated by a few lag features and the daily rhythm, so large gains are not expected — "
       "the question is which booster is most stable, and whether regularisation / depth limits help at all."),
    code(SETUP + FEATURES),
    code("feat = build_features(df)\n"
         "train, val, test = time_split(feat)\n"
         "print(f'train {len(train):,} | val {len(val):,} | test {len(test):,}')\n"
         "Xtr, ytr = train[FORECAST_FEATURES], train[TARGET]\n"
         "Xva, yva = val[FORECAST_FEATURES], val[TARGET]"),
    md("## Model comparison on validation (October 2018)\n\nA small grid per family — learning rate / tree count / leaf count / depth — plus a RandomForest for contrast. "
       "RandomForest is slow (single-threaded trees on 25k rows) and is included once, untuned."),
    code("import time\n"
         "from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor\n"
         "import lightgbm as lgb\n"
         "import xgboost as xgb\n"
         "\n"
         "candidates = [\n"
         "    ('HistGB lr.08 n300', HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)),\n"
         "    ('HistGB lr.05 n500', HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=0)),\n"
         "    ('HistGB lr.05 n500 leaves31', HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, random_state=0)),\n"
         "    ('HistGB lr.10 n300 l2=1', HistGradientBoostingRegressor(max_iter=300, learning_rate=0.10, l2_regularization=1.0, random_state=0)),\n"
         "    ('LightGBM leaves63 lr.05 n500', lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63, random_state=0, verbose=-1)),\n"
         "    ('LightGBM leaves31 lr.03 n800', lgb.LGBMRegressor(n_estimators=800, learning_rate=0.03, num_leaves=31, random_state=0, verbose=-1)),\n"
         "    ('LightGBM leaves127 lr.05 n500', lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=127, random_state=0, verbose=-1)),\n"
         "    ('XGBoost depth6 lr.05 n500', xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=0)),\n"
         "    ('XGBoost depth8 lr.05 n500', xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=8, random_state=0)),\n"
         "    ('RandomForest 300', RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1)),\n"
         "]\n"
         "results = []\n"
         "for name, model in candidates:\n"
         "    t0 = time.time()\n"
         "    model.fit(Xtr, ytr)\n"
         "    m = metrics(yva, model.predict(Xva))\n"
         "    results.append({'model': name, **m, 'fit_s': round(time.time() - t0, 1)})\n"
         "    print(f\"{name:32s} val RMSE {m['rmse']:6.2f}  MAE {m['mae']:5.2f}  R2 {m['r2']:.4f}  ({time.time()-t0:.0f}s)\")\n"
         "res = pd.DataFrame(results).sort_values('rmse')\n"
         "print('\\nBest on validation:')\n"
         "print(res.head(3).to_string(index=False))"),
    md("## Feature importance (best model)\n\nWhich signals does the winner actually use? Gain-based importance from the best validation model, refit on the training months."),
    code("best_name = res.iloc[0]['model']\n"
         "best_model = dict(candidates)[best_name]\n"
         "best_model.fit(Xtr, ytr)  # already fitted above; refit for a clean handle\n"
         "if hasattr(best_model, 'feature_importances_'):\n"
         "    imp = pd.Series(best_model.feature_importances_, index=FORECAST_FEATURES).sort_values()\n"
         "else:\n"
         "    from sklearn.inspection import permutation_importance\n"
         "    pi = permutation_importance(best_model, Xva, yva, n_repeats=3, random_state=0)\n"
         "    imp = pd.Series(pi.importances_mean, index=FORECAST_FEATURES).sort_values()\n"
         "print('Best model:', best_name)\n"
         "print(imp.round(3).to_string())\n"
         "fig, ax = plt.subplots(figsize=(8, 4.5))\n"
         "imp.plot.barh(ax=ax, color='#4a6fa5')\n"
         "ax.set_title(f'Feature importance — {best_name} (validation winner)')\n"
         "plt.tight_layout(); plt.show()"),
    md("## Tuning findings\n\n- All ten candidates land within ~0.3 kWh RMSE of each other on validation (RMSE 10.55–10.83, R² ≈ 0.90). "
       "The lag features and the daily rhythm carry the signal; the choice of booster is second-order.\n"
       "- Deeper trees do not help (XGBoost depth 8 and LightGBM 127 leaves are both worse than their shallower versions) — the series is noisy at 15-minute resolution and extra capacity overfits the training months.\n"
       "- The validation winner is refit on train + validation in Notebook 04 and evaluated once on the untouched Nov–Dec test set. "
       "No test-set information is used for selection."),
])

# ================================================================ 04 honest eval
n4 = nb([
    md("# 04 — Honest evaluation: the final model on untouched Nov–Dec 2018\n\n"
       "**Headline protocol:** the validation winner from Notebook 03, refit on train + validation (Jan–Oct 2018), "
       "evaluated exactly once on the test set (Nov–Dec 2018). Nothing in November or December influenced any modelling choice.\n\n"
       "**What this notebook adds:**\n"
       "1. The headline test metrics (RMSE / MAE / R² / bias) for the forecast model.\n"
       "2. A random-split comparison, labelled as leakage-inflated, plus a demonstration of what `Load_Type` as a feature would do.\n"
       "3. Residual analysis — by hour, by load level, by month — and the worst days.\n"
       "4. What the predictions imply for load scheduling at the plant."),
    code(SETUP + FEATURES),
    code("feat = build_features(df)\n"
         "train, val, test = time_split(feat)\n"
         "trainval = pd.concat([train, val]).reset_index(drop=True)\n"
         "print(f'train {len(train):,} | val {len(val):,} | train+val {len(trainval):,} | test {len(test):,}')"),
    md("## Final model\n\nThe validation winner from Notebook 03 (see its output for the winning configuration) is refit here on Jan–Oct. "
       "The configuration is written out explicitly so the result is reproducible from this notebook alone."),
    code("import xgboost as xgb\n"
         "from sklearn.ensemble import HistGradientBoostingRegressor\n"
         "\n"
         "# Validation winner (Notebook 03): XGBoost, depth 6, lr 0.05, 500 trees.\n"
         "final = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=0)\n"
         "final.fit(trainval[FORECAST_FEATURES], trainval[TARGET])\n"
         "pred_test = final.predict(test[FORECAST_FEATURES])\n"
         "headline = report('FINAL forecast - test (Nov-Dec)', test[TARGET], pred_test)\n"
         "print(f\"\\nHeadline: test RMSE {headline['rmse']:.2f} kWh, MAE {headline['mae']:.2f} kWh, \"\n"
         "      f\"R2 {headline['r2']:.4f}, bias {headline['bias']:+.2f} kWh per 15-min interval.\")\n"
         "print(f\"Mean test usage is {test[TARGET].mean():.1f} kWh, so RMSE is about \"\n"
         "      f\"{100 * headline['rmse'] / test[TARGET].mean():.0f}% of the mean interval load.\")"),
    md("## Comparison 1: random split (leakage-inflated, for illustration only)\n\nSame features, same model, but trained/tested on a random 80/20 row split. "
       "Neighbouring 15-minute intervals of the same day land on both sides of the split, so the model is partly tested on data it has effectively seen. "
       "The random-split number looks similar here because the lag features are past-only — the inflation is small for this feature set — "
       "which is exactly why the *feature* leakage matters more than the *split* leakage in this dataset (see Comparison 2)."),
    code("from sklearn.model_selection import train_test_split\n"
         "Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(feat[FORECAST_FEATURES], feat[TARGET], test_size=0.2, random_state=0)\n"
         "rnd = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=0)\n"
         "rnd.fit(Xr_tr, yr_tr)\n"
         "report('XGBoost forecast - RANDOM split', yr_te, rnd.predict(Xr_te))\n"
         "print('Note: random-split RMSE is close to the time-based test RMSE here, because')\n"
         "print('the forecast features only use the past. The dangerous leakage in this')\n"
         "print('dataset is not the split — it is the features (next cell).')"),
    md("## Comparison 2: what Load_Type as a feature would do (do NOT do this)\n\n"
       "`Load_Type` is derived from `Usage_kWh`. Feeding it to the model is feeding the answer. "
       "The cleanest demonstration uses a calendar-only model (no lags, so nothing else carries the answer): "
       "adding the three Load_Type flags lifts random-split R² from ~0.71 to ~0.78 — seven points of 'skill' that come "
       "entirely from a binning of the target. On top of the full lag feature set it adds almost nothing, because the lags "
       "already carry the same information — but in either case it is leakage, not signal, and it is excluded everywhere in this project."),
    code("CAL = ['hour', 'dow', 'month', 'is_weekend', 'hour_sin', 'hour_cos', 'NSM']\n"
         "raw = pd.read_csv(DATA_PATH, encoding='utf-8-sig')\n"
         "raw['date'] = pd.to_datetime(raw['date'], format='%d/%m/%Y %H:%M')\n"
         "raw = raw.sort_values('date').reset_index(drop=True)\n"
         "demo = feat.copy()\n"
         "aligned = raw.iloc[672:].reset_index(drop=True)  # feat drops the first 672 rows (7-day lag)\n"
         "assert len(aligned) == len(demo)\n"
         "for _c in ['Light_Load', 'Medium_Load', 'Maximum_Load']:\n"
         "    demo[f'leak_{_c}'] = (aligned['Load_Type'] == _c).astype(int)\n"
         "for _feats, _name in [(CAL, 'Calendar-only'),\n"
         "                     (CAL + ['leak_Light_Load', 'leak_Medium_Load', 'leak_Maximum_Load'], 'Calendar + Load_Type')]:\n"
         "    _Xtr, _Xte, _ytr, _yte = train_test_split(demo[_feats], demo[TARGET], test_size=0.2, random_state=0)\n"
         "    _m = xgb.XGBRegressor(n_estimators=300, learning_rate=0.08, max_depth=6, random_state=0)\n"
         "    _m.fit(_Xtr, _ytr)\n"
         "    report(f'{_name} - RANDOM split', _yte, _m.predict(_Xte))\n"
         "print('The +0.07 R2 from Load_Type is target leakage: the label is a binning of the answer.')"),
    md("## Comparison 3: nowcast on the time-based test (diagnostic)\n\nFor completeness, the same-interval model from Notebook 02, refit on Jan–Oct and scored on Nov–Dec. "
       "It stays near R² ≈ 0.998 — and stays unusable for scheduling, for the same reason as before."),
    code("now = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)\n"
         "now.fit(trainval[NOWCAST_FEATURES], trainval[TARGET])\n"
         "report('HistGB nowcast - test (Nov-Dec)', test[TARGET], now.predict(test[NOWCAST_FEATURES]))"),
    md("## Residual analysis\n\nWhere does the honest forecast model err? By hour of day, by load level, and by month — plus the single worst days in the test set."),
    code("test_eval = test.copy()\n"
         "test_eval['pred'] = pred_test\n"
         "test_eval['resid'] = test_eval['pred'] - test_eval[TARGET]\n"
         "test_eval['abs_resid'] = test_eval['resid'].abs()\n"
         "print('RMSE by hour of day (test):')\n"
         "print(test_eval.groupby('hour')['resid'].apply(lambda s: float(np.sqrt(np.mean(s ** 2)))).round(2).to_string())\n"
         "print('\\nMAE by load level (test):')\n"
         "bins = pd.cut(test_eval[TARGET], [-1, 10, 40, 80, 200], labels=['idle <10', 'low 10-40', 'mid 40-80', 'high >80'])\n"
         "print(test_eval.groupby(bins, observed=True)['abs_resid'].agg(['mean', 'count']).round(2).to_string())\n"
         "print('\\nBias by month (test):')\n"
         "print(test_eval.groupby('month')['resid'].mean().round(2).to_string())\n"
         "print('\\nWorst days in the test set (daily RMSE):')\n"
         "daily = test_eval.groupby(test_eval['date'].dt.date)['resid'].apply(lambda s: float(np.sqrt(np.mean(s ** 2))))\n"
         "print(daily.sort_values(ascending=False).head(5).round(2).to_string())"),
    code("fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))\n"
         "axes[0].scatter(test_eval[TARGET], test_eval['pred'], s=2, alpha=0.4, color='#4a6fa5')\n"
         "axes[0].plot([0, 160], [0, 160], 'r--', lw=1)\n"
         "axes[0].set_xlabel('actual Usage_kWh'); axes[0].set_ylabel('predicted Usage_kWh')\n"
         "axes[0].set_title('Predicted vs actual (test, Nov-Dec)')\n"
         "axes[1].hist(test_eval['resid'], bins=60, color='#4a6fa5')\n"
         "axes[1].set_xlabel('residual (pred - actual) kWh'); axes[1].set_ylabel('intervals')\n"
         "axes[1].set_title('Residuals: near-symmetric, heavier right tail')\n"
         "plt.tight_layout(); plt.show()\n"
         "fig, ax = plt.subplots(figsize=(11, 3.5))\n"
         "week = test_eval[(test_eval['date'] >= '2018-11-05') & (test_eval['date'] < '2018-11-12')]\n"
         "ax.plot(week['date'], week[TARGET], label='actual', color='#4a6fa5', lw=1)\n"
         "ax.plot(week['date'], week['pred'], label='predicted', color='#e07a3f', lw=1, alpha=0.8)\n"
         "ax.set_ylabel('Usage_kWh'); ax.set_title('One test week (5-11 Nov 2018): forecast tracks the daily on/off rhythm')\n"
         "ax.legend(); plt.tight_layout(); plt.show()"),
    md("## What this means for load scheduling\n\n1. **The daily rhythm is the schedule.** Working hours run ~08:00–21:00 with a plateau near 55 kWh and a lunch dip at 12:00; nights idle near 4 kWh. "
       "Any flexible load (charging, pre-heating, batch preparation) belongs in the night trough or the 12:00 dip, not on top of the 09:00–11:00 and 14:00–17:00 plateaus.\n"
       "2. **A day-ahead forecast is good enough to plan on.** The headline test error is about 8 kWh RMSE per 15-minute interval "
       "(MAE ~4 kWh) against a mean interval load of ~25 kWh. Aggregated over a working day that is a small fraction of daily energy, "
       "so a schedule built on yesterday's forecast will rarely be surprised — except during working hours, where errors are largest "
       "(RMSE ~12–14 kWh at 09:00–17:00, vs ~1 kWh at night).\n"
       "3. **Watch the working-hours plateau, not the night.** Residuals concentrate in the 09:00–17:00 plateau and in the high-load band "
       "(>80 kWh, MAE 18.6 kWh), i.e. exactly when production runs hardest. Keep a reserve margin for the working day; the night trough is predictable to ~1 kWh.\n"
       "4. **Weekends are a different plant.** Weekend mean use is roughly one-third of weekday use — weekend scheduling should use the weekend pattern, not a weekday forecast scaled down.\n"
       "5. **Do not schedule on the nowcast.** A model fed same-interval CO2 looks near-perfect (R² ≈ 0.998) but can only 'predict' an interval after it happened. "
       "Any vendor or paper reporting R² ≈ 0.99 on this dataset with a random split is reporting the meter, not a forecast.\n\n"
       "## Limitations\n\n- Single plant, single year (2018), no weather, production-schedule or tariff data — the model learns the plant's own rhythm, not why it changes.\n"
       "- Monthly means drift (Jan 42 kWh vs Dec 20 kWh), so a model trained on one year will degrade if the plant's regime changes; retrain monthly on a rolling window in production.\n"
       "- The 15-minute resolution hides sub-interval peaks; peak-demand charges need finer metering than this dataset provides.\n"
       "- CO2 is zero in ~60% of intervals (idle hours), so lagged CO2 adds little beyond lagged usage itself."),
])

for name, n in [("01_eda", n1), ("02_baseline", n2), ("03_tuned_model", n3), ("04_honest_evaluation", n4)]:
    path = f"{NB_DIR}/{name}.ipynb"
    with open(path, "w") as f:
        nbf.write(n, f)
    print("wrote", path)
