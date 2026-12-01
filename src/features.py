"""Feature engineering and evaluation protocol for steel-plant energy use.

Target: Usage_kWh (energy consumed in each 15-minute interval).

LEAKAGE RULES (enforced here, and documented in every notebook):
1. Load_Type is DERIVED from Usage_kWh (UCI lists it as the target column).
   It must NEVER be a feature when predicting Usage_kWh. It is dropped in
   build_features() and never appears in any FEATURES list.
2. The contemporaneous electrical measurements (CO2(tCO2), lagging/leading
   reactive power, power factors) are measured in the SAME 15-minute interval
   as the target. They predict Usage_kWh almost deterministically
   (R² ≈ 0.99) but are only known after the interval ends, so they cannot
   drive a schedule decided in advance. The headline "forecast" feature set
   therefore uses only information available BEFORE the interval: lags and
   rolling statistics of past usage, lagged CO2, and calendar features.
   The "nowcast" feature set (forecast + contemporaneous measurements) is
   kept only as a diagnostic in Notebooks 02 and 04, clearly labelled as
   not usable for scheduling.
3. Evaluation is TIME-BASED: train on earlier months, validate/test on later
   months. A random row split leaks neighbouring intervals of the same day
   and flatters the error; random-split numbers are comparison-only.
"""

import numpy as np
import pandas as pd

from load_data import DOW_MAP

# --- feature sets -----------------------------------------------------------
# Forecast set: only past information + calendar. This is the headline model.
FORECAST_FEATURES = [
    "hour",
    "dow",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "NSM",
    "usage_lag1",      # 15 min ago
    "usage_lag4",      # 1 hour ago
    "usage_lag96",     # 24 hours ago
    "usage_lag672",    # 1 week ago
    "co2_lag1",
    "co2_lag96",
    "usage_roll4_mean",
    "usage_roll96_mean",
    "usage_roll96_std",
]

# Contemporaneous measurements, same interval as the target. Diagnostic only.
CONTEMP_FEATURES = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
]

NOWCAST_FEATURES = FORECAST_FEATURES + CONTEMP_FEATURES

TARGET = "Usage_kWh"

# Time-based protocol (all of 2018 is available; the first week is lost to lags).
TRAIN_END = "2018-10-01"   # train: 2018-01-01 .. 2018-09-30
VAL_END = "2018-11-01"     # validation: October 2018
TEST_START = "2018-11-01"  # test: November-December 2018


def build_features(df):
    """Add calendar, lag and rolling features. Drops Load_Type (leakage).

    Rows with incomplete lag history (the first 7 days) are dropped.
    Returns a frame sorted by date with 34,368 rows.
    """
    df = df.copy()
    if "Load_Type" in df.columns:
        df = df.drop(columns=["Load_Type"])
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
    df = df.dropna().reset_index(drop=True)
    return df


def time_split(df):
    """Split into train (Jan-Sep), validation (Oct), test (Nov-Dec)."""
    train = df[df["date"] < TRAIN_END]
    val = df[(df["date"] >= TRAIN_END) & (df["date"] < VAL_END)]
    test = df[df["date"] >= TEST_START]
    return train, val, test


def metrics(y_true, y_pred):
    """RMSE, MAE, R² and mean bias (pred - true) as a dict."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true)),
        "n": int(len(y_true)),
    }


def report(name, y_true, y_pred):
    """One-line human-readable metric summary; returns the metrics dict."""
    m = metrics(y_true, y_pred)
    print(
        f"{name:32s} RMSE {m['rmse']:6.2f}  MAE {m['mae']:5.2f}  "
        f"R² {m['r2']:.4f}  bias {m['bias']:+.2f}  (n={m['n']:,})"
    )
    return m
