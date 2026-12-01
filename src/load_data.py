"""Download and load the UCI Steel Industry Energy Consumption dataset.

Source: UCI Machine Learning Repository, dataset 851
(https://archive.ics.uci.edu/dataset/851/steel+industry+energy+con),
DOI 10.24432/C52G8C. Data from DAEWOO Steel Co. Ltd, Gwangyang, South Korea,
2018, 15-minute resolution.

License: CC BY 4.0 under the UCI repository-wide policy. Caveat: dataset 851
itself carries no explicit license field (the UCI API returns license: null);
attribute the creators (Sathishkumar V E, Changsun Shin, Yongyun Cho) and cite
the DOI regardless.

Notes for the loader:
- The CSV starts with a UTF-8 BOM: read with encoding="utf-8-sig", otherwise
  the first column is named "\\ufeffdate".
- The file is NOT sorted by time: each day's 00:00 row sits at the end of
  that day's block (365 rows). Sorting by date fixes this.
- The file is complete: all 35,040 15-minute slots of 2018, no gaps, no
  duplicate timestamps.
"""

import hashlib
import os
import urllib.request

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/851/data.csv"
EXPECTED_SHA256 = "9b1cee6f9cb9cd9df2b95814ca90a9a2ff15b7f5f1fba0fae3c643e82072eacc"
EXPECTED_ROWS = 35040

DOW_MAP = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(path="data/data.csv", url=DATA_URL):
    """Download data.csv from UCI and verify its SHA-256. Returns the path."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if os.path.exists(path) and _sha256(path) == EXPECTED_SHA256:
        print(f"Using cached {path} (SHA-256 verified)")
        return path
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, path)
    digest = _sha256(path)
    assert digest == EXPECTED_SHA256, (
        f"SHA-256 mismatch: got {digest}, expected {EXPECTED_SHA256}"
    )
    print(f"Downloaded {path} ({os.path.getsize(path):,} bytes, SHA-256 verified)")
    return path


def load(path="data/data.csv", download_if_missing=True):
    """Load the dataset, sorted by time, with a parsed datetime index.

    If the file is missing and download_if_missing is True, it is downloaded
    from UCI first. The returned frame has 35,040 rows and 11 columns.
    """
    if not os.path.exists(path):
        if download_if_missing:
            download(path)
        else:
            raise FileNotFoundError(path)
    # utf-8-sig strips the BOM so the first column is "date", not "\ufeffdate".
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
    df = df.sort_values("date").reset_index(drop=True)
    assert len(df) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows, got {len(df)}"
    return df
