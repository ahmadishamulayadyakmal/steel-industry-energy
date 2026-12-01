# Data

The notebooks download the data themselves from the UCI Machine Learning
Repository (internet required on first run) and verify its SHA-256. No data
file is committed to this repository.

- **Dataset:** UCI Steel Industry Energy Consumption, dataset 851
- **Download URL:** https://archive.ics.uci.edu/static/public/851/data.csv
- **Size:** 2,731,389 bytes
- **SHA-256:** `9b1cee6f9cb9cd9df2b95814ca90a9a2ff15b7f5f1fba0fae3c643e82072eacc`
- **Rows:** 35,040 (+ header), 11 columns, 15-minute resolution, year 2018
- **Source plant:** DAEWOO Steel Co. Ltd, Gwangyang, South Korea
- **DOI:** 10.24432/C52G8C
- **License:** CC BY 4.0 under the UCI repository-wide policy. Caveat: dataset
  851 itself carries no explicit license field (the UCI API returns
  `license: null`); the repository policy is the basis for the CC BY 4.0
  verdict. Attribute the creators (Sathishkumar V E, Changsun Shin,
  Yongyun Cho) and cite the DOI.

Manual download:

```bash
curl -L -o data/data.csv "https://archive.ics.uci.edu/static/public/851/data.csv"
sha256sum data/data.csv
# expected: 9b1cee6f9cb9cd9df2b95814ca90a9a2ff15b7f5f1fba0fae3c643e82072eacc
```

Notes for anyone re-running the notebooks:

- The CSV starts with a UTF-8 BOM — read with `encoding='utf-8-sig'`.
- The file is not time-sorted (each day's 00:00 row sits at the end of that
  day's block); the notebooks sort by date.
- `Load_Type` is derived from `Usage_kWh` and must never be used as a
  feature when predicting `Usage_kWh`.
