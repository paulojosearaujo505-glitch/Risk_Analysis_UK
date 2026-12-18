# Data note

## Raw files (`data/raw/`)

| File | Series | Source | Coverage | Rows |
|---|---|---|---|---|
| `ftse100_raw.csv` | FTSE 100 index, daily open/high/low/close and volume (`^FTSE`) | Yahoo Finance, via `code/download_equity.py` (yfinance) | 4 Jan 2000 – 30 Dec 2024 | 6,313 |
| `gilt10y_raw.csv` | 10-year UK gilt nominal par yield, % a year (`IUDMNPY`) | Bank of England Statistical Interactive Database, via `code/download_bond.py` | 4 Jan 2000 – 31 Dec 2024 | 6,316 |

- **Download date:** not recorded when the files were downloaded. Both files were committed to this repository on **17 December 2026**, so they reflect the data as published on or shortly before that date.
- **Unmodified:** the raw files are saved exactly as downloaded. All cleaning happens in `code/prepare_data.py`.
- **Price index:** `^FTSE` is the price index, so returns exclude dividends (roughly 3–4% a year). The `Close` column is used; `Adj Close` is identical for an index.
- **BoE file format:** the first line is the header `DATE,IUDMNPY`. Dates are written as `04 Jan 2000`, and yields in percent.

## Checksums (SHA-256)

Use these to confirm that a fresh download matches the data used in the report:

```text
d9d676e10a3d8fa68ece2246c234df0727932fe9512ef57f764a8465105484a8  data/raw/ftse100_raw.csv
b1efc03639048b1aff3907e02b69704c553aaf99f875ef6a01562915b0a25276  data/raw/gilt10y_raw.csv
```

Check with `sha256sum data/raw/*.csv`. A new download can differ if the provider revises past data; in that case results may change slightly.

## Processed file (`data/processed/uk_dataset.csv`)

Built by `code/prepare_data.py`: dates present in both raw files, 6,312 daily returns from 5 Jan 2000 to 30 Dec 2024, no missing values.

| Column | Meaning |
|---|---|
| `ftse_close` | FTSE 100 close |
| `gilt_yield` | 10y par yield, decimal (0.046 = 4.6%) |
| `ftse_ret` | FTSE log return |
| `ftse_simple_ret` | FTSE simple return |
| `gilt_dy` | Daily change in the gilt yield (decimal) |
| `gilt_dur`, `gilt_conv` | Duration and convexity of a 10y par gilt at the previous day's yield |
| `gilt_ret` | Gilt return: carry − duration × dy + ½ × convexity × dy² |
| `port_ret` | 60/40 portfolio simple return |

## Terms of use

- **Bank of England:** data from the Statistical Interactive Database are used with attribution to the Bank of England. Check the Bank's current terms before reusing them elsewhere.
- **Yahoo Finance:** Yahoo's terms generally restrict redistributing its data. `ftse100_raw.csv` is included here only so the course project can be reproduced exactly. It should not be reused or redistributed; to obtain the data yourself, run `code/download_equity.py`.
