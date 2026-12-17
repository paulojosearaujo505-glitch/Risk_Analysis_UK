# Data Provenance (BECO7010 UK Project)

## 1. Equity Leg
- **Series:** FTSE 100 Index, daily close
- **Ticker:** `^FTSE`
- **Source:** Yahoo Finance (`yfinance`)
- **Downloaded:** 2026-12-17 (via `code/download_equity.py`)
- **Raw file:** `data/raw/ftse100_raw.csv`
- **Rows / Range:** 6,313 rows | 2000-01-04 to 2024-12-30
- **Missing values:** 0

## 2. Bond Leg
- **Series:** Yield from British Government Securities, 10 Year Nominal Par Yield
- **BoE Series ID:** `IUDMNPY`
- **Source:** Bank of England Interactive Statistical Database (via `code/download_bond.py`)
- **Downloaded:** 2026-12-17
- **Raw file:** `data/raw/gilt10y_raw.csv`
- **Rows / Range:** 6,315 rows | 2000-01-05 to 2024-12-31
- **Units:** Percent per annum
- **Missing values:** 0

## 3. Processed Dataset (Session 3)
- **File:** `data/processed/uk_dataset.csv`
- **Alignment:** Inner join on common trading dates (drops ~2 mismatched holiday dates)
- **Transformations:**
  - Equity: daily log returns (`ln(P_t / P_{t-1})`)
  - Bond: daily yield changes (`y_t - y_{t-1}`, in decimal or percentage points)