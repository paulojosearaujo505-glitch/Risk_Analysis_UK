"""
Download FTSE 100 daily close prices from Yahoo Finance.
Saves the raw data to data/raw/ftse100_raw.csv.
"""

import sys
from pathlib import Path
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def main() -> None:
    print(f"Downloading {config.EQUITY_TICKER} ({config.START_DATE} to {config.END_DATE})...")

    # Download daily prices from Yahoo Finance
    df = yf.download(
        config.EQUITY_TICKER,
        start=config.START_DATE,
        end=config.END_DATE,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if df.empty:
        print("ERROR: No data returned from Yahoo Finance.")
        sys.exit(1)

    # Flatten multi-level columns if returned by yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Keep Date and price/volume columns
    df = df.reset_index()
    keep_cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    df = df[[c for c in keep_cols if c in df.columns]]

    # Save raw CSV
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RAW_EQUITY_FILE, index=False)

    print(f"[ok] Saved {len(df)} rows to {config.RAW_EQUITY_FILE.relative_to(config.ROOT)}")
    print(f"Date range in file: {df['Date'].min()} -> {df['Date'].max()}")
    print(df.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()