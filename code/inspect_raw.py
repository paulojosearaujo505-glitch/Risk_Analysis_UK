"""
Inspect raw UK equity and bond CSVs (shape, dates, missing values).
Usage: python code/inspect_raw.py
"""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def inspect_equity() -> None:
    """Check FTSE 100 raw file."""
    df = pd.read_csv(config.RAW_EQUITY_FILE)

    # Convert Date column to datetime
    df["Date"] = pd.to_datetime(df["Date"])

    print("--- EQUITY (FTSE 100) ---")
    print(f"Rows: {len(df)} | Columns: {list(df.columns)}")
    print(f"Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")
    print(f"Missing values:\n{df.isna().sum().to_string()}\n")


def inspect_bond() -> None:
    """Check 10-year gilt par yield raw file."""
    # Skip BoE metadata row and rename columns
    df = pd.read_csv(config.RAW_BOND_FILE, skiprows=1)
    df.columns = ["Date", "Yield"]

    # Parse BoE date format (DD Mon YYYY) and yield values
    df["Date"] = pd.to_datetime(df["Date"], format="%d %b %Y")
    df["Yield"] = pd.to_numeric(df["Yield"], errors="coerce")

    print("--- BOND (10Y GILT PAR YIELD) ---")
    print(f"Rows: {len(df)} | Columns: {list(df.columns)}")
    print(f"Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")
    print(f"Missing values:\n{df.isna().sum().to_string()}\n")


if __name__ == "__main__":
    inspect_equity()
    inspect_bond()