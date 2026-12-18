"""
Inspect the raw UK equity and gilt CSVs: shape, date range and missing values.

Usage: python code/inspect_raw.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def inspect_equity() -> None:
    """Summarise the raw FTSE 100 file (Yahoo Finance)."""
    df = pd.read_csv(config.RAW_EQUITY_FILE)
    df["Date"] = pd.to_datetime(df["Date"])

    print("--- EQUITY (FTSE 100) ---")
    print(f"Rows: {len(df)} | Columns: {list(df.columns)}")
    print(f"Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")
    print(f"Missing values:\n{df.isna().sum().to_string()}\n")


def inspect_bond() -> None:
    """Summarise the raw 10-year gilt par yield file (Bank of England, IUDMNPY)."""
    # The first line of the BoE file is the header (DATE,IUDMNPY), so no rows are skipped
    df = pd.read_csv(config.RAW_BOND_FILE)
    df = df.rename(columns={"DATE": "Date", "IUDMNPY": "Yield"})

    # BoE dates use the format DD Mon YYYY (e.g. 04 Jan 2000)
    df["Date"] = pd.to_datetime(df["Date"], format="%d %b %Y")
    df["Yield"] = pd.to_numeric(df["Yield"], errors="coerce")

    print("--- BOND (10Y GILT PAR YIELD) ---")
    print(f"Rows: {len(df)} | Columns: {list(df.columns)}")
    print(f"Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")
    print(f"Missing values:\n{df.isna().sum().to_string()}\n")


if __name__ == "__main__":
    inspect_equity()
    inspect_bond()