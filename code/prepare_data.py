"""
Clean, align, and transform raw UK equity and gilt data.
Outputs data/processed/uk_dataset.csv with daily returns and yield changes.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and clean raw FTSE 100 and 10-year gilt yield CSVs."""
    # Load equity data
    eq = pd.read_csv(config.RAW_EQUITY_FILE)
    eq["Date"] = pd.to_datetime(eq["Date"])
    eq = eq[["Date", "Close"]].rename(columns={"Close": "ftse_close"})
    eq["ftse_close"] = pd.to_numeric(eq["ftse_close"], errors="coerce")

    # Load bond data (skip BoE metadata row)
    bd = pd.read_csv(config.RAW_BOND_FILE, skiprows=1)
    bd.columns = ["Date", "Yield"]
    bd["Date"] = pd.to_datetime(bd["Date"], format="%d %b %Y")
    bd["Yield"] = pd.to_numeric(bd["Yield"], errors="coerce")
    # Convert percent per annum to decimal (e.g., 4.60% -> 0.0460)
    bd["gilt_yield"] = bd["Yield"] / 100.0
    bd = bd[["Date", "gilt_yield"]]

    # Drop duplicates and missing values before merging
    eq = eq.dropna().drop_duplicates(subset=["Date"]).sort_values("Date")
    bd = bd.dropna().drop_duplicates(subset=["Date"]).sort_values("Date")

    return eq, bd


def align_and_transform(eq: pd.DataFrame, bd: pd.DataFrame) -> pd.DataFrame:
    """Inner-join on trading dates and compute log returns and yield changes."""
    # Keep only dates present in both datasets
    df = pd.merge(eq, bd, on="Date", how="inner").sort_values("Date").reset_index(drop=True)

    # Daily log return for FTSE 100
    df["ftse_ret"] = np.log(df["ftse_close"] / df["ftse_close"].shift(1))

    # Daily change in 10-year gilt yield (in decimal)
    df["gilt_dy"] = df["gilt_yield"].diff()

    # Drop first observation where returns/differences are NaN
    df = df.dropna(subset=["ftse_ret", "gilt_dy"]).reset_index(drop=True)

    return df


def main() -> None:
    eq, bd = load_raw_data()
    df = align_and_transform(eq, bd)

    # Save processed dataset
    config.DATA_PROC.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.PROCESSED_FILE, index=False)

    print("=== Data Preparation Summary ===")
    print(f"Equity raw rows     : {len(eq)}")
    print(f"Bond raw rows       : {len(bd)}")
    print(f"Aligned final rows  : {len(df)}")
    print(f"Final date range    : {df['Date'].min().date()} -> {df['Date'].max().date()}")
    print(f"Missing values      : {int(df.isna().sum().sum())}")
    print(f"Saved to            : {config.PROCESSED_FILE.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()