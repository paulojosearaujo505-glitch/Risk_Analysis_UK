"""
Sanity checks and summary statistics for data/processed/uk_dataset.csv.
"""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def main() -> None:
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["Date"])

    print("=== Processed Dataset Summary ===")
    print(f"Rows: {len(df)} | Columns: {list(df.columns)}")
    print(f"Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")
    print(f"Total NaNs: {int(df.isna().sum().sum())}\n")

    # Summary statistics for returns and yield changes
    stats = df[["ftse_ret", "gilt_dy"]].describe().T
    stats["skew"] = df[["ftse_ret", "gilt_dy"]].skew()
    stats["excess kurtosis"] = df[["ftse_ret", "gilt_dy"]].kurtosis()
    print("--- Summary Statistics ---")
    print(stats[["mean", "std", "min", "50%", "max", "skew", "excess kurtosis"]].to_string())

    # Extreme dates for FTSE returns and gilt yield changes
    print("\n--- 5 Largest FTSE 100 Daily Losses ---")
    cols = ["Date", "ftse_close", "ftse_ret"]
    print(df.nsmallest(5, "ftse_ret")[cols].to_string(index=False))

    print("\n--- 5 Largest FTSE 100 Daily Gains ---")
    print(df.nlargest(5, "ftse_ret")[cols].to_string(index=False))

    print("\n--- 5 Largest Gilt Yield Jumps (Up) ---")
    bcols = ["Date", "gilt_yield", "gilt_dy"]
    print(df.nlargest(5, "gilt_dy")[bcols].to_string(index=False))

    print("\n--- 5 Largest Gilt Yield Drops (Down) ---")
    print(df.nsmallest(5, "gilt_dy")[bcols].to_string(index=False))


if __name__ == "__main__":
    main()