"""
Clean, align and transform the raw UK equity and gilt data.

Output: data/processed/uk_dataset.csv with, for each trading day:
  ftse_ret         FTSE 100 log return (used for volatility and correlation)
  ftse_simple_ret  FTSE 100 simple return (used to build the portfolio)
  gilt_dy          change in the 10-year gilt yield (decimal)
  gilt_dur         modified duration of a 10y par gilt at the previous day's yield
  gilt_conv        convexity of a 10y par gilt at the previous day's yield
  gilt_ret         gilt return = carry - duration * dy + 0.5 * convexity * dy^2 (simple return)
  port_ret         60/40 portfolio simple return

All return series are built here once, so every task uses the same definitions.

Usage: python code/prepare_data.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and clean the raw FTSE 100 and 10-year gilt yield CSVs."""
    # Equity: Yahoo Finance FTSE 100 daily close
    eq = pd.read_csv(config.RAW_EQUITY_FILE)
    eq["Date"] = pd.to_datetime(eq["Date"])
    eq = eq[["Date", "Close"]].rename(columns={"Close": "ftse_close"})
    eq["ftse_close"] = pd.to_numeric(eq["ftse_close"], errors="coerce")

    # Bond: the first line of the BoE file is the header (DATE,IUDMNPY), so no rows are skipped
    bd = pd.read_csv(config.RAW_BOND_FILE)
    bd = bd.rename(columns={"DATE": "Date", "IUDMNPY": "Yield"})
    bd["Date"] = pd.to_datetime(bd["Date"], format="%d %b %Y")
    bd["Yield"] = pd.to_numeric(bd["Yield"], errors="coerce")

    # Guard against the header being misread and the first observation being lost
    assert bd["Date"].iloc[0] == pd.Timestamp("2000-01-04"), (
        "First gilt observation missing: check how the BoE file is parsed"
    )

    # Convert percent per annum to decimal (e.g. 4.60% -> 0.0460)
    bd["gilt_yield"] = bd["Yield"] / 100.0
    bd = bd[["Date", "gilt_yield"]]

    # Drop duplicates and missing values before merging
    eq = eq.dropna().drop_duplicates(subset=["Date"]).sort_values("Date")
    bd = bd.dropna().drop_duplicates(subset=["Date"]).sort_values("Date")

    return eq, bd


def par_bond_price(y: np.ndarray, coupon: np.ndarray) -> np.ndarray:
    """Price (per 100 face value) of a bond with the given annual coupon rate and yield."""
    f = config.BOND_COUPON_FREQ
    n = config.BOND_MATURITY * f          # number of coupon payments
    j = y / f                             # yield per coupon period
    annuity = (1.0 - (1.0 + j) ** (-n)) / j
    return 100.0 * (coupon / f) * annuity + 100.0 * (1.0 + j) ** (-n)


def par_bond_duration_convexity(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Modified duration and convexity of a par bond (coupon = yield), in years.

    Both are measured by nudging the yield up and down by h and seeing how the price
    moves, holding the coupon fixed:
      duration  = -(P_up - P_down) / (2 * h * P)
      convexity =  (P_up + P_down - 2 * P) / (h^2 * P)
    """
    h = 1e-4                              # 1 basis point
    p0 = par_bond_price(y, y)             # = 100 for a par bond
    p_up = par_bond_price(y + h, y)
    p_down = par_bond_price(y - h, y)
    duration = -(p_up - p_down) / (2.0 * h * p0)
    convexity = (p_up + p_down - 2.0 * p0) / (h ** 2 * p0)
    return duration, convexity


def align_and_transform(eq: pd.DataFrame, bd: pd.DataFrame) -> pd.DataFrame:
    """Inner-join on trading dates and build all return series."""
    # Keep only dates present in both datasets
    df = pd.merge(eq, bd, on="Date", how="inner").sort_values("Date").reset_index(drop=True)

    # FTSE 100 log return, and the matching simple return: exp(log return) - 1
    df["ftse_ret"] = np.log(df["ftse_close"] / df["ftse_close"].shift(1))
    df["ftse_simple_ret"] = np.exp(df["ftse_ret"]) - 1.0

    # Daily change in the 10-year gilt yield (decimal)
    df["gilt_dy"] = df["gilt_yield"].diff()

    # Duration and convexity of a 10y par gilt, measured at the previous day's yield
    y_prev = df["gilt_yield"].shift(1)
    dur, conv = par_bond_duration_convexity(y_prev.to_numpy())
    df["gilt_dur"] = dur
    df["gilt_conv"] = conv

    # Gilt return = carry (one day of yield) - duration * dy + 0.5 * convexity * dy^2
    carry = y_prev / config.TRADING_DAYS
    df["gilt_ret"] = carry - df["gilt_dur"] * df["gilt_dy"] + 0.5 * df["gilt_conv"] * df["gilt_dy"] ** 2

    # Portfolio return: weights only add up correctly across assets with simple returns
    df["port_ret"] = config.EQ_WEIGHT * df["ftse_simple_ret"] + config.BOND_WEIGHT * df["gilt_ret"]

    # Drop the first row, where the returns and the yield change are NaN
    df = df.dropna(subset=["ftse_ret", "gilt_dy"]).reset_index(drop=True)

    return df


def main() -> None:
    eq, bd = load_raw_data()
    df = align_and_transform(eq, bd)

    # Save the processed dataset
    config.DATA_PROC.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.PROCESSED_FILE, index=False)

    print("=== Data Preparation Summary ===")
    print(f"Equity raw rows     : {len(eq)}")
    print(f"Bond raw rows       : {len(bd)}")
    print(f"Aligned final rows  : {len(df)}")
    print(f"Final date range    : {df['Date'].min().date()} -> {df['Date'].max().date()}")
    print(f"Missing values      : {int(df.isna().sum().sum())}")
    print(f"Gilt duration range : {df['gilt_dur'].min():.2f} -> {df['gilt_dur'].max():.2f} years")
    print(f"Gilt mean return    : {df['gilt_ret'].mean() * config.TRADING_DAYS:.2%} a year")
    print(f"Saved to            : {config.PROCESSED_FILE.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()