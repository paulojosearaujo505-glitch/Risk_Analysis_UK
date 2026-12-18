"""
Central configuration for the BECO7010 UK Financial Econometrics project.
All paths and model parameters are defined here.
"""

from pathlib import Path

# Project directories
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
OUTPUT = ROOT / "output"
FIGURES = ROOT / "figures"

# Data files
RAW_EQUITY_FILE = DATA_RAW / "ftse100_raw.csv"
RAW_BOND_FILE = DATA_RAW / "gilt10y_raw.csv"
PROCESSED_FILE = DATA_PROC / "uk_dataset.csv"

# Data identifiers and sample period
EQUITY_TICKER = "^FTSE"  # FTSE 100 daily close (Yahoo Finance)
START_DATE = "2000-01-01"
END_DATE = "2024-12-31"

# Model parameters
RISKMETRICS_LAMBDA = 0.94
ROLLING_WINDOW = 252
VAR_LEVEL = 0.99

# Portfolio parameters (two-asset: FTSE 100 equity + 10y gilt)
EQ_WEIGHT = 0.60          # 60% equity
BOND_WEIGHT = 0.40        # 40% gilt
BOND_MATURITY = 10        # Years to maturity of the benchmark gilt
BOND_COUPON_FREQ = 2      # Gilts pay coupons twice a year
TRADING_DAYS = 252        # Trading days per year (used for daily carry and annualising)

# UK stress episodes shaded on the figures: (start, end, label, colour)
STRESS_EPISODES = [
    ("2008-09-01", "2009-03-31", "GFC", "tab:red"),
    ("2020-02-20", "2020-04-30", "COVID", "tab:orange"),
    ("2022-09-01", "2022-10-31", "Gilt crisis", "tab:purple"),
]

# Figure style
LEGEND_FONTSIZE = 10
