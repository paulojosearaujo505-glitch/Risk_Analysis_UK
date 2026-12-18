"""
Main entry point for the BECO7010 UK Financial Econometrics pipeline.

Runs every step in order, each through its own script's main():
  prepare_data -> check_processed -> Task 1, 1b -> Task 2 -> Task 3, 3b, 3c
  -> make_tables -> build_pdf

Usage (from repo root): python code/run_all.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import prepare_data
import check_processed
import task1_riskmetrics
import task1b_vol_models
import task2_rolling_corr
import task3_var_es
import task3b_model_comparison
import task3c_es_backtest
import make_tables
import build_pdf

STEPS = [
    ("Data preparation", prepare_data.main),
    ("Processed data checks", check_processed.main),
    ("Task 1: RiskMetrics volatility", task1_riskmetrics.main),
    ("Task 1b: Volatility model comparison", task1b_vol_models.main),
    ("Task 2: Rolling stock-bond correlation", task2_rolling_corr.main),
    ("Task 3: HS VaR, ES and backtests", task3_var_es.main),
    ("Task 3b: VaR model comparison", task3b_model_comparison.main),
    ("Task 3c: 97.5% ES backtest", task3c_es_backtest.main),
    ("Summary tables", make_tables.main),
    ("PDF report", build_pdf.main),
]


def check_inputs() -> None:
    """Stop early if a raw data file is missing."""
    missing = [f for f in (config.RAW_EQUITY_FILE, config.RAW_BOND_FILE) if not f.exists()]
    if missing:
        print("ERROR: Missing raw input file(s):")
        for f in missing:
            print(f"  - {f.relative_to(config.ROOT)}")
        sys.exit(1)
    print("[ok] Raw input files present.")


def check_no_missing() -> None:
    """Count missing values in the processed dataset instead of assuming there are none."""
    df = pd.read_csv(config.PROCESSED_FILE)
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        print(f"ERROR: processed dataset has {n_missing} missing values.")
        sys.exit(1)
    print(f"[ok] Processed dataset: {len(df)} rows, {n_missing} missing values.")


def main() -> None:
    print("=== BECO7010 UK Financial Econometrics Pipeline ===")
    print(f"Sample period      : {config.START_DATE} -> {config.END_DATE}")
    print(f"RiskMetrics lambda : {config.RISKMETRICS_LAMBDA}")
    print(f"VaR window / level : {config.ROLLING_WINDOW} days at {config.VAR_LEVEL:.0%}")

    for folder in (config.DATA_RAW, config.DATA_PROC, config.OUTPUT, config.FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    check_inputs()

    for i, (name, step) in enumerate(STEPS, start=1):
        print(f"\n--- [{i}/{len(STEPS)}] {name} ---")
        step()
        if step is prepare_data.main:
            check_no_missing()

    print("\n=== Pipeline completed ===")


if __name__ == "__main__":
    main()
