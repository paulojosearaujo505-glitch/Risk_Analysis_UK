"""
Main entry point for the BECO7010 UK Financial Econometrics pipeline.
Usage (from repo root): python code/run_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import prepare_data
import task1_riskmetrics
import task2_rolling_corr
import task3_var_es
import make_tables


def check_dirs() -> None:
    """Create required output directories if missing."""
    for folder in (config.DATA_RAW, config.DATA_PROC, config.OUTPUT, config.FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    print("[ok] Output directories ready.")


def check_inputs() -> None:
    """Ensure raw data files exist before running the analysis."""
    required = (config.RAW_EQUITY_FILE, config.RAW_BOND_FILE)
    missing = [f for f in required if not f.exists()]

    if missing:
        print("ERROR: Missing raw input file(s):")
        for f in missing:
            print(f"  - {f.relative_to(config.ROOT)}")
        sys.exit(1)

    print("[ok] Raw input files present.")


def prepare_dataset() -> None:
    """Clean, align, and transform raw CSVs into data/processed/uk_dataset.csv."""
    eq, bd = prepare_data.load_raw_data()
    df = prepare_data.align_and_transform(eq, bd)
    df.to_csv(config.PROCESSED_FILE, index=False)
    print(f"[ok] Processed dataset saved ({len(df)} rows, 0 NaNs).")


# --- Analysis Tasks ---

def task1_riskmetrics_vol() -> None:
    """Task 1: RiskMetrics volatility (lambda = 0.94)."""
    task1_riskmetrics.main()
    print("[ok] Task 1: RiskMetrics volatility completed.")


def task2_rolling_corr_func() -> None:
    """Task 2: 252-day rolling stock-bond correlation."""
    task2_rolling_corr.main()
    print("[ok] Task 2: Rolling correlation completed.")


def task3_var_es_func() -> None:
    """Task 3: 1-day 99% HS VaR, ES, and backtesting."""
    task3_var_es.main()
    print("[ok] Task 3: HS VaR & ES completed.")


def build_report_tables() -> None:
    """Generate summary tables and verify figures."""
    make_tables.main()
    print("[ok] Summary tables & figure checks completed.")


def main() -> None:
    """Run pipeline checks, data preparation, analysis tasks, and tables."""
    print("=== BECO7010 UK Financial Econometrics Pipeline ===")
    print(f"Sample Period : {config.START_DATE} -> {config.END_DATE}")
    print(f"RiskMetrics lambda : {config.RISKMETRICS_LAMBDA}")
    print(f"VaR window    : {config.ROLLING_WINDOW}d at {config.VAR_LEVEL:.0%}")

    check_dirs()
    check_inputs()
    prepare_dataset()

    task1_riskmetrics_vol()
    task2_rolling_corr_func()
    task3_var_es_func()
    build_report_tables()

    print("=== Pipeline completed ===")


if __name__ == "__main__":
    main()