import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

def check_dirs():
    for d in (config.DATA_RAW, config.DATA_PROC, config.OUTPUT, config.FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    print("[ok] output directories exist")

def check_inputs():
    missing = [f for f in (config.RAW_EQUITY_FILE, config.RAW_BOND_FILE) if not f.exists()]
    if missing:
        print("ERROR: missing raw input file(s):")
        for f in missing:
            print("  -", f.relative_to(config.ROOT))
        print("Next session: download the raw CSVs into data/raw/.")
        sys.exit(1)
    print("[ok] raw inputs present")

def main():
    print("=== BECO7010 UK Financial Econometrics pipeline ===")
    print("Sample period:", config.START_DATE, "->", config.END_DATE)
    print("EWMA lambda:", config.EWMA_LAMBDA)
    print("VaR window:", config.ROLLING_WINDOW, "days at", config.VAR_LEVEL)
    check_dirs()
    check_inputs()

if __name__ == "__main__":
    main()
