"""
Download 10-year UK gilt nominal par yield (BoE series IUDMNPY).
Saves the raw CSV to data/raw/gilt10y_raw.csv.
"""

import sys
from datetime import datetime
from pathlib import Path
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def main() -> None:
    # BoE series IUDMNPY: 10-year nominal par yield
    series_id = "IUDMNPY"
    date_from = datetime.strptime(config.START_DATE, "%Y-%m-%d").strftime("%d/%b/%Y")
    date_to = datetime.strptime(config.END_DATE, "%Y-%m-%d").strftime("%d/%b/%Y")

    url = "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"
    params = {
        "csv.x": "yes",
        "Datefrom": date_from,
        "Dateto": date_to,
        "SeriesCodes": series_id,
        "CSVF": "TN",
        "UsingCodes": "Y",
        "VPD": "Y",
        "VFD": "N",
    }
    headers = {"User-Agent": "Mozilla/5.0"}

    print(f"Downloading BoE series {series_id} ({date_from} to {date_to})...")
    response = requests.get(url, params=params, headers=headers, timeout=30)

    if response.status_code != 200 or "<html" in response.text.lower():
        print("ERROR: BoE download failed or returned HTML.")
        print("Status code:", response.status_code)
        sys.exit(1)

    # Save raw download unmodified
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    config.RAW_BOND_FILE.write_text(response.text, encoding="utf-8")

    lines = response.text.strip().splitlines()
    print(f"[ok] Saved {len(lines)} lines to {config.RAW_BOND_FILE.relative_to(config.ROOT)}")
    print("First 5 lines:")
    for line in lines[:5]:
        print(" ", line)
    print("Last 3 lines:")
    for line in lines[-3:]:
        print(" ", line)


if __name__ == "__main__":
    main()