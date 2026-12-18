# UK Financial Risk Analysis, 2000–2024

**BECO7010 Financial Econometrics — course project**  
Paulo Jose Araujo, University of Macau

Volatility, stock–bond correlation and tail risk in UK markets, using daily FTSE 100 and 10-year gilt data. The full write-up is in [`draft/report.pdf`](draft/report.pdf).

## Main findings

- **Volatility:** RiskMetrics (λ = 0.94) FTSE 100 volatility peaks at 72.8% in October 2008. The 2022 gilt crisis shows up in gilt-yield volatility (277 bp, a sample record), not in equities. GJR-GARCH with Student-t errors fits best; the estimated λ is 0.932.
- **Stock–bond correlation:** gilts hedged equities from 2001 to 2016 (correlation down to −0.66), the hedge faded after 2017, and the correlation turned positive in 2024.
- **Tail risk (60/40 portfolio):** 252-day Historical Simulation VaR fails the Kupiec, Christoffersen and conditional coverage tests and reaches the Basel red zone. Filtered Historical Simulation with a 1,000-day window passes all three, and its 97.5% Expected Shortfall passes the McNeil–Frey test.

## How to run

Requires Python 3.13 or later (tested on 3.14.2; exact package versions are in `requirements.lock.txt`). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python code/run_all.py
```

`run_all.py` runs the whole pipeline in under a minute: data preparation and checks, Tasks 1–3 with their extensions, summary tables, and the PDF report. Run `source .venv/bin/activate` again in every new terminal.

The raw data are already in `data/raw/`. To download them again (optional; see `data/README.md`):

```bash
python code/download_equity.py
python code/download_bond.py
python code/inspect_raw.py
```

## Repository structure

```text
code/
  config.py                   Paths, model parameters, crisis dates, figure style
  download_equity.py          Downloads FTSE 100 prices (Yahoo Finance)
  download_bond.py            Downloads the 10y gilt par yield (Bank of England, IUDMNPY)
  inspect_raw.py              Checks the raw files (rows, dates, missing values)
  prepare_data.py             Aligns dates; builds equity, gilt and portfolio returns
  check_processed.py          Sanity checks and extreme days in the processed data
  task1_riskmetrics.py        Task 1: RiskMetrics volatility (FTSE and gilt yields)
  task1b_vol_models.py        Task 1b: QML lambda, GARCH(1,1), GJR-GARCH comparison
  task2_rolling_corr.py       Task 2: 252-day stock-bond correlation with 95% band
  task3_var_es.py             Task 3: HS VaR and ES; Kupiec, Christoffersen, CC, Basel
  task3b_model_comparison.py  Task 3b: HS vs EWMA-normal vs Filtered HS backtests
  task3c_es_backtest.py       Task 3c: 97.5% ES and McNeil-Frey backtest
  make_tables.py              Summary and key-results tables; checks the figures
  build_pdf.py                Builds draft/report.pdf from draft/report.md
  run_all.py                  Runs every step above in order
data/raw/        Raw downloads, unmodified (see data/README.md)
data/processed/  uk_dataset.csv: aligned dataset with all return series
output/          Result tables (CSV)
figures/         Report figures (PNG)
draft/           report.md and report.pdf
```

## Methods in brief

- **Gilt returns** are built from the par yield: carry minus duration times the yield change plus a convexity term, with duration and convexity of a 10-year par gilt at the previous day's yield.
- **Portfolio:** 60% FTSE 100, 40% gilt, built from simple returns.
- **Volatility:** RiskMetrics (exponentially weighted) variance with a one-year burn-in, so every estimate uses past data only.
- **Correlation:** equity returns against gilt **returns**, so a negative value means gilts hedge equities.

See Section 3 of the report for full details and references.
