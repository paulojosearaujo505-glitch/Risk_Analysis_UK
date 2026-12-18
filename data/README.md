# BECO7010 — Financial Econometrics Course Project

## UK Financial Risk Analysis

Replication of a financial risk management and econometrics analysis using UK market data.

### Data Sources
- **Equity:** FTSE 100 daily close (`^FTSE`) — Yahoo Finance
- **Bond:** 10-year UK gilt nominal par yield (`IUDMNPY`) — Bank of England

### Project Tasks
1. **RiskMetrics Volatility:** Estimate daily conditional volatility with \(\lambda = 0.94\).
2. **Rolling Correlation:** Compute 252-day rolling stock-bond correlation.
3. **Tail Risk (VaR & ES):** 1-day 99% Historical Simulation VaR, Expected Shortfall, and backtesting on a 60/40 equity-gilt portfolio.

### Repository Structure
```text
code/            Python scripts (run_all.py is the entry point)
  config.py                 Project paths and parameters
  download_equity.py        Downloads FTSE 100 raw data
  download_bond.py          Downloads BoE 10y gilt yield raw data
  inspect_raw.py            Checks raw data integrity
  prepare_data.py           Cleans, aligns, and transforms dataset
  check_processed.py        Summary stats and sanity checks
  task1_riskmetrics.py      Task 1: RiskMetrics volatility (lambda=0.94)
  task2_rolling_corr.py     Task 2: 252-day rolling correlation
  task3_var_es.py           Task 3: HS VaR, ES, and Kupiec/Christoffersen backtests
  make_tables.py            Generates report summary tables & verifies figures
data/raw/        Unmodified raw CSV downloads
data/processed/  Cleaned, date-aligned dataset
output/          Numerical results (CSV tables)
figures/         Generated plots for the report
draft/           Report draft