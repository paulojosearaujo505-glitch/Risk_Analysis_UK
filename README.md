# BECO7010 — Financial Econometrics Course Project

## UK Financial Risk Analysis

Replication of a financial risk management and econometrics analysis using UK market data.

### Data Sources
- **Equity:** FTSE 100 daily close (`^FTSE`) — Yahoo Finance
- **Bond:** 10-year UK gilt nominal par yield (`IUDMNPY`) — Bank of England

### Project Tasks
1. **EWMA Volatility:** Estimate daily conditional volatility with \(\lambda = 0.94\).
2. **Rolling Correlation:** Compute 252-day rolling stock-bond correlation.
3. **Tail Risk (VaR & ES):** 1-day 99% Historical Simulation VaR, Expected Shortfall, and backtesting.

### Repository Structure
```text
code/            Python scripts (run_all.py is the entry point)
data/raw/        Unmodified raw CSV downloads
data/processed/  Cleaned, date-aligned dataset
output/          Numerical results (CSV tables)
figures/         Generated plots for the report
draft/           Report draft