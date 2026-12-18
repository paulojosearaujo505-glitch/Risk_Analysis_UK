# Volatility, Stock–Bond Correlation, and Tail Risk in UK Markets

**Course:** BECO7010 Financial Econometrics  
**Project:** UK Financial Risk Analysis (2000–2024)

---

## 1. Introduction

This project investigates the dynamic risk characteristics of UK financial markets using daily data from January 2000 to December 2024. Using Financial Econometrics methods, we examine three core dimensions of market risk:
1. Conditional equity volatility using the **RiskMetrics** model (\(\lambda = 0.94\)).
2. Time-varying stock–bond correlation using a **252-day rolling window**.
3. Tail risk via **1-day 99% Historical Simulation Value-at-Risk (VaR)**, **Expected Shortfall (ES)**, and formal backtesting on a 60/40 UK equity–gilt portfolio.

The sample covers major UK stress episodes, including the 2008 Global Financial Crisis (GFC), the 2020 COVID-19 shock, and the September 2022 UK gilt crisis.

---

## 2. Data and Methodology

### 2.1 Data
- **Equity:** FTSE 100 daily close (`^FTSE`), sourced from Yahoo Finance.
- **Bond:** 10-year UK gilt nominal par yield (Bank of England series `IUDMNPY`).
- **Sample:** 6,311 aligned trading days from **6 January 2000 to 30 December 2024** (inner join on common trading dates; 0 missing values).
- **Transformations:**
  - Equity log return: \(r_t = \ln(P_t / P_{t-1})\).
  - Gilt yield change: \(\Delta y_t = y_t - y_{t-1}\) (decimal).
  - Duration-proxy gilt return: \(r_{b,t} = -D \cdot \Delta y_t\), with modified duration proxy \(D = 8.0\).
  - 60/40 portfolio return: \(r_{p,t} = 0.60\,r_t + 0.40\,r_{b,t}\).

### 2.2 Econometric Methods
1. **RiskMetrics Volatility (\(\lambda = 0.94\)):**
   \[
   \sigma_t^2 = \lambda \sigma_{t-1}^2 + (1-\lambda) r_{t-1}^2
   \]
   Annualised by multiplying daily volatility by \(\sqrt{252}\).

2. **252-Day Rolling Correlation:**
   Computes the trailing one-year correlation between FTSE 100 returns and 10-year gilt yield changes.

3. **Historical Simulation VaR and ES:**
   For each day \(t\), using the prior 252 daily portfolio returns:
   \[
   \text{VaR}_{t}^{99\%} = -q_{0.01}(r_{p,t-252:t-1}), \quad
   \text{ES}_{t}^{99\%} = -\mathbb{E}[r_{p,t-252:t-1} \mid r_{p} \le q_{0.01}]
   \]

4. **Backtesting:**
   - **Kupiec POF test** for unconditional coverage (expected exception rate = 1%).
   - **Christoffersen independence test** for clustering of exceptions.

---

## 3. Empirical Results

### Table 1: Descriptive Statistics
| Series | N | Mean | Std Dev | Min | Median | Max | Skewness | Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FTSE 100 Log Return | 6311 | 0.000034 | 0.011455 | -0.115117 | 0.000472 | 0.093842 | -0.343736 | 8.199909 |
| 10y Gilt Yield Change | 6311 | -0.000002 | 0.000513 | -0.004106 | -0.000009 | 0.003429 | -0.139838 | 3.647935 |
| Gilt Return (Duration Proxy) | 6311 | 0.000015 | 0.004104 | -0.027432 | 0.000072 | 0.032848 | 0.139838 | 3.647935 |
| 60/40 Portfolio Return | 6311 | 0.000027 | 0.006648 | -0.068513 | 0.000228 | 0.054366 | -0.372582 | 8.035538 |

Both equity and portfolio returns exhibit pronounced excess kurtosis (> 8), confirming fat tails.

### 3.1 RiskMetrics Conditional Volatility
![RiskMetrics Volatility](../figures/task1_riskmetrics_vol.png)

- **Mean annualised volatility:** 16.00%.
- **Peak annualised volatility:** 72.80% on 21 October 2008 during the GFC.
- Volatility spikes sharply during 2008–09, March 2020 (COVID-19), and late 2022 (gilt market stress).

### 3.2 252-Day Rolling Stock–Bond Correlation
![Rolling Correlation](../figures/task2_rolling_corr.png)

- **Mean rolling correlation:** 0.2369.
- **Maximum:** 0.6519 (16 November 2011), during Eurozone/GFC stress.
- **Minimum:** -0.3822 (21 June 2024).
- Correlation is not stable; it switches sign across regimes and rises strongly during stress episodes, undermining the traditional diversification assumption.

### 3.3 Historical Simulation VaR, ES, and Backtesting
![HS VaR and ES](../figures/task3_var_es.png)

| Backtest Metric | Value |
|---|---:|
| Portfolio | 60% Equity / 40% Gilt (D=8.0) |
| Out-of-sample days (\(N\)) | 6,059 |
| VaR exceptions (\(x\)) | 95 (1.57% vs expected 1.00%) |
| Kupiec POF test | LR = 16.8297, p = 0.0000 |
| Christoffersen independence test | LR = 26.9826, p = 0.0000 |
| Mean 99% ES (daily) | 2.04% |

Historical Simulation fails both unconditional coverage and independence tests at the 1% level, due to excess breaches and clustering during crisis periods.

---

## 4. Discussion and Limitations

1. **Regime shifts:** RiskMetrics responds quickly to volatility shocks, whereas 252-day HS VaR adjusts slowly, causing clustered exceptions in 2008 and 2020.
2. **Stock–bond diversification:** The rolling correlation shows positive stock–bond co-movement during major stress periods, reducing hedge effectiveness.
3. **Limitations:** The gilt leg uses a constant modified duration proxy (\(D=8\)) rather than actual bond total returns; holiday alignment drops unmatched trading days; HS assumes historical windows are representative.

---

## 5. Reproducibility

All raw data, processed data, code, and figures are included in the repository. To reproduce results:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements.lock.txt
python code/run_all.py