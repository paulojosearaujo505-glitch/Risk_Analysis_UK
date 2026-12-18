# Volatility, Stock–Bond Correlation and Tail Risk in UK Markets, 2000–2024

**Author:** Paulo Jose Araujo  
**Course:** BECO7010 Financial Econometrics  
**Date:** December 2026

---

## Abstract

This project studies three dimensions of UK market risk with daily data from January 2000 to December 2024: FTSE 100 volatility, the correlation between UK equities and 10-year gilts, and the tail risk of a 60/40 equity–gilt portfolio. RiskMetrics volatility peaks at 72.8% in October 2008, while the 2022 gilt crisis appears as a record spike in gilt-yield volatility (277 bp) rather than in equities. Gilts were a strong hedge for equities from 2001 to 2016, with a rolling stock–bond return correlation as low as −0.66 in 2011, but the hedge faded after 2017 and the correlation turned significantly positive in 2024. A 252-day Historical Simulation VaR fails the Kupiec, Christoffersen and joint conditional coverage tests and reaches the Basel red zone. Filtered Historical Simulation with a 1,000-day window, which rescales history by current RiskMetrics volatility, passes all three VaR tests and a 97.5% Expected Shortfall backtest. GJR-GARCH with Student-t errors fits volatility best, and λ = 0.94 is close to its estimated value of 0.932.

---

## 1. Introduction

The project examines three core questions using UK market data:

1. How does FTSE 100 volatility evolve over time? Volatility is estimated with the **RiskMetrics** model \(\lambda = 0.94\) and checked against estimated GARCH-family models.
2. Do gilts diversify equity risk, and is that stable? The **252-day rolling correlation** between equity and gilt returns answers this.
3. How well do standard tail-risk models work for a **60/40 UK equity–gilt portfolio**? We compute 1-day 99% Historical Simulation (HS) **Value-at-Risk (VaR)** and **Expected Shortfall (ES)**, backtest them, and compare HS with two volatility-aware alternatives.

The sample covers three UK stress episodes: the 2008 Global Financial Crisis (GFC), the 2020 COVID-19 shock, and the September–October 2022 gilt crisis that followed the "mini-budget".

---

## 2. Data

- **Equity:** FTSE 100 daily close (`^FTSE`, Yahoo Finance). This is a **price index**, so returns exclude dividends of roughly 3–4% a year.
- **Bond:** 10-year UK gilt nominal par yield (Bank of England series `IUDMNPY`).
- **Sample:** 6,312 daily returns from **5 January 2000 to 30 December 2024**, on dates where both series trade (no missing values).

**Transformations.** For each day \(t\):

- FTSE 100 log return \(r_t = \ln(P_t / P_{t-1})\), used for volatility and correlation, and simple return \(R_t = e^{r_t} - 1\), used for the portfolio.
- Gilt yield change \(\Delta y_t = y_t - y_{t-1}\), in decimals.
- Gilt return: one day of yield (carry), minus duration times the yield change, plus a convexity correction. The duration \(D\) and convexity \(C\) are those of a 10-year par gilt with semi-annual coupons, measured at the previous day's yield. Duration ranges from 7.5 years (yield 5.8%, in 2000) to 9.9 years (yield near zero, in 2020).

\[
r_{b,t} = \frac{y_{t-1}}{252} - D_{t-1}\,\Delta y_t + \frac{1}{2}\,C_{t-1}\,(\Delta y_t)^2
\]

- 60/40 portfolio return, built from simple returns so the weights add up correctly: \(r_{p,t} = 0.60\,R_t + 0.40\,r_{b,t}\).

**Table 1. Descriptive statistics of daily returns (6,312 days)**

| Series | Mean | Std Dev | Min | Max | Skewness | Excess kurtosis |
|---|---:|---:|---:|---:|---:|---:|
| FTSE 100 log price return | 0.000031 | 0.011457 | −0.1151 | 0.0938 | −0.34 | 8.19 |
| 10y gilt yield change | −0.000002 | 0.000513 | −0.0041 | 0.0034 | −0.14 | 3.64 |
| Gilt return | 0.000145 | 0.004381 | −0.0279 | 0.0336 | 0.17 | 3.49 |
| 60/40 portfolio return | 0.000116 | 0.006641 | −0.0646 | 0.0571 | −0.20 | 7.74 |

Annualised, the FTSE price return averages 0.8% with 18.2% volatility, gilts 3.6% with 7.0%, and the portfolio 2.9% with 10.5%. All series have fat tails (excess kurtosis well above 0), which matters for any model that assumes normality.

---

## 3. Methodology

### 3.1 Volatility

RiskMetrics updates today's variance from yesterday's variance and yesterday's squared return:

\[
\sigma_t^2 = \lambda\,\sigma_{t-1}^2 + (1-\lambda)\,r_{t-1}^2, \qquad \lambda = 0.94
\]

The first 252 days are used only to set the starting variance (their average squared return) and are excluded from all results, so every estimate uses past data only. Volatility is annualised by multiplying by \(\sqrt{252}\). The same recursion is applied to gilt yield changes.

To test the choice of λ, we also estimate λ by quasi-maximum likelihood (QML) and fit GARCH(1,1) (Bollerslev, 1986) and GJR-GARCH(1,1) (Glosten, Jagannathan and Runkle, 1993), both with Student-t errors:

\[
\sigma_t^2 = \omega + \alpha\,r_{t-1}^2 + \gamma\,r_{t-1}^2\,\mathbf{1}[r_{t-1}<0] + \beta\,\sigma_{t-1}^2
\]

RiskMetrics is the special case \(\omega = 0\), \(\gamma = 0\), \(\alpha = 1-\lambda\), \(\beta = \lambda\), and GARCH(1,1) sets \(\gamma = 0\). The models are compared on the QLIKE loss (Patton, 2011), the MSE against squared returns, and a Ljung–Box test (Ljung and Box, 1978; lag 10) on squared standardised returns.

### 3.2 Rolling correlation

The 252-day rolling correlation is computed between FTSE returns and **gilt returns** (not yield changes), so the sign reads directly: **below 0 means gilts rise when equities fall** (a hedge), and above 0 means both fall together. A 95% confidence band uses the Fisher (1921) z-transform: \(z = \mathrm{atanh}(\rho)\) has standard error \(1/\sqrt{n-3} = 0.063\) for \(n = 252\), and the band is \(\tanh(z \pm 1.96 \times 0.063)\).

### 3.3 VaR and Expected Shortfall

**Historical Simulation (HS).** For each day, VaR is the 1% worst portfolio return over the previous 252 days, and ES is the average of the returns at or below that level. Both are reported as positive losses.

**EWMA-normal.** VaR is \(2.326\,\sigma_t\), with \(\sigma_t\) the RiskMetrics volatility of the portfolio.

**Filtered HS** (Barone-Adesi, Giannopoulos and Vosper, 1999; Hull and White, 1998). Each past return is divided by its own RiskMetrics volatility, the 1% quantile of these standardised returns is taken, and the result is scaled by today's volatility. History supplies the shape of the tail, and current volatility its size. Windows of 252 and 1,000 days are used.

### 3.4 Backtests

An **exception** is a day when the realised loss exceeds the VaR forecast.

- **Kupiec (1995)** tests whether the exception rate equals 1%, giving \(LR_{uc}\) (χ², 1 df).
- **Christoffersen (1998)** tests whether exceptions cluster, giving \(LR_{ind}\) (χ², 1 df).
- **Conditional coverage** combines the two, \(LR_{cc} = LR_{uc} + LR_{ind}\) (χ², 2 df).
- **Basel traffic light** (Basel Committee, 1996): the number of exceptions in each rolling 250-day window: 0–4 green, 5–9 yellow, 10 or more red.

ES is evaluated at **97.5%**, the Basel FRTB level (Basel Committee, 2019), where a 252-day window has about 6 tail points instead of 2–3 at 99%. The **McNeil and Frey (2000)** test takes the days when the loss exceeds the 97.5% VaR and checks whether (loss − ES) / σ averages zero. A positive average means ES is too low. The p-value comes from a one-sided bootstrap with 10,000 draws.

---

## 4. Results

### 4.1 Volatility

![RiskMetrics conditional volatility (λ = 0.94). Top: FTSE 100 returns, annualised %. Bottom: 10-year gilt yield changes, annualised basis points.](../figures/task1_riskmetrics_vol.png)

FTSE 100 volatility averages 15.9% a year and peaks at **72.8% on 21 October 2008**, with a second spike to 63.8% on 30 March 2020. The 2022 gilt crisis barely registers in equities: FTSE volatility peaked at only 17.6% in September–October 2022, close to its long-run average. It was a **bond-market** event. Gilt-yield volatility reached **277 bp on 29 September 2022**, the highest in the sample, above the GFC peak of 215 bp in March 2009.

**Table 2. Volatility model comparison (FTSE 100, 6,060 days, in-sample)**

| Model | QLIKE | MSE (×10⁸) | Ljung–Box p | Excess kurtosis of z |
|---|---:|---:|---:|---:|
| RiskMetrics, λ = 0.94 | −8.3363 | 15.14 | 1.0×10⁻⁸ | 1.83 |
| RiskMetrics, λ = 0.932 (QML) | −8.3369 | 15.06 | 1.2×10⁻⁴ | 1.85 |
| GARCH(1,1), t | −8.3659 | 14.74 | 0.46 | 1.41 |
| GJR-GARCH(1,1), t | **−8.4033** | **14.12** | **0.56** | **1.28** |

The estimated λ of 0.932 is close to 0.94, so the RiskMetrics choice is reasonable. However, RiskMetrics leaves volatility clustering in the standardised returns (Ljung–Box p < 0.001), because with \(\omega = 0\) volatility has no long-run level to return to. GARCH removes the clustering. GJR-GARCH fits best on both loss functions, with \(\gamma = 0.18\) and \(\alpha \approx 0\): FTSE volatility rises after falls but hardly after rises (the leverage effect). Standardised returns keep excess kurtosis of 1.3–1.8, so tails stay fatter than normal even after volatility is accounted for.

### 4.2 Stock–bond correlation

![252-day rolling correlation between FTSE 100 and 10-year gilt returns, with a 95% Fisher-z confidence band. Below 0, gilts hedge equities.](../figures/task2_rolling_corr.png)

**Table 3. Rolling stock–bond correlation at selected dates**

| Date | Correlation | 95% band | Reading |
|---|---:|---:|---|
| 31 Dec 2008 | −0.44 | −0.54 to −0.34 | Gilts hedged equities in the GFC |
| 16 Nov 2011 | **−0.66** | −0.72 to −0.58 | Strongest hedge (euro crisis, flight to quality) |
| 30 Apr 2020 | −0.13 | −0.25 to −0.004 | Weak hedge during COVID |
| 31 Oct 2022 | −0.09 | −0.21 to 0.03 | No significant hedge in the gilt crisis |
| 21 Jun 2024 | **+0.38** | 0.27 to 0.48 | Stocks and gilts move together |

The correlation averages −0.24 over the sample, but it is far from stable. From 2001 to 2016 it was negative 99% of the time (average −0.32), so gilts rallied when equities fell, which is the classic flight-to-quality pattern. After 2017 the hedge faded (average −0.06), and in 2023–24 the correlation turned positive, significantly so for most of 2024. The gilt crisis shows the risk this creates: on 23 September 2022 the FTSE fell 2.0% while the 10-year yield rose 34 bp, so gilts lost 2.8% and the 60/40 portfolio lost 2.3% on the same day. This shift matches the view that the stock–bond correlation depends on the inflation regime (Campbell, Pflueger and Viceira, 2020): when inflation is the main risk, rising rates hurt both assets at once.

### 4.3 Historical Simulation VaR and ES

![1-day 99% Historical Simulation VaR and ES for the 60/40 portfolio. Black dots mark the 96 exceptions.](../figures/task3_var_es.png)

**Table 4. Backtest of 1-day 99% HS VaR (6,060 days, 2001–2024)**

| Measure | Value |
|---|---:|
| Exceptions | 96 (1.58% vs 1.00% expected) |
| Kupiec \(LR_{uc}\) | 17.74, p = 2.5×10⁻⁵ |
| Christoffersen \(LR_{ind}\) | 26.55, p = 2.6×10⁻⁷ |
| Conditional coverage \(LR_{cc}\) | 44.29, p = 2.4×10⁻¹⁰ |
| Worst 250-day window | 12 exceptions, ending 1 Sep 2015 (red zone) |
| 250-day windows green / yellow / red | 59% / 35% / 5% |
| Mean 99% VaR / ES | 1.63% / 1.99% |

HS VaR is rejected by all three tests. It has too many exceptions, and they come in clusters: 10 in 2008, 8 in 2015 and 8 in 2020, against an expected 2.5 a year. The figure shows why. A 252-day window moves in slow steps, so after calm years VaR is too low when a crisis starts, and it stays high for a full year after the crisis ends. The largest losses in 2008 and 2020 broke through even the ES line.

### 4.4 Alternative VaR models

![1-day 99% VaR from HS (252 days) and Filtered HS (1,000 days). Filtered HS reacts to volatility within days.](../figures/task3b_model_comparison.png)

**Table 5. VaR model comparison (common sample 15 Dec 2004 – 30 Dec 2024, 5,060 days, 51 exceptions expected)**

| Model | Exceptions | Kupiec p | Christoffersen p | CC p | Worst 250-day window |
|---|---:|---:|---:|---:|---:|
| HS (252d) | 84 | 1.6×10⁻⁵ | 9.3×10⁻⁷ | 5.5×10⁻¹⁰ | 12 |
| EWMA-normal | 108 | 1.9×10⁻¹² | 0.0025 | 1.7×10⁻¹³ | 10 |
| Filtered HS (252d) | 71 | 0.0066 | 0.099 | 0.0064 | 8 |
| **Filtered HS (1,000d)** | **59** | **0.25** | **0.19** | **0.22** | **8** |

EWMA-normal is the worst model. It reacts quickly, but the normal distribution is too thin-tailed for these returns. Filtered HS combines fast volatility updating with the empirical tail shape: with 252 days it removes the clustering (Christoffersen p = 0.10), and with 1,000 days, which gives about 10 tail points instead of 2–3, it **passes all three tests** and never leaves the Basel yellow zone.

**Table 6. 97.5% Expected Shortfall backtest (McNeil–Frey, same 5,060 days)**

| Model | Tail points | Exceedances (127 expected) | Avg loss when exceeded | Avg ES forecast | p-value |
|---|---:|---:|---:|---:|---:|
| HS (252d) | 6.3 | 158 | 1.58% | 1.47% | **0.006** |
| Filtered HS (1,000d) | 25 | 127 | 1.49% | 1.46% | **0.18** |

HS ES is too low: losses beyond VaR average 1.58% against an ES forecast of 1.47%, and the test rejects. Filtered HS has exactly the expected number of exceedances, and its ES matches realised tail losses (p = 0.18).

---

## 5. Discussion

1. **Volatility is the missing ingredient in HS.** HS fails because it ignores the volatility clustering documented in Section 4.1. Filtered HS adds the RiskMetrics volatility from Task 1 and fixes both VaR and ES. This links the two tasks: RiskMetrics reacts within days, a 252-day HS window takes a year.
2. **Diversification is regime-dependent.** Over the full sample the 60/40 portfolio's volatility is 10.5%, against 11.2% if equities and gilts were uncorrelated and 13.7% if they moved perfectly together. Most of that benefit came from the years before 2017; it weakened afterwards and reversed in 2024. A risk model that assumes a fixed negative stock–bond correlation would understate portfolio risk in the current regime.
3. **Bond risk needs its own measure.** The 2022 gilt crisis was invisible in equity volatility but extreme in gilt-yield volatility. Measuring only equity volatility misses the shock that hit UK pension funds hardest.

---

## 6. Limitations

- **Price index.** FTSE 100 returns exclude dividends, so the mean equity and portfolio returns understate total returns. This has little effect on daily volatility, correlation or VaR.
- **Constructed gilt returns.** Gilt returns come from the par-yield curve using duration, convexity and carry, not from a traded gilt total-return index. A total-return index would be a useful robustness check.
- **In-sample volatility comparison.** The GARCH models and the QML λ are estimated on the full sample. An out-of-sample comparison would be stricter.
- **One portfolio and one horizon.** Results are for a fixed 60/40 mix at a 1-day horizon. Other weights or a 10-day horizon could behave differently.

---

## 7. Conclusion

UK market risk changed substantially over 2000–2024. Equity volatility is clustered and asymmetric, best captured by GJR-GARCH, with λ = 0.94 a reasonable simple choice. Gilts were a reliable hedge for equities until about 2017, but that hedge has faded and turned into positive co-movement, as the 2022 gilt crisis showed. Plain 252-day Historical Simulation underestimates tail risk and fails every backtest, while Filtered Historical Simulation with a 1,000-day window passes the VaR and ES backtests. For a UK multi-asset portfolio, the practical lesson is to scale risk estimates with current volatility and not to rely on a stable negative stock–bond correlation.

---

## References

- Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*, 19(5), 583–602.
- Basel Committee on Banking Supervision (1996). *Supervisory framework for the use of "backtesting" in conjunction with the internal models approach to market risk capital requirements*. Bank for International Settlements.
- Basel Committee on Banking Supervision (2019). *Minimum capital requirements for market risk*. Bank for International Settlements.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Campbell, J. Y., Pflueger, C. and Viceira, L. M. (2020). Macroeconomic drivers of bond and equity risks. *Journal of Political Economy*, 128(8), 3148–3185.
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862.
- Fisher, R. A. (1921). On the "probable error" of a coefficient of correlation deduced from a small sample. *Metron*, 1, 3–32.
- Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, 48(5), 1779–1801.
- Hull, J. and White, A. (1998). Incorporating volatility updating into the historical simulation method for value-at-risk. *Journal of Risk*, 1(1), 5–19.
- J.P. Morgan/Reuters (1996). *RiskMetrics — Technical Document*, 4th edition. New York: J.P. Morgan.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73–84.
- Ljung, G. M. and Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika*, 65(2), 297–303.
- McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach. *Journal of Empirical Finance*, 7(3–4), 271–300.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.

---

## Appendix: Reproducibility

All code, raw data, processed data, outputs and figures are in the repository. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python code/run_all.py
```

`run_all.py` rebuilds the processed dataset, every table and figure, and this PDF. Exact package versions and the Python version are recorded in `requirements.lock.txt`.
