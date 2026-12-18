"""
Task 1b: estimate and evaluate the volatility model for FTSE 100 returns.

Task 1 imposes lambda = 0.94. Here we check that choice against the data:
  1. RiskMetrics (lambda = 0.94)     the Task 1 model
  2. RiskMetrics (estimated lambda)  lambda chosen to maximise the normal likelihood (QML)
  3. GARCH(1,1), Student-t errors
  4. GJR-GARCH(1,1), Student-t errors (lets bad news raise volatility more than good news)

All models are compared on the same days (after the Task 1 burn-in):
  QLIKE  = average of  log(sigma^2) + r^2 / sigma^2       lower is better
  MSE    = average of  (r^2 - sigma^2)^2                  lower is better
  Ljung-Box p on squared standardised returns (lag 10)    above 0.05 = no clustering left
  Excess kurtosis of standardised returns                 0 would mean normal tails

The comparison is in-sample: each model is fitted on the full sample.
Outputs: output/vol_model_comparison.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import kurtosis
from statsmodels.stats.diagnostic import acorr_ljungbox
from arch import arch_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from task1_riskmetrics import BURN_IN
from task3_var_es import format_pvalue

LB_LAGS = 10   # Ljung-Box lag


def riskmetrics_var(r: np.ndarray, lam: float) -> np.ndarray:
    """RiskMetrics variance with the Task 1 burn-in start (NaN during the burn-in)."""
    var = np.full(len(r), np.nan)
    var[BURN_IN] = np.mean(r[:BURN_IN] ** 2)
    for t in range(BURN_IN + 1, len(r)):
        var[t] = lam * var[t - 1] + (1.0 - lam) * r[t - 1] ** 2
    return var


def estimate_lambda(r: np.ndarray) -> float:
    """Choose lambda to minimise the normal negative log-likelihood (QML)."""
    def neg_loglik(lam: float) -> float:
        var = riskmetrics_var(r, lam)[BURN_IN:]
        return float(np.sum(np.log(var) + r[BURN_IN:] ** 2 / var))
    res = minimize_scalar(neg_loglik, bounds=(0.80, 0.999), method="bounded")
    return float(res.x)


def garch_var(r: np.ndarray, gjr: bool) -> tuple[np.ndarray, dict]:
    """Fit GARCH(1,1) or GJR-GARCH(1,1) with Student-t errors; return variance and parameters."""
    # arch works best with returns in percent
    model = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, o=1 if gjr else 0, q=1, dist="t")
    fit = model.fit(disp="off")
    var = (fit.conditional_volatility / 100) ** 2
    return np.asarray(var), dict(fit.params)


def evaluate(r: np.ndarray, var: np.ndarray) -> dict:
    """Loss functions and diagnostics on the evaluation sample."""
    r2 = r ** 2
    z = r / np.sqrt(var)
    lb = acorr_ljungbox(z ** 2, lags=[LB_LAGS], return_df=True)
    return {
        "QLIKE": float(np.mean(np.log(var) + r2 / var)),
        "MSE (x1e8)": float(np.mean((r2 - var) ** 2) * 1e8),
        "Ljung-Box p (z^2)": format_pvalue(float(lb["lb_pvalue"].iloc[0])),
        "Excess kurtosis (z)": float(kurtosis(z)),
    }


def main() -> None:
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["Date"])
    r = df["ftse_ret"].to_numpy()

    lam_hat = estimate_lambda(r)
    garch, garch_par = garch_var(r, gjr=False)
    gjr, gjr_par = garch_var(r, gjr=True)

    models = {
        f"RiskMetrics (lambda = {config.RISKMETRICS_LAMBDA})": riskmetrics_var(r, config.RISKMETRICS_LAMBDA),
        f"RiskMetrics (lambda = {lam_hat:.4f}, QML)": riskmetrics_var(r, lam_hat),
        "GARCH(1,1), Student-t": garch,
        "GJR-GARCH(1,1), Student-t": gjr,
    }

    # Same evaluation days for every model: after the Task 1 burn-in
    ev = slice(BURN_IN, None)
    rows = [{"Model": name, **evaluate(r[ev], var[ev])} for name, var in models.items()]
    table = pd.DataFrame(rows).round(4)

    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.OUTPUT / "vol_model_comparison.csv", index=False)

    print("=== Task 1b: Volatility Model Comparison (FTSE 100, in-sample) ===")
    print(f"Evaluation sample         : {df['Date'].iloc[BURN_IN].date()} -> {df['Date'].iloc[-1].date()} "
          f"({len(r) - BURN_IN} days)")
    print(f"Estimated lambda (QML)    : {lam_hat:.4f}  (Task 1 assumes {config.RISKMETRICS_LAMBDA})")
    print(f"GARCH(1,1)                : alpha={garch_par['alpha[1]']:.4f}, beta={garch_par['beta[1]']:.4f}, "
          f"persistence={garch_par['alpha[1]'] + garch_par['beta[1]']:.4f}, t df={garch_par['nu']:.1f}")
    print(f"GJR-GARCH(1,1)            : alpha={gjr_par['alpha[1]']:.4f}, gamma={gjr_par['gamma[1]']:.4f}, "
          f"beta={gjr_par['beta[1]']:.4f}, t df={gjr_par['nu']:.1f}")
    print(table.to_string(index=False))
    print("Lower QLIKE / MSE = better forecasts. Ljung-Box p above 0.05 = no volatility clustering left.")
    print("Saved CSV                 : output/vol_model_comparison.csv")


if __name__ == "__main__":
    main()
