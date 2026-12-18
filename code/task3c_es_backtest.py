"""
Task 3c: Expected Shortfall at 97.5% (the Basel FRTB level) and an ES backtest.

Why 97.5%: with a 252-day window, 99% ES averages only about 3 returns.
At 97.5% it averages about 7, and the 1,000-day FHS window gives about 25.

Models: HS (252 days) and Filtered HS (1,000 days), on the same days as Task 3b.

ES backtest (McNeil and Frey, 2000):
  Step 1: find the days when the loss is bigger than the 97.5% VaR
  Step 2: on those days, residual = (loss - ES forecast) / EWMA volatility
  Step 3: if ES is right, the residuals average 0; if ES is too low, they average above 0
  Step 4: bootstrap p-value for "average residual > 0" (small p = ES too low)

Outputs: output/es_backtest.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from task3_var_es import format_pvalue
from task3b_model_comparison import ewma_vol, BURN_IN, FHS_LONG_WINDOW

ES_LEVEL = 0.975          # Basel FRTB confidence level for ES
N_BOOT = 10_000           # bootstrap draws for the ES backtest p-value
SEED = 42                 # fixed seed so the p-value is reproducible


def hs_var_es(r: np.ndarray, window: int, level: float) -> tuple[np.ndarray, np.ndarray]:
    """HS VaR and ES for day t from the previous `window` raw returns."""
    alpha = 1.0 - level
    var = np.full(len(r), np.nan)
    es = np.full(len(r), np.nan)
    for t in range(window, len(r)):
        hist = r[t - window : t]
        q = np.quantile(hist, alpha)
        var[t] = -q
        es[t] = -hist[hist <= q].mean()
    return var, es


def fhs_var_es(r: np.ndarray, sigma: np.ndarray, window: int, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Filtered HS VaR and ES: tail of the standardised returns, scaled by today's volatility."""
    alpha = 1.0 - level
    z = r / sigma
    var = np.full(len(r), np.nan)
    es = np.full(len(r), np.nan)
    for t in range(BURN_IN + window, len(r)):
        hist = z[t - window : t]
        q = np.quantile(hist, alpha)
        var[t] = -sigma[t] * q
        es[t] = -sigma[t] * hist[hist <= q].mean()
    return var, es


def es_backtest(loss: np.ndarray, var: np.ndarray, es: np.ndarray, sigma: np.ndarray) -> dict:
    """McNeil-Frey exceedance-residual test with a one-sided bootstrap p-value."""
    hit = loss > var
    resid = (loss[hit] - es[hit]) / sigma[hit]

    # Bootstrap under "mean residual = 0": centre the residuals, resample, compare means
    rng = np.random.default_rng(SEED)
    centred = resid - resid.mean()
    draws = rng.choice(centred, size=(N_BOOT, len(centred)), replace=True).mean(axis=1)
    p_value = float(np.mean(draws >= resid.mean()))

    return {
        "exceedances": int(hit.sum()),
        "avg_loss_on_exceedance": float(loss[hit].mean()),
        "avg_es_forecast": float(es[hit].mean()),
        "mean_residual": float(resid.mean()),
        "p_value": p_value,
    }


def main() -> None:
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["Date"])
    r = df["port_ret"].to_numpy()
    sigma = ewma_vol(r, config.RISKMETRICS_LAMBDA, BURN_IN)

    hs_var, hs_es = hs_var_es(r, config.ROLLING_WINDOW, ES_LEVEL)
    fhs_var, fhs_es = fhs_var_es(r, sigma, FHS_LONG_WINDOW, ES_LEVEL)

    # Same days as Task 3b: every model has a forecast
    keep = ~np.isnan(hs_var) & ~np.isnan(fhs_var)
    loss = -r[keep]
    alpha = 1.0 - ES_LEVEL

    rows = []
    for name, var, es, window in [
        ("HS (252d)", hs_var, hs_es, config.ROLLING_WINDOW),
        ("Filtered HS (1,000d)", fhs_var, fhs_es, FHS_LONG_WINDOW),
    ]:
        res = es_backtest(loss, var[keep], es[keep], sigma[keep])
        rows.append({
            "Model": name,
            "Tail points per ES": round(window * alpha, 1),
            "Mean ES 97.5%": f"{np.nanmean(es[keep]):.2%}",
            "Exceedances": res["exceedances"],
            "Expected": round(keep.sum() * alpha),
            "Avg loss when exceeded": f"{res['avg_loss_on_exceedance']:.2%}",
            "Avg ES forecast then": f"{res['avg_es_forecast']:.2%}",
            "Mean residual": round(res["mean_residual"], 4),
            "ES test p": format_pvalue(res["p_value"]),
        })
    table = pd.DataFrame(rows)

    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.OUTPUT / "es_backtest.csv", index=False)

    dates = df.loc[keep, "Date"]
    print("=== Task 3c: 97.5% Expected Shortfall Backtest (McNeil-Frey) ===")
    print(f"Sample                    : {dates.min().date()} -> {dates.max().date()} ({keep.sum()} days)")
    print(table.to_string(index=False))
    print("Small p (below 0.05) = ES is too low: realised tail losses exceed the forecast.")
    print("Saved CSV                 : output/es_backtest.csv")


if __name__ == "__main__":
    main()
