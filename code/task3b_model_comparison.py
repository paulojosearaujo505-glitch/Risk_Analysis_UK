"""
Task 3b: compare three 1-day 99% VaR models for the 60/40 portfolio.

  1. HS       Historical Simulation on the last 252 raw returns (the Task 3 model)
  2. EWMA-N   RiskMetrics volatility (lambda = 0.94) with a normal distribution
  3. FHS      Filtered Historical Simulation: rescale past returns by their EWMA
              volatility, take the 1% quantile, then scale up by today's volatility
              (Barone-Adesi et al., 1999; Hull and White, 1998). Two windows: 252 and 1,000 days.

All models are backtested on the same days, so the comparison is fair.
Outputs: output/model_comparison.csv, output/model_var_series.csv,
         figures/task3b_model_comparison.png
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from task3_var_es import compute_hs_var_es, run_backtests, format_pvalue

BURN_IN = config.ROLLING_WINDOW   # days used only to start the EWMA variance (as in Task 1)
FHS_LONG_WINDOW = 1000            # longer FHS window: more tail points for the 1% quantile


def ewma_vol(r: np.ndarray, lam: float, burn_in: int) -> np.ndarray:
    """RiskMetrics volatility for day t using returns up to t-1 (NaN during the burn-in)."""
    var = np.full(len(r), np.nan)
    var[burn_in] = np.mean(r[:burn_in] ** 2)
    for t in range(burn_in + 1, len(r)):
        var[t] = lam * var[t - 1] + (1.0 - lam) * r[t - 1] ** 2
    return np.sqrt(var)


def ewma_normal_var(sigma: np.ndarray) -> np.ndarray:
    """Normal VaR: z * sigma, with z = 2.326 for 99%."""
    return norm.ppf(config.VAR_LEVEL) * sigma


def fhs_var(r: np.ndarray, sigma: np.ndarray, window: int) -> np.ndarray:
    """Filtered HS VaR for day t.

    Step 1: standardise each past return by that day's volatility: z_s = r_s / sigma_s
    Step 2: take the 1% quantile of the last `window` standardised returns
    Step 3: VaR_t = -sigma_t * that quantile
    """
    z = r / sigma
    alpha = 1.0 - config.VAR_LEVEL
    out = np.full(len(r), np.nan)
    start = BURN_IN + window
    for t in range(start, len(r)):
        out[t] = -sigma[t] * np.quantile(z[t - window : t], alpha)
    return out


def backtest_row(df: pd.DataFrame, var_col: str, name: str) -> dict:
    """Run the Task 3 backtests on any VaR column (run_backtests reads the 'hs_var_99' column)."""
    res = run_backtests(df[["Date", "port_ret"]].assign(hs_var_99=df[var_col]))
    return {
        "Model": name,
        "N": res["N"],
        "Exceptions": res["exceptions"],
        "Rate": f"{res['exception_rate']:.2%}",
        "Kupiec p": format_pvalue(res["kupiec_pvalue"]),
        "Christoffersen p": format_pvalue(res["christoffersen_pvalue"]),
        "CC p": format_pvalue(res["cc_pvalue"]),
        "Worst 250d window": res["basel_max"],
        "Mean VaR": f"{df[var_col].mean():.2%}",
    }


def plot_models(df: pd.DataFrame) -> None:
    """Portfolio returns against the HS and FHS-1000 VaR thresholds."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(df["Date"], df["port_ret"] * 100, color="lightgray", linewidth=0.6,
            label="Portfolio daily return (%)")
    ax.plot(df["Date"], -df["hs_var_99"] * 100, color="tab:red", linewidth=1.0,
            label="HS 99% VaR (252d)")
    ax.plot(df["Date"], -df["fhs1000_var_99"] * 100, color="tab:blue", linewidth=1.0,
            label="Filtered HS 99% VaR (1,000d)")
    ax.set_title("HS vs Filtered HS: 1-Day 99% VaR, 60/40 UK Equity-Gilt Portfolio")
    ax.set_xlabel("Date")
    ax.set_ylabel("Return / Loss (%)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", fontsize=config.LEGEND_FONTSIZE)
    fig.tight_layout()
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / "task3b_model_comparison.png", dpi=300)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["Date"])
    r = df["port_ret"].to_numpy()

    # VaR from each model (positive numbers = loss thresholds)
    df = compute_hs_var_es(df)
    sigma = ewma_vol(r, config.RISKMETRICS_LAMBDA, BURN_IN)
    df["ewma_vol"] = sigma
    df["ewman_var_99"] = ewma_normal_var(sigma)
    df["fhs252_var_99"] = fhs_var(r, sigma, config.ROLLING_WINDOW)
    df["fhs1000_var_99"] = fhs_var(r, sigma, FHS_LONG_WINDOW)

    # Common sample: the days on which every model has a forecast
    models = {
        "hs_var_99": "HS (252d)",
        "ewman_var_99": "EWMA-normal",
        "fhs252_var_99": "Filtered HS (252d)",
        "fhs1000_var_99": "Filtered HS (1,000d)",
    }
    common = df.dropna(subset=list(models)).reset_index(drop=True)

    table = pd.DataFrame([backtest_row(common, col, name) for col, name in models.items()])

    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.OUTPUT / "model_comparison.csv", index=False)
    common[["Date", "port_ret", "ewma_vol", *models]].to_csv(
        config.OUTPUT / "model_var_series.csv", index=False)
    plot_models(common)

    print("=== Task 3b: VaR Model Comparison (99%, 1-day) ===")
    print(f"Common sample             : {common['Date'].min().date()} -> {common['Date'].max().date()} "
          f"({len(common)} days, expected exceptions = {len(common) * (1 - config.VAR_LEVEL):.0f})")
    print(table.to_string(index=False))
    print("A p-value above 0.05 means the model passes that test.")
    print("Saved CSV                 : output/model_comparison.csv, output/model_var_series.csv")
    print("Saved Figure              : figures/task3b_model_comparison.png")


if __name__ == "__main__":
    main()
