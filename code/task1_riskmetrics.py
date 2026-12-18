"""
Task 1: Estimate conditional volatility of FTSE 100 returns using RiskMetrics (lambda = 0.94).
Outputs: output/riskmetrics_vol.csv and figures/task1_riskmetrics_vol.png
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless backend for Codespaces
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def compute_riskmetrics_vol(df: pd.DataFrame, lam: float) -> pd.DataFrame:
    """Apply RiskMetrics variance recursion to daily FTSE 100 log returns."""
    r = df["ftse_ret"].to_numpy()
    n = len(r)

    # RiskMetrics variance: var[t] = lam * var[t-1] + (1 - lam) * r[t-1]^2
    # Initialised at r[0]^2 so day t uses only information through t-1.
    var = np.empty(n)
    var[0] = r[0] ** 2
    for t in range(1, n):
        var[t] = lam * var[t - 1] + (1.0 - lam) * (r[t - 1] ** 2)

    out = df.copy()
    out["riskmetrics_var"] = var
    out["riskmetrics_vol"] = np.sqrt(var)
    # Annualised volatility (252 trading days)
    out["riskmetrics_vol_ann"] = out["riskmetrics_vol"] * np.sqrt(252)
    return out


def plot_riskmetrics_vol(df: pd.DataFrame) -> None:
    """Plot annualised RiskMetrics volatility with crisis markers."""
    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.plot(
        df["Date"],
        df["riskmetrics_vol_ann"] * 100,
        color="tab:blue",
        linewidth=1.1,
        label="RiskMetrics Volatility (annualised, %)",
    )

    # Shade key UK stress episodes
    episodes = [
        ("2008-09-01", "2009-03-31", "GFC", "tab:red"),
        ("2020-02-20", "2020-04-30", "COVID", "tab:orange"),
        ("2022-09-01", "2022-10-31", "Gilt crisis", "tab:purple"),
    ]
    for start, end, label, color in episodes:
        ax.axvspan(
            pd.Timestamp(start),
            pd.Timestamp(end),
            color=color,
            alpha=0.15,
            label=label,
        )

    ax.set_title("FTSE 100 RiskMetrics Conditional Volatility (λ = 0.94)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualised Volatility (%)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / "task1_riskmetrics_vol.png", dpi=300)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["Date"])
    df = compute_riskmetrics_vol(df, config.RISKMETRICS_LAMBDA)

    # Save numerical output
    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    out_cols = ["Date", "ftse_ret", "riskmetrics_var", "riskmetrics_vol", "riskmetrics_vol_ann"]
    df[out_cols].to_csv(config.OUTPUT / "riskmetrics_vol.csv", index=False)

    # Generate plot
    plot_riskmetrics_vol(df)

    # Print summary for report
    peak_idx = df["riskmetrics_vol_ann"].idxmax()
    print("=== Task 1: RiskMetrics Volatility Summary ===")
    print(f"Lambda                    : {config.RISKMETRICS_LAMBDA}")
    print(f"Mean annualised vol       : {df['riskmetrics_vol_ann'].mean() * 100:.2f}%")
    print(f"Peak annualised vol       : {df.loc[peak_idx, 'riskmetrics_vol_ann'] * 100:.2f}% "
          f"on {df.loc[peak_idx, 'Date'].date()}")
    print("Saved CSV                 : output/riskmetrics_vol.csv")
    print("Saved Figure              : figures/task1_riskmetrics_vol.png")


if __name__ == "__main__":
    main()