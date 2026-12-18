"""
Task 1: RiskMetrics conditional volatility (lambda = 0.94).

Top panel   : FTSE 100 return volatility (annualised, %)
Bottom panel: 10y gilt yield-change volatility (annualised, basis points),
              which shows the 2022 gilt crisis, a bond-market event

Volatility is reported after a one-year burn-in used to set the starting variance.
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

# Days used only to initialise the variance (excluded from all reported statistics)
BURN_IN = config.ROLLING_WINDOW


def riskmetrics_variance(x: np.ndarray, lam: float, burn_in: int) -> np.ndarray:
    """RiskMetrics variance recursion for any daily series.

    The first `burn_in` days only set the starting variance and are left as NaN,
    so every reported value uses information through t-1 only.
    """
    var = np.full(len(x), np.nan)
    # Starting value: average squared change over the burn-in window, assigned to day burn_in
    var[burn_in] = np.mean(x[:burn_in] ** 2)
    # RiskMetrics recursion: var[t] = lam * var[t-1] + (1 - lam) * x[t-1]^2
    for t in range(burn_in + 1, len(x)):
        var[t] = lam * var[t - 1] + (1.0 - lam) * x[t - 1] ** 2
    return var


def compute_riskmetrics_vol(df: pd.DataFrame, lam: float, burn_in: int) -> pd.DataFrame:
    """RiskMetrics volatility for FTSE 100 returns and gilt yield changes."""
    out = df.copy()
    ann = np.sqrt(config.TRADING_DAYS)

    # FTSE 100 return volatility
    out["riskmetrics_var"] = riskmetrics_variance(out["ftse_ret"].to_numpy(), lam, burn_in)
    out["riskmetrics_vol"] = np.sqrt(out["riskmetrics_var"])
    out["riskmetrics_vol_ann"] = out["riskmetrics_vol"] * ann

    # Gilt yield-change volatility, annualised, in basis points (1 bp = 0.0001)
    gilt_var = riskmetrics_variance(out["gilt_dy"].to_numpy(), lam, burn_in)
    out["gilt_dy_vol_ann_bp"] = np.sqrt(gilt_var) * ann * 10_000
    return out


def shade_episodes(ax, labels: set) -> None:
    """Shade the stress episodes whose label is in `labels`."""
    for start, end, label, color in config.STRESS_EPISODES:
        if label in labels:
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=color, alpha=0.15, label=label)


def plot_riskmetrics_vol(df: pd.DataFrame) -> None:
    """Two panels: FTSE 100 volatility (equity shocks) and gilt yield volatility (bond shocks)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax1.plot(df["Date"], df["riskmetrics_vol_ann"] * 100, color="tab:blue", linewidth=1.1,
             label="FTSE 100 volatility (annualised, %)")
    shade_episodes(ax1, {"GFC", "COVID"})
    ax1.set_title(f"RiskMetrics Conditional Volatility (λ = {config.RISKMETRICS_LAMBDA})")
    ax1.set_ylabel("Volatility (%)")

    ax2.plot(df["Date"], df["gilt_dy_vol_ann_bp"], color="tab:green", linewidth=1.1,
             label="10y gilt yield volatility (annualised, bp)")
    shade_episodes(ax2, {"Gilt crisis"})
    ax2.set_ylabel("Volatility (bp)")
    ax2.set_xlabel("Date")

    for ax in (ax1, ax2):
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=config.LEGEND_FONTSIZE)
    fig.tight_layout()

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / "task1_riskmetrics_vol.png", dpi=300)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["Date"])
    df = compute_riskmetrics_vol(df, config.RISKMETRICS_LAMBDA, BURN_IN)

    # Save numerical output
    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    out_cols = ["Date", "ftse_ret", "riskmetrics_var", "riskmetrics_vol", "riskmetrics_vol_ann",
                "gilt_dy", "gilt_dy_vol_ann_bp"]
    df[out_cols].to_csv(config.OUTPUT / "riskmetrics_vol.csv", index=False)

    plot_riskmetrics_vol(df)

    # Print summary for report (burn-in days are NaN and skipped automatically)
    peak_idx = df["riskmetrics_vol_ann"].idxmax()
    gilt_peak_idx = df["gilt_dy_vol_ann_bp"].idxmax()
    first_date = df.loc[df["riskmetrics_vol_ann"].first_valid_index(), "Date"].date()
    print("=== Task 1: RiskMetrics Volatility Summary ===")
    print(f"Lambda                    : {config.RISKMETRICS_LAMBDA}")
    print(f"Burn-in (days excluded)   : {BURN_IN}")
    print(f"First reported date       : {first_date}")
    print(f"Mean annualised vol       : {df['riskmetrics_vol_ann'].mean() * 100:.2f}%")
    print(f"Peak annualised vol       : {df.loc[peak_idx, 'riskmetrics_vol_ann'] * 100:.2f}% "
          f"on {df.loc[peak_idx, 'Date'].date()}")
    print(f"Gilt yield vol (mean)     : {df['gilt_dy_vol_ann_bp'].mean():.0f} bp a year")
    print(f"Gilt yield vol (peak)     : {df.loc[gilt_peak_idx, 'gilt_dy_vol_ann_bp']:.0f} bp "
          f"on {df.loc[gilt_peak_idx, 'Date'].date()}")
    print("Saved CSV                 : output/riskmetrics_vol.csv")
    print("Saved Figure              : figures/task1_riskmetrics_vol.png")


if __name__ == "__main__":
    main()
