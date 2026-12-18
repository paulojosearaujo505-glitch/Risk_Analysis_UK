"""
Task 2: 252-day rolling correlation between FTSE 100 returns and 10y gilt returns.

The gilt return is approximated from the yield change with the duration rule
(gilt_ret = -D * dy), so the correlation has the usual price-on-price reading:
  negative -> gilts rise when equities fall (gilts hedge equities)
  positive -> stocks and gilts fall together (diversification weakens)

Outputs: output/rolling_corr.csv and figures/task2_rolling_corr.png
"""

import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def compute_rolling_corr(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 252-day rolling correlation between equity and gilt returns."""
    out = df.copy()

    # Bond prices move opposite to yields: gilt return = -duration * yield change
    out["gilt_ret"] = -config.BOND_DURATION * out["gilt_dy"]

    # Require a full 252 observations before computing the correlation
    out["rolling_corr_252"] = (
        out["ftse_ret"]
        .rolling(window=config.ROLLING_WINDOW, min_periods=config.ROLLING_WINDOW)
        .corr(out["gilt_ret"])
    )
    return out


def plot_rolling_corr(df: pd.DataFrame) -> None:
    """Plot the 252-day rolling correlation with a zero line and crisis shading."""
    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.plot(
        df["Date"],
        df["rolling_corr_252"],
        color="tab:blue",
        linewidth=1.1,
        label="252-day rolling correlation",
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)

    # Shade key UK stress periods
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

    # Reading guide for the sign
    ax.text(0.01, 0.04, "Below 0: gilts hedge equities", transform=ax.transAxes,
            fontsize=9, color="dimgray")
    ax.text(0.01, 0.92, "Above 0: stocks and gilts fall together", transform=ax.transAxes,
            fontsize=9, color="dimgray")

    ax.set_title("252-Day Rolling Correlation: FTSE 100 Returns vs 10y Gilt Returns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Correlation")
    ax.set_ylim(-1.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / "task2_rolling_corr.png", dpi=300)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["Date"])
    df = compute_rolling_corr(df)

    # Save numerical output
    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    out_cols = ["Date", "ftse_ret", "gilt_dy", "gilt_ret", "rolling_corr_252"]
    df[out_cols].to_csv(config.OUTPUT / "rolling_corr.csv", index=False)

    # Generate plot
    plot_rolling_corr(df)

    # Print summary stats
    valid = df.dropna(subset=["rolling_corr_252"])
    min_idx = valid["rolling_corr_252"].idxmin()
    max_idx = valid["rolling_corr_252"].idxmax()

    print("=== Task 2: Rolling Correlation Summary (equity vs gilt returns) ===")
    print(f"Window length             : {config.ROLLING_WINDOW} trading days")
    print(f"Valid observations        : {len(valid)}")
    print(f"Mean correlation          : {valid['rolling_corr_252'].mean():.4f}")
    print(f"Min correlation           : {valid.loc[min_idx, 'rolling_corr_252']:.4f} "
          f"on {valid.loc[min_idx, 'Date'].date()}  (strongest hedge)")
    print(f"Max correlation           : {valid.loc[max_idx, 'rolling_corr_252']:.4f} "
          f"on {valid.loc[max_idx, 'Date'].date()}  (weakest diversification)")
    print("Saved CSV                 : output/rolling_corr.csv")
    print("Saved Figure              : figures/task2_rolling_corr.png")


if __name__ == "__main__":
    main()