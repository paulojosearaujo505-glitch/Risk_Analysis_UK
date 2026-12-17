"""
Task 2: 252-day rolling correlation between FTSE 100 returns and 10y gilt yield changes.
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
    """Compute 252-day rolling correlation between equity returns and yield changes."""
    out = df.copy()
    # Require full 252 observations before computing correlation
    out["rolling_corr_252"] = (
        out["ftse_ret"]
        .rolling(window=config.ROLLING_WINDOW, min_periods=config.ROLLING_WINDOW)
        .corr(out["gilt_dy"])
    )
    return out


def plot_rolling_corr(df: pd.DataFrame) -> None:
    """Plot 252-day rolling correlation with zero line and crisis shading."""
    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.plot(
        df["Date"],
        df["rolling_corr_252"],
        color="tab:blue",
        linewidth=1.1,
        label="252-day Rolling Correlation",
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

    ax.set_title("252-Day Rolling Correlation: FTSE 100 Returns vs 10y Gilt Yield Changes")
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
    out_cols = ["Date", "ftse_ret", "gilt_dy", "rolling_corr_252"]
    df[out_cols].to_csv(config.OUTPUT / "rolling_corr.csv", index=False)

    # Generate plot
    plot_rolling_corr(df)

    # Print summary stats
    valid = df.dropna(subset=["rolling_corr_252"])
    min_idx = valid["rolling_corr_252"].idxmin()
    max_idx = valid["rolling_corr_252"].idxmax()

    print("=== Task 2: Rolling Correlation Summary ===")
    print(f"Window length             : {config.ROLLING_WINDOW} trading days")
    print(f"Valid observations        : {len(valid)}")
    print(f"Mean correlation          : {valid['rolling_corr_252'].mean():.4f}")
    print(f"Min correlation           : {valid.loc[min_idx, 'rolling_corr_252']:.4f} "
          f"on {valid.loc[min_idx, 'Date'].date()}")
    print(f"Max correlation           : {valid.loc[max_idx, 'rolling_corr_252']:.4f} "
          f"on {valid.loc[max_idx, 'Date'].date()}")
    print("Saved CSV                 : output/rolling_corr.csv")
    print("Saved Figure              : figures/task2_rolling_corr.png")


if __name__ == "__main__":
    main()