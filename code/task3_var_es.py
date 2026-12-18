"""
Task 3: 1-day 99% Historical Simulation VaR, ES, and backtesting
for a 60/40 FTSE 100 + 10y gilt portfolio.

The portfolio return (port_ret) is built once in prepare_data.py from simple returns.

Backtests reported:
  - Kupiec unconditional coverage (LR_uc): is the exception rate right?
  - Christoffersen independence (LR_ind): do exceptions cluster?
  - Joint conditional coverage (LR_cc = LR_uc + LR_ind): both at once
  - Basel traffic light: exceptions in each rolling 250-day window
  - Exceptions by calendar year

Outputs: output/var_es.csv, output/backtest_summary.csv,
         output/exceptions_by_year.csv, figures/task3_var_es.png
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

# Basel traffic light for a 99% VaR over 250 days: green 0-4, yellow 5-9, red 10+
BASEL_WINDOW = 250
BASEL_YELLOW = 5
BASEL_RED = 10


def format_pvalue(p: float) -> str:
    """Show small p-values in scientific notation instead of rounding them to 0.0000."""
    if np.isnan(p):
        return "n/a"
    return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"


def basel_zone(count: int) -> str:
    """Basel traffic-light zone for a number of exceptions in a 250-day window."""
    if count >= BASEL_RED:
        return "Red"
    if count >= BASEL_YELLOW:
        return "Yellow"
    return "Green"


def compute_hs_var_es(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling 252-day Historical Simulation 99% VaR and ES (no look-ahead)."""
    out = df.copy()
    r = out["port_ret"].to_numpy()
    n = len(r)
    win = config.ROLLING_WINDOW
    alpha = 1.0 - config.VAR_LEVEL  # 1% tail quantile

    var_arr = np.full(n, np.nan)
    es_arr = np.full(n, np.nan)

    for t in range(win, n):
        hist = r[t - win : t]  # strictly prior 252 days
        q = np.quantile(hist, alpha)
        var_arr[t] = -q
        tail = hist[hist <= q]
        es_arr[t] = -tail.mean() if len(tail) > 0 else np.nan

    out["hs_var_99"] = var_arr
    out["hs_es_99"] = es_arr
    return out


def run_backtests(df: pd.DataFrame) -> dict:
    """Kupiec, Christoffersen and joint conditional-coverage tests, plus Basel and yearly counts."""
    valid = df.dropna(subset=["hs_var_99"]).copy()
    valid["exception"] = (valid["port_ret"] < -valid["hs_var_99"]).astype(int)

    N = len(valid)
    x = int(valid["exception"].sum())
    p = 1.0 - config.VAR_LEVEL
    p_hat = x / N

    # Kupiec unconditional coverage test (chi-square, 1 df)
    if x == 0 or x == N:
        lr_uc = np.nan
    else:
        ll_null = (N - x) * np.log(1 - p) + x * np.log(p)
        ll_alt = (N - x) * np.log(1 - p_hat) + x * np.log(p_hat)
        lr_uc = -2.0 * (ll_null - ll_alt)
    # chi2.sf gives the upper tail directly, which stays accurate for very small p-values
    p_uc = chi2.sf(lr_uc, df=1) if not np.isnan(lr_uc) else np.nan

    # Christoffersen independence test (chi-square, 1 df)
    exc = valid["exception"].to_numpy()
    n00 = int(np.sum((exc[:-1] == 0) & (exc[1:] == 0)))
    n01 = int(np.sum((exc[:-1] == 0) & (exc[1:] == 1)))
    n10 = int(np.sum((exc[:-1] == 1) & (exc[1:] == 0)))
    n11 = int(np.sum((exc[:-1] == 1) & (exc[1:] == 1)))

    pi0 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi1 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    pi = (n01 + n11) / max(N - 1, 1)

    def safe_log(val: float) -> float:
        return np.log(val) if val > 0 else 0.0

    ll_ind_null = (n00 + n10) * safe_log(1 - pi) + (n01 + n11) * safe_log(pi)
    ll_ind_alt = (
        n00 * safe_log(1 - pi0) + n01 * safe_log(pi0)
        + n10 * safe_log(1 - pi1) + n11 * safe_log(pi1)
    )
    lr_ind = -2.0 * (ll_ind_null - ll_ind_alt)
    p_ind = chi2.sf(lr_ind, df=1) if lr_ind >= 0 else np.nan

    # Joint conditional coverage test: LR_cc = LR_uc + LR_ind (chi-square, 2 df)
    lr_cc = lr_uc + lr_ind
    p_cc = chi2.sf(lr_cc, df=2) if not np.isnan(lr_cc) else np.nan

    # Basel traffic light: exceptions in every rolling 250-day window
    valid["exc_250d"] = valid["exception"].rolling(BASEL_WINDOW, min_periods=BASEL_WINDOW).sum()
    windows = valid["exc_250d"].dropna().astype(int)
    worst_idx = windows.idxmax()
    zones = windows.apply(basel_zone)
    zone_share = zones.value_counts(normalize=True).reindex(["Green", "Yellow", "Red"], fill_value=0.0)

    # Exceptions by calendar year
    by_year = (
        valid.groupby(valid["Date"].dt.year)["exception"]
        .agg(days="count", exceptions="sum")
        .rename_axis("year")
        .reset_index()
    )

    return {
        "N": N,
        "exceptions": x,
        "exception_rate": p_hat,
        "expected_rate": p,
        "kupiec_lr": lr_uc,
        "kupiec_pvalue": p_uc,
        "christoffersen_lr": lr_ind,
        "christoffersen_pvalue": p_ind,
        "cc_lr": lr_cc,
        "cc_pvalue": p_cc,
        "basel_max": int(windows.max()),
        "basel_max_end": valid.loc[worst_idx, "Date"].date(),
        "basel_zone_share": zone_share,
        "by_year": by_year,
        "valid_df": valid,
    }


def plot_var_es(valid: pd.DataFrame) -> None:
    """Plot portfolio returns, the 99% VaR and ES thresholds, and exception dates."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(valid["Date"], valid["port_ret"] * 100, color="lightgray",
            linewidth=0.6, label="Portfolio daily return (%)")
    ax.plot(valid["Date"], -valid["hs_var_99"] * 100, color="tab:red",
            linewidth=1.2, label="99% HS VaR threshold (%)")
    ax.plot(valid["Date"], -valid["hs_es_99"] * 100, color="darkred", linestyle=":",
            linewidth=1.2, label="99% HS ES (%)")

    exc = valid[valid["exception"] == 1]
    ax.scatter(exc["Date"], exc["port_ret"] * 100, color="black", s=14,
               zorder=3, label=f"Exceptions ({len(exc)})")

    ax.axhline(0.0, color="grey", linewidth=0.6)
    ax.set_title("1-Day 99% Historical Simulation VaR: 60/40 UK Equity-Gilt Portfolio")
    ax.set_xlabel("Date")
    ax.set_ylabel("Return / Loss (%)")
    ax.grid(True, linestyle="--", alpha=0.5)
    # Legend below the chart so it never covers exceptions
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=config.LEGEND_FONTSIZE)
    fig.tight_layout()

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / "task3_var_es.png", dpi=300)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["Date"])
    df = compute_hs_var_es(df)

    # Save daily VaR/ES series
    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    out_cols = ["Date", "ftse_simple_ret", "gilt_ret", "port_ret", "hs_var_99", "hs_es_99"]
    df[out_cols].to_csv(config.OUTPUT / "var_es.csv", index=False)

    # Backtest
    res = run_backtests(df)
    valid = res["valid_df"]
    share = res["basel_zone_share"]

    summary = pd.DataFrame({
        "metric": [
            "Portfolio weights",
            "Gilt return model",
            "Window (days)",
            "VaR confidence",
            "Out-of-sample days (N)",
            "VaR exceptions (x)",
            "Exception rate",
            "Expected rate",
            "Kupiec LR (uc)",
            "Kupiec p-value",
            "Christoffersen LR (ind)",
            "Christoffersen p-value",
            "Conditional coverage LR (cc)",
            "Conditional coverage p-value",
            "Max exceptions in any 250-day window",
            "Worst 250-day window ends",
            "Basel zone (worst window)",
            "Share of 250-day windows Green/Yellow/Red",
            "Mean ES 99% (daily)",
        ],
        "value": [
            f"{config.EQ_WEIGHT:.0%} Equity / {config.BOND_WEIGHT:.0%} Gilt",
            "Carry + yield-dependent duration + convexity",
            config.ROLLING_WINDOW,
            config.VAR_LEVEL,
            res["N"],
            res["exceptions"],
            round(res["exception_rate"], 5),
            round(res["expected_rate"], 4),
            round(res["kupiec_lr"], 4),
            format_pvalue(res["kupiec_pvalue"]),
            round(res["christoffersen_lr"], 4),
            format_pvalue(res["christoffersen_pvalue"]),
            round(res["cc_lr"], 4),
            format_pvalue(res["cc_pvalue"]),
            res["basel_max"],
            res["basel_max_end"],
            basel_zone(res["basel_max"]),
            f"{share['Green']:.0%} / {share['Yellow']:.0%} / {share['Red']:.0%}",
            round(float(valid["hs_es_99"].mean()), 5),
        ],
    })
    summary.to_csv(config.OUTPUT / "backtest_summary.csv", index=False)
    res["by_year"].to_csv(config.OUTPUT / "exceptions_by_year.csv", index=False)

    plot_var_es(valid)

    top_years = res["by_year"].sort_values("exceptions", ascending=False).head(3)
    top_text = ", ".join(f"{int(r.year)}: {int(r.exceptions)}" for r in top_years.itertuples())

    print("=== Task 3: HS VaR & ES Summary ===")
    print(f"Portfolio                 : {config.EQ_WEIGHT:.0%} Equity / {config.BOND_WEIGHT:.0%} Gilt")
    print(f"Out-of-sample days (N)    : {res['N']}")
    print(f"VaR exceptions (x)        : {res['exceptions']} ({res['exception_rate']:.2%} vs expected {res['expected_rate']:.2%})")
    print(f"Kupiec POF test           : LR={res['kupiec_lr']:.4f}, p={format_pvalue(res['kupiec_pvalue'])}")
    print(f"Christoffersen ind test   : LR={res['christoffersen_lr']:.4f}, p={format_pvalue(res['christoffersen_pvalue'])}")
    print(f"Conditional coverage test : LR={res['cc_lr']:.4f}, p={format_pvalue(res['cc_pvalue'])}")
    print(f"Basel worst 250-day window: {res['basel_max']} exceptions, ending {res['basel_max_end']} "
          f"({basel_zone(res['basel_max'])} zone)")
    print(f"Windows Green/Yellow/Red  : {share['Green']:.0%} / {share['Yellow']:.0%} / {share['Red']:.0%}")
    print(f"Most exceptions by year   : {top_text}")
    print(f"Mean ES 99% (daily)       : {valid['hs_es_99'].mean():.5f}")
    print("Saved CSV                 : output/var_es.csv")
    print("Saved Summary             : output/backtest_summary.csv")
    print("Saved By-year             : output/exceptions_by_year.csv")
    print("Saved Figure              : figures/task3_var_es.png")


if __name__ == "__main__":
    main()
