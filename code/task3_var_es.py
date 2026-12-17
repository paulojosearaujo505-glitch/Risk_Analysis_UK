"""
Task 3: 1-day 99% Historical Simulation VaR, ES, and backtesting
for a 60/40 FTSE 100 + 10y gilt portfolio.
Outputs: output/var_es.csv, output/backtest_summary.csv, figures/task3_var_es.png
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


def compute_portfolio_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Construct daily 60/40 equity + gilt portfolio return using duration approximation."""
    out = df.copy()
    # Gilt return approx = - modified duration * change in yield
    out["gilt_ret"] = -config.BOND_DURATION * out["gilt_dy"]
    out["port_ret"] = (
        config.EQ_WEIGHT * out["ftse_ret"]
        + config.BOND_WEIGHT * out["gilt_ret"]
    )
    return out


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
    """Compute exception counts, Kupiec POF, and Christoffersen independence tests."""
    valid = df.dropna(subset=["hs_var_99"]).copy()
    valid["exception"] = (valid["port_ret"] < -valid["hs_var_99"]).astype(int)

    N = len(valid)
    x = int(valid["exception"].sum())
    p = 1.0 - config.VAR_LEVEL
    p_hat = x / N

    # Kupiec unconditional coverage test
    if x == 0 or x == N:
        lr_uc = np.nan
        p_uc = np.nan
    else:
        ll_null = (N - x) * np.log(1 - p) + x * np.log(p)
        ll_alt = (N - x) * np.log(1 - p_hat) + x * np.log(p_hat)
        lr_uc = -2.0 * (ll_null - ll_alt)
        p_uc = 1.0 - chi2.cdf(lr_uc, df=1)

    # Christoffersen independence test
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
    p_ind = 1.0 - chi2.cdf(lr_ind, df=1) if lr_ind >= 0 else np.nan

    return {
        "N": N,
        "exceptions": x,
        "exception_rate": p_hat,
        "expected_rate": p,
        "kupiec_lr": lr_uc,
        "kupiec_pvalue": p_uc,
        "christoffersen_lr": lr_ind,
        "christoffersen_pvalue": p_ind,
        "valid_df": valid,
    }


def plot_var_es(valid: pd.DataFrame) -> None:
    """Plot portfolio returns, negative VaR threshold, and exception dates."""
    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.plot(valid["Date"], valid["port_ret"] * 100, color="tab:blue",
            linewidth=0.8, label="Portfolio daily return (%)")
    ax.plot(valid["Date"], -valid["hs_var_99"] * 100, color="tab:red",
            linewidth=1.2, label="99% HS VaR threshold (%)")

    exc = valid[valid["exception"] == 1]
    ax.scatter(exc["Date"], exc["port_ret"] * 100, color="black", s=14,
               zorder=3, label=f"Exceptions ({len(exc)})")

    ax.axhline(0.0, color="grey", linewidth=0.6)
    ax.set_title("1-Day 99% Historical Simulation VaR: 60/40 UK Equity-Gilt Portfolio")
    ax.set_xlabel("Date")
    ax.set_ylabel("Return / Loss (%)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()

    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / "task3_var_es.png", dpi=300)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["Date"])
    df = compute_portfolio_returns(df)
    df = compute_hs_var_es(df)

    # Save daily VaR/ES series
    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    out_cols = ["Date", "ftse_ret", "gilt_ret", "port_ret", "hs_var_99", "hs_es_99"]
    df[out_cols].to_csv(config.OUTPUT / "var_es.csv", index=False)

    # Backtest
    res = run_backtests(df)
    valid = res["valid_df"]

    summary = pd.DataFrame({
        "metric": [
            "Portfolio weights",
            "Gilt duration proxy",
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
            "Mean ES 99% (daily)",
        ],
        "value": [
            f"{config.EQ_WEIGHT:.0%} Equity / {config.BOND_WEIGHT:.0%} Gilt",
            config.BOND_DURATION,
            config.ROLLING_WINDOW,
            config.VAR_LEVEL,
            res["N"],
            res["exceptions"],
            round(res["exception_rate"], 5),
            res["expected_rate"],
            round(res["kupiec_lr"], 4) if not np.isnan(res["kupiec_lr"]) else np.nan,
            round(res["kupiec_pvalue"], 4) if not np.isnan(res["kupiec_pvalue"]) else np.nan,
            round(res["christoffersen_lr"], 4),
            round(res["christoffersen_pvalue"], 4) if not np.isnan(res["christoffersen_pvalue"]) else np.nan,
            round(float(valid["hs_es_99"].mean()), 5),
        ],
    })
    summary.to_csv(config.OUTPUT / "backtest_summary.csv", index=False)

    plot_var_es(valid)

    print("=== Task 3: HS VaR & ES Summary ===")
    print(f"Portfolio                 : {config.EQ_WEIGHT:.0%} Equity / {config.BOND_WEIGHT:.0%} Gilt (D={config.BOND_DURATION})")
    print(f"Out-of-sample days (N)    : {res['N']}")
    print(f"VaR exceptions (x)        : {res['exceptions']} ({res['exception_rate']:.2%} vs expected {res['expected_rate']:.2%})")
    print(f"Kupiec POF test           : LR={res['kupiec_lr']:.4f}, p={res['kupiec_pvalue']:.4f}")
    print(f"Christoffersen ind test   : LR={res['christoffersen_lr']:.4f}, p={res['christoffersen_pvalue']:.4f}")
    print(f"Mean ES 99% (daily)       : {valid['hs_es_99'].mean():.5f}")
    print("Saved CSV                 : output/var_es.csv")
    print("Saved Summary             : output/backtest_summary.csv")
    print("Saved Figure              : figures/task3_var_es.png")


if __name__ == "__main__":
    main()