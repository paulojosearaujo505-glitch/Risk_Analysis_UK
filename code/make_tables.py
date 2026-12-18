"""
Create publication-ready summary tables and verify figures for the report.
Outputs: output/summary_stats.csv and output/key_results.csv
"""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config


def build_summary_stats() -> None:
    """Descriptive statistics for the return series built in prepare_data.py."""
    df = pd.read_csv(config.PROCESSED_FILE, parse_dates=["Date"])

    # All series come straight from the processed dataset (nothing is rebuilt here)
    labels = {
        "ftse_ret": "FTSE 100 Log Price Return",
        "gilt_dy": "10y Gilt Yield Change",
        "gilt_ret": "Gilt Return (Carry + Duration + Convexity)",
        "port_ret": "60/40 Portfolio Return (Simple)",
    }

    rows = []
    for col, label in labels.items():
        s = df[col].dropna()
        rows.append({
            "Series": label,
            "N": len(s),
            "Mean": s.mean(),
            "Std Dev": s.std(),
            "Min": s.min(),
            "Median": s.median(),
            "Max": s.max(),
            "Skewness": s.skew(),
            # pandas .kurtosis() returns EXCESS kurtosis (a normal distribution gives 0, not 3)
            "Excess Kurtosis": s.kurtosis(),
        })

    stats_df = pd.DataFrame(rows).round(6)
    config.OUTPUT.mkdir(parents=True, exist_ok=True)
    stats_df.to_csv(config.OUTPUT / "summary_stats.csv", index=False)

    print("=== Descriptive Statistics Table ===")
    print(stats_df.to_string(index=False))


def build_key_results() -> None:
    """Compile key findings from Tasks 1, 2, and 3 into one summary table."""
    rm = pd.read_csv(config.OUTPUT / "riskmetrics_vol.csv", parse_dates=["Date"])
    corr = pd.read_csv(config.OUTPUT / "rolling_corr.csv", parse_dates=["Date"])
    var_es = pd.read_csv(config.OUTPUT / "var_es.csv", parse_dates=["Date"])
    backtest = pd.read_csv(config.OUTPUT / "backtest_summary.csv")
    vol_models = pd.read_csv(config.OUTPUT / "vol_model_comparison.csv")
    var_models = pd.read_csv(config.OUTPUT / "model_comparison.csv").set_index("Model")
    es_bt = pd.read_csv(config.OUTPUT / "es_backtest.csv").set_index("Model")

    # Task 1 metrics (RiskMetrics; burn-in days are NaN and skipped automatically)
    peak_idx = rm["riskmetrics_vol_ann"].idxmax()
    mean_vol = rm["riskmetrics_vol_ann"].mean()
    peak_vol = rm.loc[peak_idx, "riskmetrics_vol_ann"]
    peak_date = rm.loc[peak_idx, "Date"].date()
    gilt_idx = rm["gilt_dy_vol_ann_bp"].idxmax()
    best_vol = vol_models.loc[vol_models["QLIKE"].idxmin(), "Model"]
    fhs = var_models.loc["Filtered HS (1,000d)"]

    # Task 2 metrics (correlation of equity returns with gilt returns)
    valid_corr = corr.dropna(subset=["rolling_corr_252"])
    min_c = valid_corr.loc[valid_corr["rolling_corr_252"].idxmin()]
    max_c = valid_corr.loc[valid_corr["rolling_corr_252"].idxmax()]

    # Task 3 metrics
    bt_dict = dict(zip(backtest["metric"], backtest["value"]))
    mean_es = var_es["hs_es_99"].dropna().mean()

    rows = [
        ("Task 1: RiskMetrics Lambda", config.RISKMETRICS_LAMBDA),
        ("Task 1: Mean Annualised Volatility", f"{mean_vol:.2%}"),
        ("Task 1: Peak Annualised Volatility", f"{peak_vol:.2%} ({peak_date})"),
        ("Task 1: Peak Gilt Yield Volatility", f"{rm.loc[gilt_idx, 'gilt_dy_vol_ann_bp']:.0f} bp ({rm.loc[gilt_idx, 'Date'].date()})"),
        ("Task 1b: Best Volatility Model (QLIKE)", best_vol),
        ("Task 2: Window Length (days)", config.ROLLING_WINDOW),
        ("Task 2: Mean Rolling Correlation", f"{valid_corr['rolling_corr_252'].mean():.4f}"),
        ("Task 2: Min Rolling Correlation (strongest hedge)", f"{min_c['rolling_corr_252']:.4f} ({min_c['Date'].date()})"),
        ("Task 2: Max Rolling Correlation (weakest diversification)", f"{max_c['rolling_corr_252']:.4f} ({max_c['Date'].date()})"),
        ("Task 3: Portfolio Weights", f"{config.EQ_WEIGHT:.0%} Equity / {config.BOND_WEIGHT:.0%} Gilt"),
        ("Task 3: VaR Exceptions / N", f"{bt_dict['VaR exceptions (x)']} / {bt_dict['Out-of-sample days (N)']}"),
        ("Task 3: Exception Rate vs Expected", f"{float(bt_dict['Exception rate']):.2%} vs {float(bt_dict['Expected rate']):.2%}"),
        ("Task 3: Kupiec POF p-value", bt_dict["Kupiec p-value"]),
        ("Task 3: Christoffersen Independence p-value", bt_dict["Christoffersen p-value"]),
        ("Task 3: Conditional Coverage p-value", bt_dict["Conditional coverage p-value"]),
        ("Task 3: Worst 250-day Window (Basel)", f"{bt_dict['Max exceptions in any 250-day window']} ({bt_dict['Basel zone (worst window)']})"),
        ("Task 3: Mean 99% ES (daily)", f"{mean_es:.2%}"),
        ("Task 3b: Filtered HS (1,000d) Exceptions", f"{fhs['Exceptions']} / {fhs['N']}"),
        ("Task 3b: Filtered HS (1,000d) CC p-value", fhs["CC p"]),
        ("Task 3c: 97.5% ES Test p (HS / FHS)", f"{es_bt.loc['HS (252d)', 'ES test p']} / {es_bt.loc['Filtered HS (1,000d)', 'ES test p']}"),
    ]

    key_df = pd.DataFrame(rows, columns=["Metric", "Value"])
    key_df.to_csv(config.OUTPUT / "key_results.csv", index=False)

    print("\n=== Key Results Summary ===")
    print(key_df.to_string(index=False))


def check_figures() -> None:
    """Verify that all required report figures exist and are non-empty."""
    expected = [
        "task1_riskmetrics_vol.png",
        "task2_rolling_corr.png",
        "task3_var_es.png",
        "task3b_model_comparison.png",
    ]
    print("\n=== Figure Verification ===")
    for name in expected:
        path = config.FIGURES / name
        if path.exists() and path.stat().st_size > 0:
            kb = path.stat().st_size / 1024
            print(f"[ok] {name} ({kb:.1f} KB)")
        else:
            print(f"[MISSING] {name}")


def main() -> None:
    build_summary_stats()
    build_key_results()
    check_figures()
    print("\nSaved tables: output/summary_stats.csv, output/key_results.csv")


if __name__ == "__main__":
    main()