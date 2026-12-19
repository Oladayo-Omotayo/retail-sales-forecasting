"""End-to-end analysis: clean UCI Online Retail II, explore, and forecast
weekly revenue with rolling-origin backtesting.

Run from the repository root:
    python src/download_data.py   # once
    python src/analysis.py        # figures/, outputs/, data/processed/
    python src/run_sql.py         # reports/sql_results.md

The first run parses the ~45 MB workbook and caches the flagged transactions
to data/processed/transactions.csv.gz (git-ignored) so later runs are fast.
Use --refresh to force re-parsing the raw workbook.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import XLSX_PATH, download  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
OUTPUTS = ROOT / "outputs"
PROCESSED = ROOT / "data" / "processed"
CACHE = PROCESSED / "transactions.csv.gz"

# Non-merchandise charge codes in the source data (postage, manual entries,
# bank charges, pads). Excluded from "valid sales" so revenue reflects goods.
NON_PRODUCT_CODES = {"POST", "DOT", "M", "PADS", "BANK CHARGES"}

NAVY, TEAL, ORANGE, GREY = "#1f3a5f", "#1b9aaa", "#ef476f", "#8d99ae"
MODEL_COLOURS = {
    "Naive": GREY,
    "Seasonal naive (52w)": "#c9a227",
    "ETS (damped Holt)": TEAL,
    "Gradient boosting (lags)": ORANGE,
}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "svg.fonttype": "none",
        "path.simplify": True,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    }
)
sns.set_theme(style="whitegrid")


def save(fig: plt.Figure, name: str) -> None:
    """Save every figure as both PNG and SVG."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print(f"  figures/{name}.png + .svg")


def gbp_axis(ax: plt.Axes, axis: str = "y") -> None:
    fmt = mticker.FuncFormatter(lambda v, _: f"£{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# --------------------------------------------------------------------------- #
# Load & clean
# --------------------------------------------------------------------------- #
def load_raw() -> pd.DataFrame:
    download()
    # python-calamine parses the 1M-row workbook far faster than openpyxl;
    # fall back gracefully if it is not installed.
    try:
        sheets = pd.read_excel(XLSX_PATH, sheet_name=None, engine="calamine")
    except Exception as exc:  # noqa: BLE001
        print(f"calamine unavailable ({exc}); falling back to openpyxl (slow)")
        sheets = pd.read_excel(XLSX_PATH, sheet_name=None, engine="openpyxl")
    df = pd.concat(sheets.values(), ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Customer ID": "CustomerID"})
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def flag_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Flag every row; a row is a valid sale only if it passes all rules.

    Rules, in order: not a cancellation (invoice id starting with 'C'),
    Quantity > 0, Price > 0, merchandise stock code, description present,
    and not an exact duplicate. Rows with a missing CustomerID are KEPT for
    revenue (they are real sales) and excluded only from customer-level
    analysis. Large wholesale lines are retained (see README) but counted.
    """
    summary: dict = {"raw_rows": int(len(df))}
    df = df.copy()
    df["Revenue"] = df["Quantity"] * df["Price"]
    df["IsCancellation"] = df["Invoice"].str.startswith("C")
    summary["cancellation_rows"] = int(df["IsCancellation"].sum())
    summary["cancellation_invoices"] = int(df.loc[df["IsCancellation"], "Invoice"].nunique())
    summary["total_invoices"] = int(df["Invoice"].nunique())
    summary["missing_customer_rows"] = int(df["CustomerID"].isna().sum())
    summary["missing_description_rows"] = int(df["Description"].isna().sum())
    summary["date_min"] = str(df["InvoiceDate"].min())
    summary["date_max"] = str(df["InvoiceDate"].max())

    keep = ~df["IsCancellation"]
    summary["removed_nonpositive_quantity"] = int((keep & (df["Quantity"] <= 0)).sum())
    keep &= df["Quantity"] > 0
    summary["removed_nonpositive_price"] = int((keep & (df["Price"] <= 0)).sum())
    keep &= df["Price"] > 0
    non_product = df["StockCode"].str.upper().isin(NON_PRODUCT_CODES)
    summary["removed_non_product_codes"] = int((keep & non_product).sum())
    keep &= ~non_product
    summary["removed_missing_description"] = int((keep & df["Description"].isna()).sum())
    keep &= df["Description"].notna()

    df["IsValidSale"] = keep
    dupes = df.duplicated(
        subset=["Invoice", "StockCode", "Description", "Quantity",
                "InvoiceDate", "Price", "CustomerID", "Country"], keep="first"
    )
    summary["removed_exact_duplicates"] = int((df["IsValidSale"] & dupes).sum())
    df.loc[dupes, "IsValidSale"] = False

    clean = df[df["IsValidSale"]]
    summary["clean_rows"] = int(len(clean))
    summary["clean_missing_customer_rows"] = int(clean["CustomerID"].isna().sum())
    summary["clean_invoices"] = int(clean["Invoice"].nunique())
    summary["clean_customers_identified"] = int(clean["CustomerID"].nunique())
    summary["clean_countries"] = int(clean["Country"].nunique())
    summary["clean_total_revenue_gbp"] = round(float(clean["Revenue"].sum()), 2)
    q999 = float(clean["Revenue"].quantile(0.999))
    summary["line_revenue_p99_9_gbp"] = round(q999, 2)
    summary["lines_above_p99_9"] = int((clean["Revenue"] > q999).sum())
    summary["max_line_revenue_gbp"] = round(float(clean["Revenue"].max()), 2)
    summary["max_quantity"] = int(clean["Quantity"].max())
    return df, summary


def load_transactions(refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    if CACHE.exists() and not refresh:
        print(f"Loading cached transactions: {CACHE}")
        df = pd.read_csv(CACHE, parse_dates=["InvoiceDate"],
                         dtype={"Invoice": str, "StockCode": str})
        summary = json.loads((OUTPUTS / "cleaning_summary.json").read_text())
        return df, summary
    print("Parsing raw workbook (first run only)...")
    df, summary = flag_and_clean(load_raw())
    df.to_csv(CACHE, index=False, compression="gzip")
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "cleaning_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return df, summary


# --------------------------------------------------------------------------- #
# Aggregation & EDA figures
# --------------------------------------------------------------------------- #
def weekly_revenue(clean: pd.DataFrame) -> pd.Series:
    """Complete Monday-start weeks only (drop partial first/last weeks)."""
    weekly = (
        clean.set_index("InvoiceDate")["Revenue"]
        .resample("W-MON", label="left", closed="left")
        .sum()
    )
    # Data start Tue 2009-12-01 and end Fri 2011-12-09, so the first and
    # last Monday-start weeks are incomplete and would bias the series.
    weekly = weekly.iloc[1:-1]
    weekly.name = "revenue_gbp"
    return weekly


def eda_figures(clean: pd.DataFrame, weekly: pd.Series, summary: dict) -> None:
    monthly = clean.set_index("InvoiceDate")["Revenue"].resample("ME").sum()
    by_month = weekly.groupby(weekly.index.month).mean()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                     "Friday", "Saturday", "Sunday"]
    by_weekday = (
        clean.groupby(clean["InvoiceDate"].dt.day_name())["Revenue"]
        .sum().reindex(weekday_order).fillna(0)
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    ax = axes[0, 0]
    ax.plot(weekly.index, weekly.values, color=NAVY, lw=1.2, label="Weekly revenue")
    ax.plot(weekly.index, weekly.rolling(4).mean(), color=ORANGE, lw=2,
            label="4-week rolling mean")
    ax.set_title("Weekly revenue (complete Monday-start weeks)")
    ax.legend(frameon=False, fontsize=8)
    gbp_axis(ax)

    ax = axes[0, 1]
    ax.bar(monthly.index, monthly.values, width=22, color=TEAL)
    ax.set_title("Monthly revenue")
    gbp_axis(ax)
    ax.tick_params(axis="x", rotation=30)

    ax = axes[1, 0]
    ax.bar(by_month.index, by_month.values, color=NAVY)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], rotation=30)
    ax.set_title("Seasonality: mean weekly revenue by calendar month")
    gbp_axis(ax)

    ax = axes[1, 1]
    ax.bar(by_weekday.index, by_weekday.values / by_weekday.sum() * 100, color=TEAL)
    ax.set_title("Share of revenue by weekday (%)")
    ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Online Retail II — revenue trend and seasonality", fontsize=14, color=NAVY)
    fig.tight_layout()
    save(fig, "01_trend_and_seasonality")

    # Top countries (excl. UK, which dominates) and top products.
    countries = clean.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
    uk_share = countries.get("United Kingdom", 0) / countries.sum() * 100
    top_countries = countries.drop(labels=["United Kingdom"], errors="ignore").head(10)
    products = (
        clean.groupby("Description")["Revenue"].sum()
        .sort_values(ascending=False).head(10).iloc[::-1]
    )
    summary["uk_revenue_share_pct"] = round(float(uk_share), 1)
    summary["top_country_excl_uk"] = str(top_countries.index[0])
    summary["top_product"] = str(products.index[-1])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.barh(top_countries.index[::-1], top_countries.values[::-1], color=TEAL)
    ax.set_title(f"Top 10 countries by revenue (excl. UK = {uk_share:.1f}% of revenue)")
    gbp_axis(ax, axis="x")
    ax = axes[1]
    ax.barh([p[:38] for p in products.index], products.values, color=NAVY)
    ax.set_title("Top 10 products by revenue")
    gbp_axis(ax, axis="x")
    fig.tight_layout()
    save(fig, "02_top_countries_and_products")

    # Dashboard-style summary.
    fig = plt.figure(figsize=(12, 7))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 2.2], hspace=0.45, wspace=0.35)
    kpis = [
        ("Total revenue", f"£{summary['clean_total_revenue_gbp']:,.0f}"),
        ("Invoices", f"{summary['clean_invoices']:,}"),
        ("Identified customers", f"{summary['clean_customers_identified']:,}"),
        ("Avg weekly revenue", f"£{weekly.mean():,.0f}"),
    ]
    for i, (label, value) in enumerate(kpis):
        ax = fig.add_subplot(grid[0, i])
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=NAVY, edgecolor="none",
                                   transform=ax.transAxes, clip_on=False))
        ax.text(0.5, 0.62, value, ha="center", va="center", color="white",
                fontsize=15, fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.28, label, ha="center", va="center", color="white",
                fontsize=10, transform=ax.transAxes)
    ax = fig.add_subplot(grid[1, :2])
    ax.plot(weekly.index, weekly.values, color=NAVY, lw=1.2)
    ax.fill_between(weekly.index, weekly.values, color=TEAL, alpha=0.25)
    ax.set_title("Weekly revenue")
    gbp_axis(ax)
    ax = fig.add_subplot(grid[1, 2:])
    top5 = countries.head(5)
    other = countries.iloc[5:].sum()
    shares = pd.concat([top5, pd.Series({"Other": other})])
    wedges, _ = ax.pie(
        shares.values,
        colors=[NAVY, TEAL, ORANGE, "#c9a227", GREY, "#d9d9d9"],
        wedgeprops={"width": 0.45},
    )
    ax.legend(wedges,
              [f"{k} — {v / shares.sum() * 100:.1f}%" for k, v in shares.items()],
              loc="center left", bbox_to_anchor=(0.92, 0.5), fontsize=9, frameon=False)
    ax.set_title("Revenue share by country")
    fig.suptitle("Retail sales dashboard — UCI Online Retail II (cleaned)",
                 fontsize=14, color=NAVY)
    save(fig, "03_dashboard_summary")


# --------------------------------------------------------------------------- #
# Forecasting
# --------------------------------------------------------------------------- #
LAGS = [1, 2, 3, 4, 8, 13, 26, 52]


def gb_features(values: list[float], dates: list[pd.Timestamp], i: int) -> list[float]:
    """Features for predicting values[i] from history strictly before i."""
    feats = [values[i - lag] for lag in LAGS]
    feats += [
        float(np.mean(values[i - 4:i])),
        float(np.mean(values[i - 13:i])),
        float(np.mean(values[i - 26:i])),
        float(np.std(values[i - 4:i])),
    ]
    week = dates[i].isocalendar().week
    feats += [np.sin(2 * np.pi * week / 52.18), np.cos(2 * np.pi * week / 52.18), i]
    return feats


def forecast_gb(train: pd.Series, horizon: int) -> np.ndarray:
    values = list(train.values.astype(float))
    dates = list(train.index)
    X = [gb_features(values, dates, i) for i in range(52, len(values))]
    y = values[52:]
    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_depth=3,
        min_samples_leaf=10, random_state=42,
    ).fit(X, y)
    preds = []
    for _ in range(horizon):
        dates.append(dates[-1] + pd.Timedelta(weeks=1))
        pred = float(model.predict([gb_features(values, dates, len(values))])[0])
        pred = max(pred, 0.0)
        preds.append(pred)
        values.append(pred)
    return np.array(preds)


def forecast_all(train: pd.Series, horizon: int) -> dict[str, np.ndarray]:
    y = train.values.astype(float)
    ets = ExponentialSmoothing(
        y, trend="add", damped_trend=True, seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)
    return {
        "Naive": np.repeat(y[-1], horizon),
        "Seasonal naive (52w)": np.array([y[len(y) - 52 + h] for h in range(horizon)]),
        "ETS (damped Holt)": np.maximum(np.asarray(ets.forecast(horizon), dtype=float), 0),
        "Gradient boosting (lags)": forecast_gb(train, horizon),
    }


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    return {
        "MAE_gbp": round(float(np.mean(np.abs(err))), 2),
        "RMSE_gbp": round(float(np.sqrt(np.mean(err**2))), 2),
        "MAPE_pct": round(float(np.mean(np.abs(err / actual)) * 100), 2),
    }


def backtest(weekly: pd.Series, horizon: int = 4, backtest_weeks: int = 32) -> pd.DataFrame:
    """Expanding-window rolling-origin backtest over the final weeks."""
    rows = []
    n = len(weekly)
    for origin in range(n - backtest_weeks, n - horizon + 1, horizon):
        train, test = weekly.iloc[:origin], weekly.iloc[origin:origin + horizon]
        for model, preds in forecast_all(train, horizon).items():
            for date, actual, pred in zip(test.index, test.values, preds):
                rows.append({"origin": train.index[-1], "date": date, "model": model,
                             "actual_gbp": actual, "predicted_gbp": pred})
    return pd.DataFrame(rows)


def forecast_figures(weekly: pd.Series, bt: pd.DataFrame, best: str,
                     final: dict[str, np.ndarray], horizon: int = 12) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    tail = weekly.iloc[-40:]
    axes[0].plot(tail.index, tail.values, color="black", lw=2, label="Actual")
    for model, group in bt.groupby("model"):
        axes[0].plot(group["date"], group["predicted_gbp"], marker="o", ms=3,
                     lw=1.4, color=MODEL_COLOURS[model], label=f"{model} (4w-ahead)")
    axes[0].set_title("Backtest: actual vs 4-week-ahead forecasts (rolling origin)")
    axes[0].legend(frameon=False, fontsize=8, ncol=3)
    gbp_axis(axes[0])
    best_bt = bt[bt["model"] == best]
    axes[1].bar(best_bt["date"], best_bt["actual_gbp"] - best_bt["predicted_gbp"],
                width=5, color=MODEL_COLOURS[best])
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_title(f"Residuals — {best} (actual − predicted)")
    gbp_axis(axes[1])
    fig.tight_layout()
    save(fig, "04_backtest_actual_vs_predicted")

    future_dates = pd.date_range(weekly.index[-1] + pd.Timedelta(weeks=1),
                                 periods=horizon, freq="W-MON")
    rmse = float(np.sqrt(np.mean((best_bt["actual_gbp"] - best_bt["predicted_gbp"]) ** 2)))
    band = 1.28 * rmse * np.sqrt(np.arange(1, horizon + 1) / 4)  # ~80%, widening
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(weekly.index[-52:], weekly.values[-52:], color="black", lw=2, label="Actual")
    ax.plot(future_dates, final[best], color=MODEL_COLOURS[best], lw=2.2,
            marker="o", label=f"Forecast — {best}")
    ax.fill_between(future_dates, np.maximum(final[best] - band, 0), final[best] + band,
                    color=MODEL_COLOURS[best], alpha=0.18,
                    label="Approx. 80% interval (from backtest RMSE)")
    ax.plot(future_dates, final["Naive"], color=GREY, lw=1.4, ls="--", label="Naive")
    ax.axvline(weekly.index[-1], color=GREY, ls=":", lw=1)
    ax.set_title(f"{horizon}-week weekly revenue forecast")
    ax.legend(frameon=False, fontsize=9)
    gbp_axis(ax)
    fig.tight_layout()
    save(fig, "05_final_forecast")


def workflow_figure() -> None:
    """Simple left-to-right workflow diagram for the README."""
    steps = [
        ("1. Download", "UCI Online\nRetail II"),
        ("2. Clean", "remove cancellations,\nduplicates, bad prices"),
        ("3. Summarise", "weekly revenue +\nSQL questions"),
        ("4. Forecast", "4 models tested\non past data"),
        ("5. Decide", "stock, staffing &\ncash-flow planning"),
    ]
    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.axis("off")
    for i, (title, body) in enumerate(steps):
        x = i / len(steps)
        ax.add_patch(plt.Rectangle((x + 0.008, 0.25), 0.165, 0.55,
                                   facecolor=NAVY if i in (0, 4) else TEAL,
                                   edgecolor="none", transform=ax.transAxes,
                                   clip_on=False))
        ax.text(x + 0.09, 0.66, title, ha="center", va="center", color="white",
                fontsize=11, fontweight="bold", transform=ax.transAxes)
        ax.text(x + 0.09, 0.42, body, ha="center", va="center", color="white",
                fontsize=8.5, transform=ax.transAxes)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 0.198, 0.525), xytext=(x + 0.178, 0.525),
                        xycoords=ax.transAxes,
                        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 2})
    ax.set_title("How this project works", fontsize=13, color=NAVY)
    save(fig, "00_workflow")


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true",
                        help="re-parse the raw workbook instead of using the cache")
    args = parser.parse_args()

    df, summary = load_transactions(refresh=args.refresh)
    clean = df[df["IsValidSale"]].copy()
    weekly = weekly_revenue(clean)
    summary["weekly_weeks"] = int(len(weekly))
    summary["weekly_start"] = str(weekly.index.min().date())
    summary["weekly_end"] = str(weekly.index.max().date())
    summary["weekly_mean_gbp"] = round(float(weekly.mean()), 2)
    summary["weekly_median_gbp"] = round(float(weekly.median()), 2)
    summary["weekly_max_gbp"] = round(float(weekly.max()), 2)
    summary["weekly_max_week"] = str(weekly.idxmax().date())
    print(f"Clean rows {len(clean):,} | weekly series {len(weekly)} weeks "
          f"{weekly.index.min().date()} to {weekly.index.max().date()}")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    weekly.rename_axis("week_start").to_csv(PROCESSED / "weekly_revenue.csv")

    print("EDA figures...")
    workflow_figure()
    eda_figures(clean, weekly, summary)

    print("Backtesting (expanding window, 4-week horizon, final 32 weeks)...")
    bt = backtest(weekly)
    bt.to_csv(OUTPUTS / "backtest_predictions.csv", index=False)
    results = {
        model: metrics(g["actual_gbp"].values, g["predicted_gbp"].values)
        for model, g in bt.groupby("model")
    }
    # Keep a stable, readable order.
    results = {m: results[m] for m in MODEL_COLOURS if m in results}
    best = min(results, key=lambda m: results[m]["RMSE_gbp"])
    naive_rmse = results["Naive"]["RMSE_gbp"]
    for model, m in results.items():
        print(f"  {model:28s} MAE £{m['MAE_gbp']:>10,.2f}  "
              f"RMSE £{m['RMSE_gbp']:>10,.2f}  MAPE {m['MAPE_pct']:.2f}%")
    print(f"Best by RMSE: {best}")

    print("Final 12-week forecast...")
    final = forecast_all(weekly, horizon=12)
    future_dates = pd.date_range(weekly.index[-1] + pd.Timedelta(weeks=1),
                                 periods=12, freq="W-MON")
    pd.DataFrame({"week_start": future_dates,
                  **{m: np.round(p, 2) for m, p in final.items()}}).to_csv(
        OUTPUTS / "final_forecast_12w.csv", index=False)
    forecast_figures(weekly, bt, best, final)

    payload = {
        "cleaning": summary,
        "backtest": {
            "design": "expanding window, 4-week horizon, origins every 4 weeks "
                      "over the final 32 complete weeks (8 origins, 32 forecasts/model)",
            "metrics": results,
            "best_model_by_rmse": best,
            "best_rmse_improvement_vs_naive_pct": round(
                (naive_rmse - results[best]["RMSE_gbp"]) / naive_rmse * 100, 2),
        },
        "final_forecast_12w_total_gbp": {
            m: round(float(p.sum()), 2) for m, p in final.items()
        },
    }
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "metrics.json").write_text(json.dumps(payload, indent=2))
    (OUTPUTS / "cleaning_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
