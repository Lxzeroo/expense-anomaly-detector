"""
visualizer.py
-------------
All chart-generation logic in one place.
Each function accepts a DataFrame and saves/shows a figure.
"""

import os

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns


# ── Global style ──────────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
ANOMALY_COLOR  = "#e74c3c"   # red for anomalies
NORMAL_COLOR   = "#3498db"   # blue for normal
FIGURE_DPI     = 120


def _save_or_show(fig: plt.Figure, output_path: str | None, filename: str) -> None:
    """Helper: save figure to disk if output_path given, else display it."""
    if output_path:
        os.makedirs(output_path, exist_ok=True)
        full_path = os.path.join(output_path, filename)
        fig.savefig(full_path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Visualizer] Saved → {full_path}")
        plt.close(fig)
    else:
        plt.show()


# ── Chart 1: Daily Spending Timeline ─────────────────────────────────────────

def plot_spending_timeline(
    df: pd.DataFrame,
    output_path: str | None = None,
) -> None:
    """
    Line chart of total daily spend with anomalous transactions
    overlaid as red scatter points.
    """
    daily = df.groupby("date")["amount"].sum().reset_index()
    anomaly_days = (
        df[df["is_predicted_anomaly"] == 1]
        .groupby("date")["amount"]
        .sum()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(daily["date"], daily["amount"], color=NORMAL_COLOR, linewidth=1.5,
            label="Daily Spend")

    if not anomaly_days.empty:
        ax.scatter(anomaly_days["date"], anomaly_days["amount"],
                   color=ANOMALY_COLOR, s=80, zorder=5, label="Anomaly Day")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.xticks(rotation=45)
    ax.set_title("Daily Spending Timeline  (red = anomaly detected)", fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Amount (₹)")
    ax.legend()
    fig.tight_layout()

    _save_or_show(fig, output_path, "01_spending_timeline.png")


# ── Chart 2: Spending by Category ────────────────────────────────────────────

def plot_category_spend(
    df: pd.DataFrame,
    output_path: str | None = None,
) -> None:
    """
    Horizontal bar chart: total spend per category,
    coloured by normal vs anomaly proportion.
    """
    cat_total   = df.groupby("category")["amount"].sum().sort_values()
    cat_anomaly = df[df["is_predicted_anomaly"] == 1].groupby("category")["amount"].sum()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(cat_total.index, cat_total.values, color=NORMAL_COLOR, label="Normal")
    if not cat_anomaly.empty:
        ax.barh(
            cat_anomaly.index,
            cat_anomaly.reindex(cat_total.index, fill_value=0).values,
            color=ANOMALY_COLOR, label="Anomalous",
        )

    ax.set_title("Total Spend by Category  (red = anomaly portion)", fontsize=14)
    ax.set_xlabel("Total Amount (₹)")
    ax.legend()
    fig.tight_layout()

    _save_or_show(fig, output_path, "02_category_spend.png")


# ── Chart 3: Anomaly Score Distribution ──────────────────────────────────────

def plot_score_distribution(
    df: pd.DataFrame,
    output_path: str | None = None,
) -> None:
    """
    KDE/histogram of anomaly scores.
    The left tail (low scores) contains anomalous transactions.
    """
    if "anomaly_score" not in df.columns:
        print("[Visualizer] anomaly_score column not found; skipping score distribution plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    normal  = df[df["is_predicted_anomaly"] == 0]["anomaly_score"]
    anomaly = df[df["is_predicted_anomaly"] == 1]["anomaly_score"]

    sns.histplot(normal,  kde=True, color=NORMAL_COLOR,  label="Normal",   ax=ax, bins=40)
    sns.histplot(anomaly, kde=True, color=ANOMALY_COLOR, label="Anomaly",  ax=ax, bins=20)

    ax.set_title("Isolation Forest Score Distribution", fontsize=14)
    ax.set_xlabel("Anomaly Score  (lower = more anomalous)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()

    _save_or_show(fig, output_path, "03_score_distribution.png")


# ── Chart 4: Amount Box-plots per Category ───────────────────────────────────

def plot_amount_boxplots(
    df: pd.DataFrame,
    output_path: str | None = None,
) -> None:
    """
    Box-plots of transaction amounts per category.
    Anomalous amounts are overlaid as red diamonds.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    order = df.groupby("category")["amount"].median().sort_values().index.tolist()

    sns.boxplot(
        data=df[df["is_predicted_anomaly"] == 0],
        x="category", y="amount",
        order=order, color=NORMAL_COLOR, ax=ax, width=0.5,
    )
    anomalies = df[df["is_predicted_anomaly"] == 1]
    if not anomalies.empty:
        ax.scatter(
            x=[order.index(c) for c in anomalies["category"] if c in order],
            y=anomalies.loc[anomalies["category"].isin(order), "amount"],
            color=ANOMALY_COLOR, marker="D", s=60, zorder=5, label="Anomaly",
        )

    ax.set_title("Amount Distribution per Category  (diamonds = anomalies)", fontsize=14)
    ax.set_xlabel("Category")
    ax.set_ylabel("Amount (₹)")
    plt.xticks(rotation=30)
    ax.legend()
    fig.tight_layout()

    _save_or_show(fig, output_path, "04_amount_boxplots.png")


# ── Chart 5: Monthly Spend Heatmap ───────────────────────────────────────────

def plot_monthly_heatmap(
    df: pd.DataFrame,
    output_path: str | None = None,
) -> None:
    """
    Pivot heatmap: month × category → total spend.
    Helps spot months with unusually high spending in a category.
    """
    df = df.copy()
    df["month_label"] = df["date"].dt.strftime("%b %Y")
    pivot = df.pivot_table(
        values="amount",
        index="month_label",
        columns="category",
        aggfunc="sum",
        fill_value=0,
    )
    # Sort by chronological order
    pivot = pivot.loc[
        df[["date", "month_label"]].drop_duplicates()
        .sort_values("date")["month_label"]
        .unique()
    ]

    fig, ax = plt.subplots(figsize=(14, max(4, len(pivot) // 2)))
    sns.heatmap(
        pivot, annot=True, fmt=".0f", cmap="YlOrRd",
        linewidths=0.5, ax=ax,
    )
    ax.set_title("Monthly Spend Heatmap (₹) per Category", fontsize=14)
    ax.set_xlabel("Category")
    ax.set_ylabel("Month")
    fig.tight_layout()

    _save_or_show(fig, output_path, "05_monthly_heatmap.png")


# ── Chart 6: Anomaly Summary Table ───────────────────────────────────────────

def print_anomaly_summary(df: pd.DataFrame) -> None:
    """Print a formatted table of all flagged anomalous transactions."""
    anomalies = df[df["is_predicted_anomaly"] == 1].copy()
    if anomalies.empty:
        print("[Visualizer] No anomalies detected.")
        return

    anomalies = anomalies.sort_values("anomaly_score")   # worst first
    cols = ["date", "category", "amount", "merchant", "anomaly_score"]
    cols = [c for c in cols if c in anomalies.columns]

    print("\n" + "=" * 70)
    print("  🚨  DETECTED ANOMALIES")
    print("=" * 70)
    print(anomalies[cols].to_string(index=False))
    print("=" * 70 + "\n")


# ── Generate all charts at once ───────────────────────────────────────────────

def generate_all_charts(df: pd.DataFrame, output_path: str | None = None) -> None:
    """Convenience wrapper: produce every chart in sequence."""
    plot_spending_timeline(df, output_path)
    plot_category_spend(df, output_path)
    plot_score_distribution(df, output_path)
    plot_amount_boxplots(df, output_path)
    plot_monthly_heatmap(df, output_path)
    print_anomaly_summary(df)
