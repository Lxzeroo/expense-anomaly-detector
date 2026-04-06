"""
visualizer.py
-------------
All chart-generation logic in one place.
Fixed for matplotlib compatibility on Streamlit Cloud (Python 3.14).
"""

import os

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="darkgrid", palette="muted")
ANOMALY_COLOR  = "#e74c3c"
NORMAL_COLOR   = "#3498db"
FIGURE_DPI     = 120


def _save_or_show(fig, output_path, filename):
    if output_path:
        os.makedirs(output_path, exist_ok=True)
        full_path = os.path.join(output_path, filename)
        fig.savefig(full_path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Visualizer] Saved → {full_path}")
        plt.close(fig)
    else:
        plt.show()


def plot_spending_timeline(df, output_path=None):
    daily = df.groupby("date")["amount"].sum().reset_index()
    anomaly_days = (
        df[df["is_predicted_anomaly"] == 1]
        .groupby("date")["amount"].sum().reset_index()
    )

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(daily["date"], daily["amount"], color=NORMAL_COLOR, linewidth=1.5, label="Daily Spend")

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


def plot_category_spend(df, output_path=None):
    cat_total   = df.groupby("category")["amount"].sum().sort_values()
    categories  = list(cat_total.index)
    anomaly_df  = df[df["is_predicted_anomaly"] == 1]
    cat_anomaly = anomaly_df.groupby("category")["amount"].sum()

    normal_amounts  = [float(cat_total.get(c, 0)) for c in categories]
    anomaly_amounts = [float(cat_anomaly.get(c, 0)) for c in categories]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(categories, normal_amounts,  color=NORMAL_COLOR,  label="Normal")
    ax.barh(categories, anomaly_amounts, color=ANOMALY_COLOR, label="Anomalous")
    ax.set_title("Total Spend by Category  (red = anomaly portion)", fontsize=14)
    ax.set_xlabel("Total Amount (₹)")
    ax.legend()
    fig.tight_layout()
    _save_or_show(fig, output_path, "02_category_spend.png")


def plot_score_distribution(df, output_path=None):
    if "anomaly_score" not in df.columns:
        print("[Visualizer] anomaly_score column not found; skipping.")
        return

    normal  = df[df["is_predicted_anomaly"] == 0]["anomaly_score"].dropna()
    anomaly = df[df["is_predicted_anomaly"] == 1]["anomaly_score"].dropna()

    fig, ax = plt.subplots(figsize=(10, 4))
    if not normal.empty:
        sns.histplot(normal.values,  kde=True, color=NORMAL_COLOR,  label="Normal",  ax=ax, bins=40)
    if not anomaly.empty:
        sns.histplot(anomaly.values, kde=True, color=ANOMALY_COLOR, label="Anomaly", ax=ax, bins=20)

    ax.set_title("Isolation Forest Score Distribution", fontsize=14)
    ax.set_xlabel("Anomaly Score  (lower = more anomalous)")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    _save_or_show(fig, output_path, "03_score_distribution.png")


def plot_amount_boxplots(df, output_path=None):
    order      = df.groupby("category")["amount"].median().sort_values().index.tolist()
    normal_df  = df[df["is_predicted_anomaly"] == 0].copy()
    anomaly_df = df[df["is_predicted_anomaly"] == 1].copy()

    fig, ax = plt.subplots(figsize=(12, 6))

    if not normal_df.empty:
        sns.boxplot(data=normal_df, x="category", y="amount",
                    order=order, color=NORMAL_COLOR, ax=ax, width=0.5)

    if not anomaly_df.empty:
        valid = anomaly_df[anomaly_df["category"].isin(order)]
        if not valid.empty:
            x_pos = [order.index(c) for c in valid["category"]]
            y_val = list(valid["amount"])
            ax.scatter(x=x_pos, y=y_val, color=ANOMALY_COLOR,
                       marker="D", s=60, zorder=5, label="Anomaly")
            ax.legend()

    ax.set_title("Amount Distribution per Category  (diamonds = anomalies)", fontsize=14)
    ax.set_xlabel("Category")
    ax.set_ylabel("Amount (₹)")
    plt.xticks(rotation=30)
    fig.tight_layout()
    _save_or_show(fig, output_path, "04_amount_boxplots.png")


def plot_monthly_heatmap(df, output_path=None):
    df = df.copy()
    df["month_label"] = df["date"].dt.strftime("%b %Y")

    month_order = (
        df[["date", "month_label"]].drop_duplicates()
        .sort_values("date")["month_label"].unique().tolist()
    )

    pivot = df.pivot_table(
        values="amount", index="month_label", columns="category",
        aggfunc="sum", fill_value=0,
    )

    valid_months = [m for m in month_order if m in pivot.index]
    pivot = pivot.loc[valid_months]

    fig, ax = plt.subplots(figsize=(14, max(4, len(pivot) // 2)))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5, ax=ax)
    ax.set_title("Monthly Spend Heatmap (₹) per Category", fontsize=14)
    ax.set_xlabel("Category")
    ax.set_ylabel("Month")
    fig.tight_layout()
    _save_or_show(fig, output_path, "05_monthly_heatmap.png")


def print_anomaly_summary(df):
    anomalies = df[df["is_predicted_anomaly"] == 1].copy()
    if anomalies.empty:
        print("[Visualizer] No anomalies detected.")
        return
    anomalies = anomalies.sort_values("anomaly_score")
    cols = [c for c in ["date", "category", "amount", "merchant", "anomaly_score"] if c in anomalies.columns]
    print("\n" + "=" * 70)
    print("  DETECTED ANOMALIES")
    print("=" * 70)
    print(anomalies[cols].to_string(index=False))
    print("=" * 70 + "\n")


def generate_all_charts(df, output_path=None):
    plot_spending_timeline(df, output_path)
    plot_category_spend(df, output_path)
    plot_score_distribution(df, output_path)
    plot_amount_boxplots(df, output_path)
    plot_monthly_heatmap(df, output_path)
    print_anomaly_summary(df)
