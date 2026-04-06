"""
visualizer.py  — Python 3.14 / matplotlib compatible version
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

sns.set_theme(style="darkgrid", palette="muted")
ANOMALY_COLOR = "#e74c3c"
NORMAL_COLOR  = "#3498db"
FIGURE_DPI    = 120


def _save_or_show(fig, output_path, filename):
    if output_path:
        os.makedirs(output_path, exist_ok=True)
        full_path = os.path.join(output_path, filename)
        fig.savefig(full_path, dpi=FIGURE_DPI, bbox_inches="tight")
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
    ax.plot(list(daily["date"]), list(daily["amount"]),
            color=NORMAL_COLOR, linewidth=1.5, label="Daily Spend")
    if not anomaly_days.empty:
        ax.scatter(list(anomaly_days["date"]), list(anomaly_days["amount"]),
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

    normal_amounts  = np.array([float(cat_total.get(c, 0)) for c in categories])
    anomaly_amounts = np.array([float(cat_anomaly.get(c, 0)) for c in categories])
    y_pos = np.arange(len(categories))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(y_pos, normal_amounts,  color=NORMAL_COLOR,  label="Normal",    align="center")
    ax.barh(y_pos, anomaly_amounts, color=ANOMALY_COLOR, label="Anomalous", align="center")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(categories)
    ax.set_title("Total Spend by Category  (red = anomaly portion)", fontsize=14)
    ax.set_xlabel("Total Amount (₹)")
    ax.legend()
    fig.tight_layout()
    _save_or_show(fig, output_path, "02_category_spend.png")


def plot_score_distribution(df, output_path=None):
    if "anomaly_score" not in df.columns:
        return
    normal  = df[df["is_predicted_anomaly"] == 0]["anomaly_score"].dropna()
    anomaly = df[df["is_predicted_anomaly"] == 1]["anomaly_score"].dropna()
    fig, ax = plt.subplots(figsize=(10, 4))
    if len(normal) > 0:
        ax.hist(normal.values,  bins=40, color=NORMAL_COLOR,
                alpha=0.7, label="Normal",  density=True)
    if len(anomaly) > 0:
        ax.hist(anomaly.values, bins=20, color=ANOMALY_COLOR,
                alpha=0.7, label="Anomaly", density=True)
    ax.set_title("Isolation Forest Score Distribution", fontsize=14)
    ax.set_xlabel("Anomaly Score  (lower = more anomalous)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    _save_or_show(fig, output_path, "03_score_distribution.png")


def plot_amount_boxplots(df, output_path=None):
    order      = df.groupby("category")["amount"].median().sort_values().index.tolist()
    normal_df  = df[df["is_predicted_anomaly"] == 0].copy()
    anomaly_df = df[df["is_predicted_anomaly"] == 1].copy()

    fig, ax = plt.subplots(figsize=(12, 6))

    # Build box data manually as list of arrays
    box_data = [normal_df[normal_df["category"] == c]["amount"].values for c in order]
    box_data = [d if len(d) > 0 else np.array([0]) for d in box_data]

    ax.boxplot(box_data, patch_artist=True,
               boxprops=dict(facecolor=NORMAL_COLOR, alpha=0.6),
               medianprops=dict(color="white", linewidth=2))
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=30)

    if not anomaly_df.empty:
        valid = anomaly_df[anomaly_df["category"].isin(order)]
        if not valid.empty:
            x_pos = [order.index(c) + 1 for c in valid["category"]]
            y_val = list(valid["amount"])
            ax.scatter(x=x_pos, y=y_val, color=ANOMALY_COLOR,
                       marker="D", s=60, zorder=5, label="Anomaly")
            ax.legend()

    ax.set_title("Amount Distribution per Category  (diamonds = anomalies)", fontsize=14)
    ax.set_xlabel("Category")
    ax.set_ylabel("Amount (₹)")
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
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd",
                linewidths=0.5, ax=ax)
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
    cols = [c for c in ["date","category","amount","merchant","anomaly_score"] if c in anomalies.columns]
    print("\n" + "="*70)
    print("  DETECTED ANOMALIES")
    print("="*70)
    print(anomalies[cols].to_string(index=False))
    print("="*70 + "\n")


def generate_all_charts(df, output_path=None):
    plot_spending_timeline(df, output_path)
    plot_category_spend(df, output_path)
    plot_score_distribution(df, output_path)
    plot_amount_boxplots(df, output_path)
    plot_monthly_heatmap(df, output_path)
    print_anomaly_summary(df)
