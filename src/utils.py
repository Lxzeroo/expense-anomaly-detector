"""
utils.py
--------
Helper functions for:
  - Evaluation (without ground-truth labels, and with them when available)
  - Budget alerts
  - Weekly spend report
  - CSV validation
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# ── CSV Validation ────────────────────────────────────────────────────────────

def validate_uploaded_csv(df: pd.DataFrame) -> tuple[bool, str]:
    """
    Checks that an uploaded CSV has the minimum required columns and sane data.
    Returns (is_valid: bool, message: str).
    """
    required = {"date", "category", "amount"}
    missing  = required - set(df.columns)
    if missing:
        return False, f"Missing required columns: {missing}. Expected: date, category, amount, merchant."

    if df.empty:
        return False, "The uploaded file contains no data rows."

    if pd.to_numeric(df["amount"], errors="coerce").isna().all():
        return False, "The 'amount' column contains no valid numeric values."

    if "merchant" not in df.columns:
        df["merchant"] = "Unknown"

    return True, "CSV is valid."


# ── Evaluation Metrics ────────────────────────────────────────────────────────

def evaluate_with_labels(df: pd.DataFrame) -> dict:
    """
    If the DataFrame has a ground-truth 'is_anomaly' column (synthetic data),
    compute precision, recall, and F1 for the detector.

    These metrics are ONLY available for synthetic data. In production,
    you evaluate via visual inspection and domain knowledge.
    """
    if "is_anomaly" not in df.columns or "is_predicted_anomaly" not in df.columns:
        return {}

    y_true = df["is_anomaly"].astype(int)
    y_pred = df["is_predicted_anomaly"].astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        "true_positives":  tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives":  tn,
        "precision":       round(precision, 3),
        "recall":          round(recall, 3),
        "f1_score":        round(f1, 3),
    }


def evaluate_unsupervised(df: pd.DataFrame) -> dict:
    """
    Evaluate anomaly quality WITHOUT ground-truth labels.
    Uses statistical heuristics that a data scientist would check visually:
      - What fraction of transactions were flagged?
      - How much higher is the average flagged amount vs normal?
      - Anomaly score separation (gap between score distributions)
    """
    if "is_predicted_anomaly" not in df.columns:
        return {}

    n_total    = len(df)
    n_anomaly  = df["is_predicted_anomaly"].sum()
    flag_rate  = n_anomaly / n_total

    normal_amounts  = df[df["is_predicted_anomaly"] == 0]["amount"]
    anomaly_amounts = df[df["is_predicted_anomaly"] == 1]["amount"]

    amount_ratio = (
        anomaly_amounts.mean() / normal_amounts.mean()
        if normal_amounts.mean() > 0 else 1.0
    )

    score_gap = None
    if "anomaly_score" in df.columns:
        normal_scores  = df[df["is_predicted_anomaly"] == 0]["anomaly_score"]
        anomaly_scores = df[df["is_predicted_anomaly"] == 1]["anomaly_score"]
        score_gap = round(float(normal_scores.mean() - anomaly_scores.mean()), 4)

    return {
        "total_transactions":   n_total,
        "flagged_as_anomaly":   int(n_anomaly),
        "flag_rate_%":          round(flag_rate * 100, 2),
        "avg_normal_amount":    round(float(normal_amounts.mean()), 2),
        "avg_anomaly_amount":   round(float(anomaly_amounts.mean()), 2) if not anomaly_amounts.empty else 0,
        "anomaly_amount_ratio": round(float(amount_ratio), 2),
        "score_gap":            score_gap,
    }


# ── Budget Alerts ─────────────────────────────────────────────────────────────

def check_budget_alerts(
    df: pd.DataFrame,
    budgets: dict[str, float] | None = None,
) -> list[dict]:
    """
    Compare actual monthly spend per category against a budget dictionary.
    Returns a list of alert dicts for categories that exceeded their budget.

    Parameters
    ----------
    df      : DataFrame with 'date', 'category', 'amount' columns.
    budgets : {'Food': 3000, 'Shopping': 5000, …}
              If None, auto-generates sensible budgets as 1.2× the historical mean.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M")

    monthly_cat = df.groupby(["month", "category"])["amount"].sum().reset_index()

    # Auto-budget if not provided
    if budgets is None:
        cat_monthly_mean = monthly_cat.groupby("category")["amount"].mean()
        budgets = {cat: round(mean * 1.2, 2) for cat, mean in cat_monthly_mean.items()}

    alerts = []
    latest_month = monthly_cat["month"].max()
    current = monthly_cat[monthly_cat["month"] == latest_month]

    for _, row in current.iterrows():
        cat    = row["category"]
        actual = row["amount"]
        budget = budgets.get(cat)
        if budget and actual > budget:
            alerts.append({
                "month":      str(row["month"]),
                "category":   cat,
                "actual_₹":   round(actual, 2),
                "budget_₹":   round(budget, 2),
                "over_by_%":  round((actual - budget) / budget * 100, 1),
            })

    return alerts


# ── Weekly Report ─────────────────────────────────────────────────────────────

def generate_weekly_report(df: pd.DataFrame) -> str:
    """
    Produces a plain-text weekly spending summary for the most recent 7 days.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    cutoff = df["date"].max() - timedelta(days=7)
    week_df = df[df["date"] > cutoff]

    if week_df.empty:
        return "No transactions in the last 7 days."

    total          = week_df["amount"].sum()
    by_category    = week_df.groupby("category")["amount"].sum().sort_values(ascending=False)
    n_anomalies    = week_df.get("is_predicted_anomaly", pd.Series(dtype=int)).sum()
    top_merchant   = week_df.groupby("merchant")["amount"].sum().idxmax()

    lines = [
        "=" * 50,
        f"  WEEKLY EXPENSE REPORT",
        f"  Period : {cutoff.strftime('%d %b')} – {df['date'].max().strftime('%d %b %Y')}",
        "=" * 50,
        f"  Total Spent      : ₹{total:,.2f}",
        f"  Transactions     : {len(week_df)}",
        f"  Anomalies Flagged: {n_anomalies}",
        f"  Top Merchant     : {top_merchant}",
        "",
        "  Spend by Category:",
    ]
    for cat, amt in by_category.items():
        lines.append(f"    {cat:<18} ₹{amt:>8,.2f}")

    lines.append("=" * 50)
    return "\n".join(lines)


# ── Print Evaluation ──────────────────────────────────────────────────────────

def print_evaluation(df: pd.DataFrame) -> None:
    """Print both supervised (if available) and unsupervised evaluation."""
    print("\n──────────────── UNSUPERVISED EVALUATION ────────────────")
    u = evaluate_unsupervised(df)
    for k, v in u.items():
        print(f"  {k:<30} {v}")

    s = evaluate_with_labels(df)
    if s:
        print("\n──────────────── SUPERVISED EVALUATION (synthetic data) ─")
        for k, v in s.items():
            print(f"  {k:<30} {v}")
    print()
