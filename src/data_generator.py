"""
data_generator.py
-----------------
Generates a realistic synthetic expense dataset for testing and development.
Injects known anomalies so we can visually verify the model later.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os


# ── Seed for reproducibility ──────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)


# ── Spending profiles per category ────────────────────────────────────────────
# (mean_amount, std_dev, monthly_frequency)
CATEGORY_PROFILES = {
    "Food":        (12,  5,  30),
    "Groceries":   (55,  15, 8),
    "Transport":   (20,  8,  20),
    "Shopping":    (80,  30, 6),
    "Entertainment":(35, 12, 5),
    "Healthcare":  (60,  25, 2),
    "Utilities":   (100, 20, 2),
    "Travel":      (200, 80, 1),
}

# Sample merchants per category
MERCHANTS = {
    "Food":         ["McDonald's", "Domino's", "Zomato", "Swiggy", "Subway", "KFC"],
    "Groceries":    ["BigBasket", "DMart", "Reliance Fresh", "Nature's Basket", "Grofers"],
    "Transport":    ["Ola", "Uber", "Rapido", "Metro Card", "IRCTC"],
    "Shopping":     ["Amazon", "Flipkart", "Myntra", "Meesho", "Nykaa", "Ajio"],
    "Entertainment":["Netflix", "Spotify", "BookMyShow", "Steam", "YouTube Premium"],
    "Healthcare":   ["Apollo Pharmacy", "MedPlus", "1mg", "Practo", "Netmeds"],
    "Utilities":    ["BESCOM", "Airtel", "Jio", "BWSSB", "Indane Gas"],
    "Travel":       ["MakeMyTrip", "Goibibo", "Yatra", "Cleartrip", "Air India"],
}


def _generate_normal_transactions(
    start_date: datetime,
    end_date: datetime,
) -> list[dict]:
    """
    Create the bulk of normal (non-anomalous) transactions across 12 months.
    Returns a list of transaction dicts.
    """
    transactions = []
    total_days = (end_date - start_date).days

    for category, (mean, std, monthly_freq) in CATEGORY_PROFILES.items():
        # Total expected transactions over the date range
        n_transactions = int(monthly_freq * (total_days / 30))

        for _ in range(n_transactions):
            # Random date within range
            random_day = random.randint(0, total_days - 1)
            tx_date = start_date + timedelta(days=random_day)

            # Amount: truncated normal (no negatives)
            amount = max(1.0, round(np.random.normal(mean, std), 2))

            transactions.append({
                "date":     tx_date.strftime("%Y-%m-%d"),
                "category": category,
                "amount":   amount,
                "merchant": random.choice(MERCHANTS[category]),
                "is_anomaly": 0,  # ground-truth label (for evaluation only)
            })

    return transactions


def _inject_anomalies(transactions: list[dict], start_date: datetime, end_date: datetime) -> list[dict]:
    """
    Inject 15–20 known anomalous transactions into the dataset.
    Three types:
      1. Amount spike  – normal category, unusually large amount
      2. Rare category – a category that almost never appears (e.g. Travel) spiking
      3. Frequency burst – same merchant charged many times in one day
    """
    anomalies = []
    total_days = (end_date - start_date).days

    # ── Type 1: Amount spikes ────────────────────────────────────────────────
    spike_cases = [
        ("Food",      800,  "Catering Services"),
        ("Shopping",  5000, "Apple Store"),
        ("Transport", 600,  "Ola Outstation"),
        ("Healthcare",900,  "Hospital Bill"),
        ("Groceries", 600,  "Party Supply Store"),
    ]
    for category, amount, merchant in spike_cases:
        random_day = random.randint(0, total_days - 1)
        anomalies.append({
            "date":       (start_date + timedelta(days=random_day)).strftime("%Y-%m-%d"),
            "category":   category,
            "amount":     float(amount),
            "merchant":   merchant,
            "is_anomaly": 1,
        })

    # ── Type 2: Rare high-value travel bursts ────────────────────────────────
    for _ in range(5):
        random_day = random.randint(0, total_days - 1)
        anomalies.append({
            "date":       (start_date + timedelta(days=random_day)).strftime("%Y-%m-%d"),
            "category":   "Travel",
            "amount":     round(np.random.uniform(800, 1500), 2),
            "merchant":   random.choice(MERCHANTS["Travel"]),
            "is_anomaly": 1,
        })

    # ── Type 3: Duplicate/frequency burst (same merchant, same day) ──────────
    burst_date = (start_date + timedelta(days=random.randint(30, total_days - 30))).strftime("%Y-%m-%d")
    for _ in range(6):
        anomalies.append({
            "date":       burst_date,
            "category":   "Shopping",
            "amount":     round(np.random.uniform(200, 400), 2),
            "merchant":   "Amazon",
            "is_anomaly": 1,
        })

    return transactions + anomalies


def generate_dataset(
    months: int = 12,
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Public API: generate a realistic expense DataFrame.

    Parameters
    ----------
    months      : Number of months of history to simulate.
    output_path : If provided, saves the CSV to this path.

    Returns
    -------
    pd.DataFrame with columns [date, category, amount, merchant, is_anomaly]
    """
    end_date   = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
    start_date = end_date - timedelta(days=30 * months)

    transactions = _generate_normal_transactions(start_date, end_date)
    transactions = _inject_anomalies(transactions, start_date, end_date)

    df = pd.DataFrame(transactions)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # We expose is_anomaly only for evaluation; the model never sees it during training
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"[DataGenerator] Dataset saved → {output_path}  ({len(df)} rows)")

    return df


# ── Quick smoke-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = generate_dataset(months=12, output_path="data/expenses.csv")
    print(df.head(10))
    print(f"\nTotal rows    : {len(df)}")
    print(f"Known anomalies: {df['is_anomaly'].sum()}")
