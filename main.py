"""
main.py
-------
Command-line entry point for the Personal Expense Anomaly Detector.

Usage examples
--------------
# Generate synthetic data, train model, detect anomalies, show charts:
    python main.py

# Use your own CSV file:
    python main.py --csv my_expenses.csv

# Change contamination rate (expected anomaly fraction):
    python main.py --contamination 0.03

# Save charts to disk instead of displaying them:
    python main.py --save-charts
"""

import argparse
import os
import sys

import pandas as pd

# Add project root to path so `src` imports work when running from any directory
sys.path.insert(0, os.path.dirname(__file__))

from src.data_generator import generate_dataset
from src.preprocessor   import Preprocessor
from src.model          import AnomalyDetector, ZScoreBaseline
from src.visualizer     import generate_all_charts
from src.utils          import (
    validate_uploaded_csv,
    check_budget_alerts,
    generate_weekly_report,
    print_evaluation,
)


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(
    csv_path: str | None,
    contamination: float,
    save_charts: bool,
    months: int,
) -> None:
    """
    End-to-end pipeline:
      1. Load / generate data
      2. Preprocess
      3. Train Isolation Forest
      4. Predict anomalies
      5. Evaluate
      6. Visualise
      7. Print budget alerts & weekly report
    """

    # ── 1. Data ───────────────────────────────────────────────────────────────
    if csv_path:
        print(f"\n[Pipeline] Loading data from: {csv_path}")
        try:
            raw_df = pd.read_csv(csv_path)
        except FileNotFoundError:
            print(f"[Error] File not found: {csv_path}")
            sys.exit(1)
        except Exception as e:
            print(f"[Error] Could not read CSV: {e}")
            sys.exit(1)

        valid, msg = validate_uploaded_csv(raw_df)
        if not valid:
            print(f"[Error] {msg}")
            sys.exit(1)
        print(f"[Pipeline] Loaded {len(raw_df)} rows.")
    else:
        print(f"\n[Pipeline] No CSV provided – generating {months}-month synthetic dataset …")
        raw_df = generate_dataset(
            months=months,
            output_path="data/expenses.csv",
        )

    raw_df["date"] = pd.to_datetime(raw_df["date"])

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    print("\n[Pipeline] Preprocessing …")
    preprocessor = Preprocessor()
    feature_matrix = preprocessor.fit_transform(raw_df)
    print(f"[Pipeline] Feature matrix: {feature_matrix.shape}")

    # ── 3. Train ──────────────────────────────────────────────────────────────
    print("\n[Pipeline] Training Isolation Forest …")
    detector = AnomalyDetector(contamination=contamination)
    detector.train(feature_matrix)

    # Save model for later use
    detector.save("models/isolation_forest.pkl")

    # ── 4. Predict ────────────────────────────────────────────────────────────
    print("\n[Pipeline] Running anomaly detection …")
    predictions = detector.predict(feature_matrix)

    # Attach predictions back to the original DataFrame
    result_df = raw_df.copy().reset_index(drop=True)
    result_df["anomaly_score"]        = predictions["anomaly_score"].values
    result_df["is_predicted_anomaly"] = predictions["is_predicted_anomaly"].values

    # Save results
    os.makedirs("data", exist_ok=True)
    result_df.to_csv("data/results.csv", index=False)
    print("[Pipeline] Results saved → data/results.csv")

    # ── 5. Z-score baseline comparison ────────────────────────────────────────
    baseline = ZScoreBaseline(threshold=3.0)
    baseline.fit(raw_df)
    z_preds = baseline.predict(raw_df)
    print(f"\n[Baseline] Z-score flagged {z_preds.sum()} transactions as anomalous.")

    # ── 6. Evaluate ───────────────────────────────────────────────────────────
    print_evaluation(result_df)

    # ── 7. Budget alerts ──────────────────────────────────────────────────────
    alerts = check_budget_alerts(result_df)
    if alerts:
        print("──────────────── BUDGET ALERTS ──────────────────────────")
        for a in alerts:
            print(f"  ⚠  {a['category']:15}  Spent ₹{a['actual_₹']:>8,.2f}  "
                  f"Budget ₹{a['budget_₹']:>8,.2f}  (+{a['over_by_%']}%)")
        print()

    # ── 8. Weekly report ──────────────────────────────────────────────────────
    print(generate_weekly_report(result_df))

    # ── 9. Visualise ──────────────────────────────────────────────────────────
    chart_out = "data/charts" if save_charts else None
    print(f"\n[Pipeline] Generating visualisations …")
    generate_all_charts(result_df, output_path=chart_out)

    print("\n[Pipeline] ✓ All done!\n")


# ── CLI argument parsing ──────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Personal Expense Anomaly Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to your expense CSV (date, category, amount, merchant).",
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=0.05,
        help="Expected anomaly fraction 0.01–0.10 (default: 0.05).",
    )
    parser.add_argument(
        "--save-charts",
        action="store_true",
        help="Save charts to data/charts/ instead of displaying them.",
    )
    parser.add_argument(
        "--months",
        type=int,
        default=12,
        help="Months of synthetic history to generate (default: 12).",
    )
    return parser.parse_args()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        csv_path=args.csv,
        contamination=args.contamination,
        save_charts=args.save_charts,
        months=args.months,
    )
