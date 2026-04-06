"""
model.py
--------
Wraps Isolation Forest (primary model) with a clean train / predict API.
Also provides a lightweight Z-score baseline for comparison.

Why Isolation Forest?
  - Works well on tabular data with mixed feature types
  - Does NOT require labeled anomalies for training (unsupervised)
  - Fast, robust, and available in scikit-learn out of the box
  - Outperforms One-Class SVM on high-dimensional tabular data
  - More interpretable than deep-learning alternatives

Why NOT One-Class SVM?
  - Sensitive to hyperparameters (kernel choice, nu, gamma)
  - Slow on datasets > 10 000 rows
  - Harder to tune without domain expertise

Why NOT Z-score alone?
  - Assumes a Gaussian distribution (false for spending data)
  - Cannot capture multi-dimensional patterns
  - We keep it as a BASELINE to compare against
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# ── Isolation Forest Detector ─────────────────────────────────────────────────

class AnomalyDetector:
    """
    Isolation Forest-based anomaly detector.

    Parameters
    ----------
    contamination : float
        Expected proportion of anomalies in the dataset (0.01–0.1).
        Set conservatively; the model is more useful when tuned to your data.
    n_estimators  : int
        Number of isolation trees. 200 is a good default.
    random_state  : int
        For reproducibility.
    """

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 200,
        random_state: int = 42,
    ) -> None:
        self.contamination = contamination
        self._model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,   # use all CPU cores
        )
        self._is_trained = False

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, feature_matrix: pd.DataFrame) -> None:
        """
        Fit the Isolation Forest on the feature matrix.
        The model learns the 'shape' of normal data; anything far from
        that shape gets a low anomaly score.
        """
        print(f"[AnomalyDetector] Training on {feature_matrix.shape[0]} rows, "
              f"{feature_matrix.shape[1]} features …")
        self._model.fit(feature_matrix.values)
        self._is_trained = True
        print("[AnomalyDetector] Training complete.")

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(self, feature_matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Run prediction on transformed features.

        Returns a DataFrame with two new columns:
          - anomaly_score  : raw score from Isolation Forest
                             (more negative = more anomalous)
          - is_predicted_anomaly : 1 if anomaly, 0 if normal
        """
        if not self._is_trained:
            raise RuntimeError("Model must be trained before calling predict().")

        X = feature_matrix.values

        # decision_function returns scores: negative = anomaly
        raw_scores = self._model.decision_function(X)

        # predict returns -1 for anomaly, +1 for normal
        labels = self._model.predict(X)

        result = pd.DataFrame(
            {
                "anomaly_score": raw_scores,
                # Convert sklearn's -1/+1 to 0/1 for readability
                "is_predicted_anomaly": (labels == -1).astype(int),
            },
            index=feature_matrix.index,
        )
        n_anomalies = result["is_predicted_anomaly"].sum()
        print(f"[AnomalyDetector] Detected {n_anomalies} anomalies "
              f"({n_anomalies / len(result) * 100:.1f}% of transactions).")
        return result

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Pickle the trained model to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._model, f)
        print(f"[AnomalyDetector] Model saved → {path}")

    def load(self, path: str) -> None:
        """Load a previously saved model from disk."""
        with open(path, "rb") as f:
            self._model = pickle.load(f)
        self._is_trained = True
        print(f"[AnomalyDetector] Model loaded ← {path}")


# ── Z-score Baseline ──────────────────────────────────────────────────────────

class ZScoreBaseline:
    """
    Simple per-category Z-score baseline.
    Flags a transaction as anomalous if its amount is more than
    `threshold` standard deviations from its category mean.

    Used for comparison and visual benchmarking only.
    """

    def __init__(self, threshold: float = 3.0) -> None:
        self.threshold = threshold
        self._cat_stats: pd.DataFrame | None = None

    def fit(self, df: pd.DataFrame) -> None:
        """Learn mean and std per category."""
        self._cat_stats = (
            df.groupby("category")["amount"]
            .agg(mean="mean", std="std")
            .fillna({"std": 1.0})
            .reset_index()
        )

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Returns a boolean Series: True = anomaly."""
        if self._cat_stats is None:
            raise RuntimeError("ZScoreBaseline must be fit before predict().")
        merged = df.merge(self._cat_stats, on="category", how="left")
        z = (merged["amount"] - merged["mean"]) / merged["std"].fillna(1.0)
        return (z.abs() > self.threshold).rename("zscore_anomaly")


# ── Quick smoke-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")

    from src.data_generator import generate_dataset
    from src.preprocessor import Preprocessor

    raw_df = generate_dataset(months=12)
    prep = Preprocessor()
    features = prep.fit_transform(raw_df)

    detector = AnomalyDetector(contamination=0.05)
    detector.train(features)
    preds = detector.predict(features)

    raw_df["anomaly_score"]          = preds["anomaly_score"].values
    raw_df["is_predicted_anomaly"]   = preds["is_predicted_anomaly"].values

    # Compare with ground truth
    true_anomalies      = raw_df["is_anomaly"].sum()
    detected_anomalies  = raw_df["is_predicted_anomaly"].sum()
    overlap = (raw_df["is_anomaly"] & raw_df["is_predicted_anomaly"]).sum()

    print(f"\nTrue anomalies injected : {true_anomalies}")
    print(f"Predicted anomalies     : {detected_anomalies}")
    print(f"Correctly flagged       : {overlap}")
