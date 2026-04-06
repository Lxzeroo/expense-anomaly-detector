"""
preprocessor.py
---------------
All data-cleaning, feature-engineering, and encoding logic lives here.
The Preprocessor class is stateful: fit() learns from training data,
transform() applies the same transformations to new data.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


class Preprocessor:
    """
    Handles the full preprocessing pipeline:
      1. Parse & validate raw columns
      2. Engineer time-based and statistical features
      3. Encode categoricals
      4. Scale numeric features
    """

    REQUIRED_COLUMNS = {"date", "category", "amount", "merchant"}

    def __init__(self) -> None:
        self._label_encoders: dict[str, LabelEncoder] = {}
        self._scaler = StandardScaler()
        self._is_fitted = False
        # Feature columns produced by this preprocessor (set after fit)
        self.feature_columns: list[str] = []

    # ── Public interface ───────────────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Learn statistics from df, then return transformed features."""
        df = self._validate_and_clean(df)
        df = self._engineer_features(df)
        df = self._encode_categoricals(df, fit=True)
        feature_df = self._scale_features(df, fit=True)
        self._is_fitted = True
        return feature_df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply already-learned transformations to new data."""
        if not self._is_fitted:
            raise RuntimeError("Preprocessor must be fit before calling transform().")
        df = self._validate_and_clean(df)
        df = self._engineer_features(df)
        df = self._encode_categoricals(df, fit=False)
        return self._scale_features(df, fit=False)

    # ── Step 1: Validate & clean ───────────────────────────────────────────────

    def _validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")

        # Parse dates
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        invalid_dates = df["date"].isna().sum()
        if invalid_dates > 0:
            print(f"[Preprocessor] Warning: {invalid_dates} rows have unparseable dates → dropped.")
            df = df.dropna(subset=["date"])

        # Amount must be positive
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        df = df[df["amount"] > 0].copy()

        # Fill missing categoricals with 'Unknown'
        for col in ["category", "merchant"]:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip()

        df = df.sort_values("date").reset_index(drop=True)
        return df

    # ── Step 2: Feature engineering ───────────────────────────────────────────

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Derived features that help the model distinguish normal vs anomalous:

        time features         → captures day-of-week / month seasonality
        daily_spend           → total spending on a given day (sudden spikes)
        tx_count_per_day      → how many transactions on that day
        category_mean_amount  → each category's historical average
        amount_vs_cat_mean    → how far this tx deviates from its category mean
        rolling_7d_avg        → rolling 7-day average spend (trend baseline)
        amount_z_score_cat    → z-score within the category
        """
        df = df.copy()

        # ── Time features ──
        df["day_of_week"] = df["date"].dt.dayofweek          # 0=Mon … 6=Sun
        df["day_of_month"] = df["date"].dt.day
        df["month"] = df["date"].dt.month
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

        # ── Daily aggregates ──
        daily = (
            df.groupby("date")["amount"]
            .agg(daily_spend="sum", tx_count_per_day="count")
            .reset_index()
        )
        df = df.merge(daily, on="date", how="left")

        # ── Category statistics (computed from this dataset) ──
        cat_stats = (
            df.groupby("category")["amount"]
            .agg(category_mean_amount="mean", category_std_amount="std")
            .reset_index()
        )
        df = df.merge(cat_stats, on="category", how="left")
        df["category_std_amount"] = df["category_std_amount"].fillna(1.0)

        # Deviation from category mean
        df["amount_vs_cat_mean"] = df["amount"] - df["category_mean_amount"]

        # Z-score within category  (higher = more unusual for that category)
        df["amount_z_score_cat"] = (
            (df["amount"] - df["category_mean_amount"]) / df["category_std_amount"]
        ).fillna(0.0)

        # ── Rolling 7-day average spend per day ──
        daily_spend_ts = df.groupby("date")["amount"].sum().reset_index()
        daily_spend_ts.columns = ["date", "daily_spend_sum"]
        daily_spend_ts = daily_spend_ts.sort_values("date")
        daily_spend_ts["rolling_7d_avg"] = (
            daily_spend_ts["daily_spend_sum"]
            .rolling(window=7, min_periods=1)
            .mean()
        )
        df = df.merge(daily_spend_ts[["date", "rolling_7d_avg"]], on="date", how="left")

        # ── Merchant frequency (how often this merchant appears) ──
        merchant_freq = df["merchant"].value_counts().rename("merchant_freq")
        df = df.join(merchant_freq, on="merchant")

        return df

    # ── Step 3: Encode categoricals ───────────────────────────────────────────

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()
        for col in ["category", "merchant"]:
            if fit:
                le = LabelEncoder()
                df[col + "_enc"] = le.fit_transform(df[col])
                self._label_encoders[col] = le
            else:
                le = self._label_encoders[col]
                # Handle unseen labels gracefully
                known = set(le.classes_)
                df[col] = df[col].apply(lambda x: x if x in known else le.classes_[0])
                df[col + "_enc"] = le.transform(df[col])
        return df

    # ── Step 4: Scale ─────────────────────────────────────────────────────────

    def _scale_features(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """Standardise numeric features to zero-mean, unit-variance."""
        numeric_cols = [
            "amount",
            "day_of_week",
            "day_of_month",
            "month",
            "is_weekend",
            "daily_spend",
            "tx_count_per_day",
            "category_mean_amount",
            "amount_vs_cat_mean",
            "amount_z_score_cat",
            "rolling_7d_avg",
            "merchant_freq",
            "category_enc",
            "merchant_enc",
        ]

        # Keep only columns that actually exist in df
        numeric_cols = [c for c in numeric_cols if c in df.columns]
        self.feature_columns = numeric_cols

        feature_df = df[numeric_cols].copy()
        feature_df = feature_df.fillna(0.0)

        if fit:
            scaled = self._scaler.fit_transform(feature_df)
        else:
            scaled = self._scaler.transform(feature_df)

        return pd.DataFrame(scaled, columns=numeric_cols, index=df.index)


# ── Quick smoke-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_generator import generate_dataset

    raw_df = generate_dataset(months=6)
    prep = Preprocessor()
    features = prep.fit_transform(raw_df)
    print("Feature matrix shape:", features.shape)
    print(features.head(3))
