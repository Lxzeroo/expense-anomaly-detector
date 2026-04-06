"""
app.py
------
Streamlit web application for the Personal Expense Anomaly Detector.

Run with:
    streamlit run app.py
"""

import io
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from src.data_generator import generate_dataset
from src.preprocessor   import Preprocessor
from src.model          import AnomalyDetector
from src.visualizer     import (
    plot_spending_timeline,
    plot_category_spend,
    plot_score_distribution,
    plot_amount_boxplots,
    plot_monthly_heatmap,
)
from src.utils import (
    validate_uploaded_csv,
    check_budget_alerts,
    generate_weekly_report,
    evaluate_unsupervised,
    evaluate_with_labels,
    print_evaluation,
)


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Expense Anomaly Detector",
    page_icon="🔍",
    layout="wide",
)


# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .metric-box {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
    }
    .anomaly-row { background-color: rgba(231, 76, 60, 0.15) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    data_source = st.radio(
        "Data source",
        ["Generate synthetic data", "Upload my own CSV"],
    )

    contamination = st.slider(
        "Anomaly sensitivity",
        min_value=0.01,
        max_value=0.15,
        value=0.05,
        step=0.01,
        help="Expected fraction of anomalies. Increase to flag more transactions.",
    )

    months = st.slider(
        "Months of history (synthetic)",
        min_value=3,
        max_value=24,
        value=12,
        step=1,
        disabled=(data_source != "Generate synthetic data"),
    )

    run_btn = st.button("▶  Run Detection", type="primary", use_container_width=True)

    st.divider()
    st.caption("Personal Expense Anomaly Detector  •  Built with Isolation Forest")


# ── Helper: run the full pipeline and cache the result ────────────────────────

@st.cache_data(show_spinner=False)
def run_detection(data_bytes: bytes | None, contamination: float, months: int) -> pd.DataFrame:
    """
    Cache-friendly wrapper around the ML pipeline.
    Accepts raw CSV bytes so Streamlit can hash the input.
    """
    if data_bytes is not None:
        raw_df = pd.read_csv(io.BytesIO(data_bytes))
    else:
        raw_df = generate_dataset(months=months)

    raw_df["date"] = pd.to_datetime(raw_df["date"])

    preprocessor   = Preprocessor()
    feature_matrix = preprocessor.fit_transform(raw_df)

    detector = AnomalyDetector(contamination=contamination)
    detector.train(feature_matrix)
    predictions = detector.predict(feature_matrix)

    result_df = raw_df.copy().reset_index(drop=True)
    result_df["anomaly_score"]        = predictions["anomaly_score"].values
    result_df["is_predicted_anomaly"] = predictions["is_predicted_anomaly"].values
    return result_df


# ── Main UI ───────────────────────────────────────────────────────────────────

st.title("🔍 Personal Expense Anomaly Detector")
st.markdown(
    "Upload your transactions or generate synthetic data to detect "
    "unusual spending patterns using **Isolation Forest**."
)

# ── File uploader ─────────────────────────────────────────────────────────────
uploaded_file = None
data_bytes    = None

if data_source == "Upload my own CSV":
    uploaded_file = st.file_uploader(
        "Upload expense CSV  (columns: date, category, amount, merchant)",
        type=["csv"],
    )
    if uploaded_file:
        data_bytes = uploaded_file.read()
        preview_df = pd.read_csv(io.BytesIO(data_bytes))
        valid, msg = validate_uploaded_csv(preview_df)
        if not valid:
            st.error(f"❌ {msg}")
            st.stop()
        st.success(f"✅ File loaded – {len(preview_df)} rows detected.")

        with st.expander("Preview uploaded data"):
            st.dataframe(preview_df.head(20), use_container_width=True)

elif data_source == "Generate synthetic data":
    st.info(
        f"Synthetic dataset: **{months} months** of realistic expenses "
        f"with injected anomalies will be generated."
    )


# ── Run pipeline on button click ──────────────────────────────────────────────
if run_btn:
    if data_source == "Upload my own CSV" and data_bytes is None:
        st.warning("Please upload a CSV file first.")
        st.stop()

    with st.spinner("Running anomaly detection …"):
        result_df = run_detection(data_bytes, contamination, months)

    # ── KPI row ──────────────────────────────────────────────────────────────
    st.divider()
    col1, col2, col3, col4, col5 = st.columns(5)
    n_total      = len(result_df)
    n_anomalies  = int(result_df["is_predicted_anomaly"].sum())
    total_spend  = result_df["amount"].sum()
    anomaly_spend= result_df[result_df["is_predicted_anomaly"] == 1]["amount"].sum()
    flag_rate    = n_anomalies / n_total * 100 if n_total else 0

    col1.metric("Total Transactions", f"{n_total:,}")
    col2.metric("Anomalies Detected",  f"{n_anomalies}",
                delta=f"{flag_rate:.1f}% flagged", delta_color="inverse")
    col3.metric("Total Spend",         f"₹{total_spend:,.0f}")
    col4.metric("Anomalous Spend",     f"₹{anomaly_spend:,.0f}")
    col5.metric("Categories",          result_df["category"].nunique())

    # ── Charts tabs ───────────────────────────────────────────────────────────
    st.divider()
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Timeline", "📊 By Category", "🔔 Score Distribution",
        "📦 Boxplots", "🌡️ Heatmap",
    ])

    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend for Streamlit
    import matplotlib.pyplot as plt

    def _render(plot_fn, *args, **kwargs):
        """Call a visualizer function and render the matplotlib figure in Streamlit."""
        plot_fn(*args, **kwargs)
        st.pyplot(plt.gcf())
        plt.close("all")

    with tab1:
        _render(plot_spending_timeline, result_df)

    with tab2:
        _render(plot_category_spend, result_df)

    with tab3:
        _render(plot_score_distribution, result_df)

    with tab4:
        _render(plot_amount_boxplots, result_df)

    with tab5:
        _render(plot_monthly_heatmap, result_df)

    # ── Anomaly table ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("🚨 Flagged Transactions")

    anomaly_rows = result_df[result_df["is_predicted_anomaly"] == 1].copy()
    anomaly_rows = anomaly_rows.sort_values("anomaly_score")

    cols_to_show = ["date", "category", "amount", "merchant", "anomaly_score"]
    cols_to_show = [c for c in cols_to_show if c in anomaly_rows.columns]

    if anomaly_rows.empty:
        st.success("No anomalies detected with the current sensitivity setting.")
    else:
        st.dataframe(
            anomaly_rows[cols_to_show]
            .style.format({"amount": "₹{:.2f}", "anomaly_score": "{:.4f}"}),
            use_container_width=True,
            height=300,
        )

        # Download button
        csv_buffer = io.StringIO()
        anomaly_rows[cols_to_show].to_csv(csv_buffer, index=False)
        st.download_button(
            label="⬇ Download Anomalies CSV",
            data=csv_buffer.getvalue(),
            file_name="anomalies.csv",
            mime="text/csv",
        )

    # ── Evaluation metrics ────────────────────────────────────────────────────
    st.divider()
    st.subheader("📐 Evaluation Metrics")

    u_metrics = evaluate_unsupervised(result_df)
    s_metrics = evaluate_with_labels(result_df)  # only available for synthetic data

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Unsupervised Evaluation**")
        st.json(u_metrics)

    with col_b:
        if s_metrics:
            st.markdown("**Supervised Evaluation** *(synthetic data only)*")
            st.json(s_metrics)
        else:
            st.info("Ground-truth labels not available for uploaded data.")

    # ── Budget alerts ─────────────────────────────────────────────────────────
    alerts = check_budget_alerts(result_df)
    if alerts:
        st.divider()
        st.subheader("⚠️ Budget Alerts")
        st.dataframe(pd.DataFrame(alerts), use_container_width=True)

    # ── Weekly report ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("📅 Weekly Report")
    report = generate_weekly_report(result_df)
    st.code(report, language="text")

else:
    st.info("👈 Configure settings in the sidebar and click **Run Detection** to start.")
    st.markdown(
        """
        ### How it works
        1. **Data** – Upload your expense CSV or generate realistic synthetic data.
        2. **Preprocessing** – Dates, categories, and amounts are cleaned and feature-engineered
           (rolling averages, category z-scores, daily totals …).
        3. **Isolation Forest** – An unsupervised ML model learns normal spending patterns.
           Transactions that don't fit the pattern receive a low anomaly score.
        4. **Results** – Anomalous transactions are highlighted in charts and a summary table.
        5. **Reports** – Budget alerts and a weekly summary are generated automatically.
        """
    )
