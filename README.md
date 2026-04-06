# 🔍 Personal Expense Anomaly Detector

An unsupervised machine-learning system that learns your normal spending patterns and automatically flags unusual or suspicious transactions — built with Python, Isolation Forest, and Streamlit.

---

## ✨ Features

| Feature | Details |
|---|---|
| ML Model | Isolation Forest (sklearn) |
| Baseline | Per-category Z-score comparison |
| UI | Streamlit web app + CLI |
| Charts | Timeline, boxplots, heatmap, score distribution |
| Reports | Weekly spend summary, budget alerts |
| Data | Synthetic generator + CSV upload |

---

## 🗂️ Project Structure

```
expense_anomaly_detector/
│
├── src/
│   ├── __init__.py           ← Package exports
│   ├── data_generator.py     ← Synthetic dataset generator
│   ├── preprocessor.py       ← Feature engineering & encoding
│   ├── model.py              ← Isolation Forest + Z-score baseline
│   ├── visualizer.py         ← All matplotlib/seaborn charts
│   └── utils.py              ← Evaluation, alerts, weekly report
│
├── data/                     ← Generated CSVs & chart images
├── models/                   ← Saved .pkl model files
│
├── main.py                   ← CLI entry point
├── app.py                    ← Streamlit web app
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/expense-anomaly-detector.git
cd expense-anomaly-detector

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run the CLI (quickest way)

```bash
# Generate synthetic data, detect anomalies, show charts:
python main.py

# Use your own CSV:
python main.py --csv path/to/my_expenses.csv

# Tune sensitivity (0.01 = strict, 0.10 = lenient):
python main.py --contamination 0.03

# Save charts to disk instead of displaying:
python main.py --save-charts

# 18 months of synthetic history:
python main.py --months 18
```

### 3. Launch the Streamlit UI

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## 📁 CSV Format

If uploading your own data, the CSV must have these columns:

| Column | Type | Example |
|---|---|---|
| `date` | YYYY-MM-DD | 2024-03-15 |
| `category` | string | Food |
| `amount` | float | 249.00 |
| `merchant` | string (optional) | Zomato |

---

## 🧠 How the ML Works

### Why Isolation Forest?

Isolation Forest builds an ensemble of random decision trees. The key insight:
> Anomalies are **easier to isolate** than normal points — they require fewer splits to separate from the rest of the data.

Each transaction gets an **anomaly score** (lower = more anomalous). The `contamination` parameter sets the threshold.

### Feature Engineering

The preprocessor derives these features for each transaction:

| Feature | Why it helps |
|---|---|
| `amount_z_score_cat` | How unusual this amount is for its category |
| `rolling_7d_avg` | Trend baseline — sudden spikes stand out |
| `daily_spend` | Total day's spend (burst detection) |
| `tx_count_per_day` | Duplicate/frequency attacks |
| `amount_vs_cat_mean` | Absolute deviation from category norm |
| `merchant_freq` | Rare merchants are more suspicious |
| `day_of_week`, `is_weekend` | Captures spending seasonality |

### Model Comparison

| Model | Pros | Cons |
|---|---|---|
| **Isolation Forest** ✅ | Fast, robust, no Gaussian assumption | Contamination needs tuning |
| One-Class SVM | Good for small datasets | Very slow on >10k rows, hard to tune |
| Z-score | Simple, interpretable | Assumes normal distribution, univariate |

---

## 📊 Sample Output

```
════════════════════════════════════════════════════════
  🚨  DETECTED ANOMALIES
════════════════════════════════════════════════════════
        date    category  amount           merchant  anomaly_score
  2024-01-14    Shopping  5000.00        Apple Store        -0.1832
  2024-02-03        Food   800.00  Catering Services        -0.1544
  2024-03-19   Transport   600.00    Ola Outstation         -0.1421
════════════════════════════════════════════════════════
```

---

## 📈 Evaluation

Since this is **unsupervised** (no labels in real data), evaluation uses:

1. **Anomaly score distribution** — Are flagged transactions clearly separated?
2. **Amount ratio** — Are flagged transactions significantly higher than normal?
3. **Score gap** — Is there a visible gap between normal and anomaly score clusters?
4. **Supervised metrics** (synthetic data only) — Precision, Recall, F1

---

## 🗓️ 2–3 Week Build Plan

| Week | Tasks |
|---|---|
| Week 1 | Setup, data generator, preprocessing, model training |
| Week 2 | Evaluation, all charts, CLI polish |
| Week 3 | Streamlit UI, budget alerts, weekly report, README, GitHub |

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **pandas** – data wrangling
- **numpy** – numerical ops
- **scikit-learn** – Isolation Forest, LabelEncoder, StandardScaler
- **matplotlib + seaborn** – charts
- **Streamlit** – web UI (zero JS required)

All free, open-source, and beginner-friendly.

---

## 📸 Screenshots

| Chart | Description |
|---|---|
| `01_spending_timeline.png` | Daily spend with anomaly overlays |
| `02_category_spend.png` | Spend breakdown by category |
| `03_score_distribution.png` | Normal vs anomaly score histogram |
| `04_amount_boxplots.png` | Amount spread per category |
| `05_monthly_heatmap.png` | Month × category spend heatmap |

---

## 🤝 Contributing

Pull requests welcome. For major changes, open an issue first.

---

## 📄 License

MIT License — free for personal and commercial use.
