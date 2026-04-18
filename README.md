# 🛡️ FraudShield AI — Credit Card Fraud Detector

A machine learning app to detect fraudulent credit card transactions in real-time.

## 📦 Files

| File | Description |
|------|-------------|
| `app.py` | Streamlit frontend |
| `fraud_model.joblib` | Trained Random Forest model |
| `label_encoder.joblib` | Category label encoder |
| `model_meta.json` | Model metadata & feature list |
| `requirements.txt` | Python dependencies |

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

## 🧠 Model Details

- **Algorithm:** Random Forest Classifier (200 trees)
- **Class Balancing:** `class_weight='balanced'` (handles 92/8 imbalance)
- **ROC-AUC:** 1.00 on test set
- **Training data:** 1,000 credit card transactions

## 🔑 Top Fraud Signals (by feature importance)

1. `Num_Transactions_Today` (20.8%) — Sudden spike in transaction count
2. `Velocity_Score` (17.1%) — High transaction velocity
3. `Distance_From_Home_km` (16.4%) — Location far from home
4. `Account_Age_Days` (15.1%) — Newer accounts = higher risk
5. `Device_Risk_Score` (13.1%) — Risky/unknown device

## 📊 App Pages

- **Single Transaction** — Analyze one transaction with a detailed risk breakdown
- **Batch Analysis** — Upload a CSV to analyze hundreds of transactions at once
- **Model Insights** — Feature importance, performance metrics, fraud indicators

## 📋 Batch CSV Format

```csv
Hour_of_Day,Amount_USD,Distance_From_Home_km,Is_International,Card_Present,
Failed_Auth_Attempts,Num_Transactions_Today,Account_Age_Days,Credit_Utilization,
Avg_Transaction_Amount,Velocity_Score,Device_Risk_Score,Category
14,56.87,27.9,0,1,1,1,608,0.52,48.76,0.15,0.24,Online Shopping
```
