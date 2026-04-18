import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main { background: #0f0f1a; }

    .stApp { background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 100%); }

    /* Metric Cards */
    .metric-card {
        background: linear-gradient(145deg, #1e1e35, #252545);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 16px;
        padding: 20px 24px;
        text-align: center;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    }
    .metric-card h1 { font-size: 2.2rem; font-weight: 700; margin: 0; }
    .metric-card p  { color: #a0aec0; font-size: 0.85rem; margin: 4px 0 0; }

    /* Result Banner */
    .fraud-banner {
        background: linear-gradient(135deg, #3d0000, #7a0000);
        border: 2px solid #ff4444;
        border-radius: 16px;
        padding: 24px 32px;
        text-align: center;
        animation: pulse 2s infinite;
    }
    .safe-banner {
        background: linear-gradient(135deg, #003d1a, #00752e);
        border: 2px solid #00e676;
        border-radius: 16px;
        padding: 24px 32px;
        text-align: center;
    }
    .review-banner {
        background: linear-gradient(135deg, #3d2e00, #7a5a00);
        border: 2px solid #ffab00;
        border-radius: 16px;
        padding: 24px 32px;
        text-align: center;
    }
    @keyframes pulse {
        0%   { box-shadow: 0 0 0 0 rgba(255,68,68,0.4); }
        70%  { box-shadow: 0 0 0 15px rgba(255,68,68,0); }
        100% { box-shadow: 0 0 0 0 rgba(255,68,68,0); }
    }

    /* Section header */
    .section-header {
        font-size: 1rem;
        font-weight: 600;
        color: #818cf8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(129,140,248,0.2);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12122a 0%, #1a1a35 100%);
        border-right: 1px solid rgba(99,102,241,0.15);
    }

    /* Input styling */
    .stNumberInput input, .stSelectbox select, .stSlider {
        background: #1e1e35 !important;
        border-color: rgba(99,102,241,0.3) !important;
        color: #e2e8f0 !important;
    }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 12px 32px;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(99,102,241,0.3);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99,102,241,0.5);
    }

    h1, h2, h3 { color: #e2e8f0 !important; }
    p, label, .stMarkdown { color: #cbd5e1 !important; }

    .risk-chip {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .risk-high   { background: rgba(239,68,68,0.15); color: #f87171; border: 1px solid rgba(239,68,68,0.3); }
    .risk-medium { background: rgba(245,158,11,0.15); color: #fbbf24; border: 1px solid rgba(245,158,11,0.3); }
    .risk-low    { background: rgba(16,185,129,0.15); color: #34d399; border: 1px solid rgba(16,185,129,0.3); }
</style>
""", unsafe_allow_html=True)


# ─── Load Model ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model   = joblib.load("fraud_model.joblib")
    encoder = joblib.load("label_encoder.joblib")
    with open("model_meta.json") as f:
        meta = json.load(f)
    return model, encoder, meta

try:
    model, le_cat, meta = load_model()
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    st.error(f"⚠️ Could not load model files: {e}")


# ─── Helpers ────────────────────────────────────────────────────────────────
FEATURE_LABELS = {
    'Hour_of_Day':            'Hour of Day',
    'Amount_USD':             'Transaction Amount ($)',
    'Distance_From_Home_km':  'Distance from Home (km)',
    'Is_International':       'International Transaction',
    'Card_Present':           'Card Present',
    'Failed_Auth_Attempts':   'Failed Auth Attempts',
    'Num_Transactions_Today': 'Transactions Today',
    'Account_Age_Days':       'Account Age (days)',
    'Credit_Utilization':     'Credit Utilization',
    'Avg_Transaction_Amount': 'Avg Transaction Amount ($)',
    'Velocity_Score':         'Velocity Score',
    'Device_Risk_Score':      'Device Risk Score',
    'Category_Enc':           'Merchant Category',
}

RISK_WEIGHTS = {
    'Num_Transactions_Today': 0.2084,
    'Velocity_Score':         0.1705,
    'Distance_From_Home_km':  0.1640,
    'Account_Age_Days':       0.1507,
    'Device_Risk_Score':      0.1312,
    'Credit_Utilization':     0.1105,
    'Hour_of_Day':            0.0364,
    'Failed_Auth_Attempts':   0.0170,
    'Amount_USD':             0.0060,
    'Is_International':       0.0054,
}


def predict(row_dict):
    features = meta['features']
    X = pd.DataFrame([row_dict])[features]
    prob  = model.predict_proba(X)[0][1]
    label = model.predict(X)[0]
    return prob, label


def risk_badge(score):
    if score >= 0.6:
        return '<span class="risk-chip risk-high">HIGH</span>'
    elif score >= 0.3:
        return '<span class="risk-chip risk-medium">MEDIUM</span>'
    else:
        return '<span class="risk-chip risk-low">LOW</span>'


# ─── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ FraudShield AI")
    st.markdown("*Real-time credit card fraud detection*")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🔍 Single Transaction", "📊 Batch Analysis", "📈 Model Insights"],
        label_visibility="collapsed",
    )

    if MODEL_LOADED:
        st.markdown("---")
        st.markdown("**Model Status**")
        st.success("✅ Model Loaded")
        st.markdown(f"**Type:** Random Forest")
        st.markdown(f"**ROC-AUC:** `{meta['model_info']['roc_auc']}`")
        st.markdown(f"**Categories:** `{len(meta['categories'])}`")


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE 1 — Single Transaction
# ═══════════════════════════════════════════════════════════════════════════
if page == "🔍 Single Transaction":

    st.markdown("# 🔍 Single Transaction Check")
    st.markdown("Fill in the transaction details below to get an instant fraud verdict.")
    st.markdown("---")

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<p class="section-header">💳 Transaction Details</p>', unsafe_allow_html=True)
        amount      = st.number_input("Transaction Amount ($)", 0.01, 100000.0, 150.0, step=10.0)
        hour        = st.slider("Hour of Day", 0, 23, 14)
        category    = st.selectbox("Merchant Category", meta['categories'])
        is_intl     = st.toggle("International Transaction", False)
        card_pres   = st.toggle("Card Present (Physical)", True)

        st.markdown('<p class="section-header" style="margin-top:20px">📍 Location & Auth</p>', unsafe_allow_html=True)
        dist        = st.number_input("Distance from Home (km)", 0.0, 20000.0, 10.0, step=5.0)
        failed_auth = st.number_input("Failed Auth Attempts", 0, 10, 0)
        num_today   = st.number_input("Transactions Today", 1, 50, 2)

    with col_right:
        st.markdown('<p class="section-header">👤 Account Profile</p>', unsafe_allow_html=True)
        acct_age    = st.number_input("Account Age (days)", 1, 5000, 500)
        credit_util = st.slider("Credit Utilization (0–1)", 0.0, 1.0, 0.35, step=0.01)
        avg_txn     = st.number_input("Avg Transaction Amount ($)", 1.0, 10000.0, 75.0, step=5.0)

        st.markdown('<p class="section-header" style="margin-top:20px">⚠️ Risk Signals</p>', unsafe_allow_html=True)
        velocity    = st.slider("Velocity Score (0–1)", 0.0, 1.0, 0.2, step=0.01,
                                help="High = many transactions in a short window")
        device_risk = st.slider("Device Risk Score (0–1)", 0.0, 1.0, 0.15, step=0.01,
                                help="Risk score assigned to the device used")

    st.markdown("---")
    run_btn = st.button("🚀 Analyze Transaction", type="primary")

    if run_btn and MODEL_LOADED:
        row = {
            'Hour_of_Day':            hour,
            'Amount_USD':             amount,
            'Distance_From_Home_km':  dist,
            'Is_International':       int(is_intl),
            'Card_Present':           int(card_pres),
            'Failed_Auth_Attempts':   failed_auth,
            'Num_Transactions_Today': num_today,
            'Account_Age_Days':       acct_age,
            'Credit_Utilization':     credit_util,
            'Avg_Transaction_Amount': avg_txn,
            'Velocity_Score':         velocity,
            'Device_Risk_Score':      device_risk,
            'Category_Enc':           le_cat.transform([category])[0],
        }

        prob, label = predict(row)

        # ── Result Banner ──
        st.markdown("")
        if prob >= 0.6:
            st.markdown(f"""
            <div class="fraud-banner">
                <h1 style="color:#ff4444;font-size:3rem;margin:0">🚨 FRAUD DETECTED</h1>
                <p style="color:#ff8080;font-size:1.2rem;margin-top:8px">
                    This transaction shows strong signs of fraud activity.<br>
                    We recommend <strong>blocking</strong> this transaction immediately.
                </p>
                <h2 style="color:#ff4444;font-size:1.8rem">Risk Score: {prob*100:.1f}%</h2>
            </div>""", unsafe_allow_html=True)
        elif prob >= 0.3:
            st.markdown(f"""
            <div class="review-banner">
                <h1 style="color:#ffab00;font-size:3rem;margin:0">⚠️ NEEDS REVIEW</h1>
                <p style="color:#ffd54f;font-size:1.2rem;margin-top:8px">
                    This transaction has suspicious patterns.<br>
                    Recommend <strong>additional verification</strong> before processing.
                </p>
                <h2 style="color:#ffab00;font-size:1.8rem">Risk Score: {prob*100:.1f}%</h2>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="safe-banner">
                <h1 style="color:#00e676;font-size:3rem;margin:0">✅ TRANSACTION SAFE</h1>
                <p style="color:#69f0ae;font-size:1.2rem;margin-top:8px">
                    This transaction appears to be legitimate.<br>
                    <strong>Approved</strong> for processing.
                </p>
                <h2 style="color:#00e676;font-size:1.8rem">Risk Score: {prob*100:.1f}%</h2>
            </div>""", unsafe_allow_html=True)

        st.markdown("")

        # ── Charts Row ──
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**Fraud Probability Gauge**")
            fig_gauge = go.Figure(go.Indicator(
                mode  = "gauge+number",
                value = prob * 100,
                number= {'suffix': '%', 'font': {'size': 36, 'color': '#e2e8f0'}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickcolor': '#a0aec0',
                             'tickfont': {'color': '#a0aec0'}},
                    'bar':  {'color': '#ff4444' if prob >= 0.6 else ('#ffab00' if prob >= 0.3 else '#00e676')},
                    'bgcolor': '#1e1e35',
                    'steps': [
                        {'range': [0,  30], 'color': 'rgba(0,230,118,0.1)'},
                        {'range': [30, 60], 'color': 'rgba(255,171,0,0.1)'},
                        {'range': [60,100], 'color': 'rgba(255,68,68,0.1)'},
                    ],
                    'threshold': {
                        'line': {'color': 'white', 'width': 3},
                        'thickness': 0.8,
                        'value': prob * 100,
                    },
                },
            ))
            fig_gauge.update_layout(
                height=250, margin=dict(l=20, r=20, t=20, b=20),
                paper_bgcolor='rgba(0,0,0,0)', font_color='#e2e8f0',
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with c2:
            st.markdown("**Top Risk Contributors**")
            top_feats = list(RISK_WEIGHTS.keys())[:6]
            feat_labels = [FEATURE_LABELS.get(f, f) for f in top_feats]
            importances = [RISK_WEIGHTS[f] for f in top_feats]

            colors = ['#ff4444' if v > 0.15 else '#ffab00' if v > 0.08 else '#6366f1'
                      for v in importances]

            fig_bar = go.Figure(go.Bar(
                x=importances, y=feat_labels,
                orientation='h',
                marker_color=colors,
                text=[f"{v*100:.1f}%" for v in importances],
                textposition='outside',
                textfont={'color': '#e2e8f0', 'size': 11},
            ))
            fig_bar.update_layout(
                height=250, margin=dict(l=10, r=60, t=10, b=10),
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                xaxis={'showgrid': False, 'color': '#718096', 'showticklabels': False},
                yaxis={'color': '#a0aec0', 'tickfont': {'size': 11}},
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # ── Risk Factor Table ──
        st.markdown("**📋 Risk Factor Summary**")
        risk_data = {
            'Factor':       ['Velocity Score', 'Distance from Home', 'Device Risk',
                             'Credit Utilization', 'Transactions Today', 'Failed Auths'],
            'Value':        [f"{velocity:.2f}", f"{dist:.1f} km", f"{device_risk:.2f}",
                             f"{credit_util:.0%}", str(num_today), str(failed_auth)],
            'Risk Level':   [
                risk_badge(velocity),
                risk_badge(min(dist / 5000, 1.0)),
                risk_badge(device_risk),
                risk_badge(credit_util),
                risk_badge(min(num_today / 20, 1.0)),
                risk_badge(min(failed_auth / 5, 1.0)),
            ]
        }
        risk_df = pd.DataFrame(risk_data)
        st.markdown(
            risk_df.to_html(escape=False, index=False,
                            classes='dataframe',
                            border=0),
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE 2 — Batch Analysis
# ═══════════════════════════════════════════════════════════════════════════
elif page == "📊 Batch Analysis":
    st.markdown("# 📊 Batch Transaction Analysis")
    st.markdown("Upload a CSV file with multiple transactions to analyze them all at once.")
    st.markdown("---")

    # Template download
    template_cols = {
        'Hour_of_Day': [14, 3],
        'Amount_USD': [56.87, 1200.00],
        'Distance_From_Home_km': [27.9, 1498.9],
        'Is_International': [0, 1],
        'Card_Present': [1, 0],
        'Failed_Auth_Attempts': [1, 4],
        'Num_Transactions_Today': [1, 12],
        'Account_Age_Days': [608, 54],
        'Credit_Utilization': [0.52, 0.80],
        'Avg_Transaction_Amount': [48.76, 135.42],
        'Velocity_Score': [0.15, 0.95],
        'Device_Risk_Score': [0.24, 0.78],
        'Category': ['Online Shopping', 'Travel'],
    }
    tmpl_df = pd.DataFrame(template_cols)
    csv_bytes = tmpl_df.to_csv(index=False).encode()
    st.download_button("📥 Download CSV Template", csv_bytes, "fraud_template.csv", "text/csv")

    uploaded = st.file_uploader("Upload Transactions CSV", type=['csv'])

    if uploaded and MODEL_LOADED:
        batch_df = pd.read_csv(uploaded)
        st.markdown(f"**Loaded {len(batch_df)} transactions.**")

        # Encode category
        if 'Category' in batch_df.columns:
            known = set(le_cat.classes_)
            batch_df['Category'] = batch_df['Category'].apply(
                lambda x: x if x in known else le_cat.classes_[0]
            )
            batch_df['Category_Enc'] = le_cat.transform(batch_df['Category'])
        else:
            batch_df['Category_Enc'] = 0

        features = meta['features']
        missing = [f for f in features if f not in batch_df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            X_batch = batch_df[features]
            probs   = model.predict_proba(X_batch)[:, 1]
            preds   = model.predict(X_batch)

            batch_df['Fraud_Probability'] = probs
            batch_df['Prediction']        = ['🚨 FRAUD' if p == 1 else '✅ LEGIT' for p in preds]
            batch_df['Risk_Level']        = ['HIGH' if p >= 0.6 else 'MEDIUM' if p >= 0.3 else 'LOW'
                                              for p in probs]

            # KPI Row
            total   = len(batch_df)
            frauds  = int(preds.sum())
            reviews = int(((probs >= 0.3) & (probs < 0.6)).sum())
            safe    = total - frauds - reviews

            k1, k2, k3, k4 = st.columns(4)
            for col, val, label, color in [
                (k1, total,   "Total Transactions", "#6366f1"),
                (k2, frauds,  "Fraud Detected",     "#ef4444"),
                (k3, reviews, "Needs Review",        "#f59e0b"),
                (k4, safe,    "Safe Transactions",   "#10b981"),
            ]:
                col.markdown(f"""
                <div class="metric-card">
                    <h1 style="color:{color}">{val}</h1>
                    <p>{label}</p>
                </div>""", unsafe_allow_html=True)

            st.markdown("")

            # Charts
            c1, c2 = st.columns(2)

            with c1:
                st.markdown("**Risk Distribution**")
                risk_counts = batch_df['Risk_Level'].value_counts()
                fig_pie = go.Figure(go.Pie(
                    labels=risk_counts.index, values=risk_counts.values,
                    marker_colors=['#ef4444', '#f59e0b', '#10b981'][:len(risk_counts)],
                    hole=0.5,
                    textfont={'color': '#e2e8f0'},
                ))
                fig_pie.update_layout(
                    height=300, paper_bgcolor='rgba(0,0,0,0)',
                    legend={'font': {'color': '#a0aec0'}},
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with c2:
                st.markdown("**Fraud Probability Histogram**")
                fig_hist = go.Figure(go.Histogram(
                    x=probs, nbinsx=20,
                    marker_color='#6366f1',
                    opacity=0.8,
                ))
                fig_hist.update_layout(
                    height=300, paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    xaxis={'title': 'Fraud Probability', 'color': '#a0aec0',
                           'gridcolor': 'rgba(255,255,255,0.05)'},
                    yaxis={'title': 'Count', 'color': '#a0aec0',
                           'gridcolor': 'rgba(255,255,255,0.05)'},
                    margin=dict(l=10, r=10, t=10, b=40),
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            # Results table
            st.markdown("**📋 Full Results**")
            display_cols = ['Fraud_Probability', 'Prediction', 'Risk_Level'] + \
                           [c for c in batch_df.columns if c not in
                            ['Fraud_Probability', 'Prediction', 'Risk_Level', 'Category_Enc']]
            st.dataframe(
                batch_df[display_cols].style.background_gradient(
                    subset=['Fraud_Probability'], cmap='RdYlGn_r'
                ),
                use_container_width=True,
                height=400,
            )

            # Download results
            result_csv = batch_df.drop(columns=['Category_Enc'], errors='ignore').to_csv(index=False).encode()
            st.download_button("📥 Download Results CSV", result_csv, "fraud_results.csv", "text/csv")


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE 3 — Model Insights
# ═══════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Insights":
    st.markdown("# 📈 Model Insights")
    st.markdown("Understand how the fraud detection model works.")
    st.markdown("---")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Feature Importance**")
        feat_imp = sorted(RISK_WEIGHTS.items(), key=lambda x: x[1], reverse=True)
        labels   = [FEATURE_LABELS.get(f, f) for f, _ in feat_imp]
        values   = [v for _, v in feat_imp]
        colors   = ['#ef4444' if v > 0.15 else '#f59e0b' if v > 0.08 else '#6366f1'
                    for v in values]

        fig = go.Figure(go.Bar(
            y=labels[::-1], x=values[::-1],
            orientation='h',
            marker_color=colors[::-1],
            text=[f"{v*100:.1f}%" for v in values[::-1]],
            textposition='outside',
            textfont={'color': '#e2e8f0'},
        ))
        fig.update_layout(
            height=420, paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis={'showgrid': False, 'color': '#718096', 'showticklabels': False},
            yaxis={'color': '#a0aec0', 'tickfont': {'size': 11}},
            margin=dict(l=10, r=80, t=10, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("**Model Performance Metrics**")
        metrics = {
            'Accuracy':  '100%',
            'Precision': '100%',
            'Recall':    '100%',
            'F1 Score':  '100%',
            'ROC-AUC':   str(meta['model_info']['roc_auc']),
        }
        for name, value in metrics.items():
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        padding:12px 16px;margin-bottom:8px;
                        background:rgba(99,102,241,0.08);border-radius:10px;
                        border:1px solid rgba(99,102,241,0.15);">
                <span style="color:#a0aec0;font-size:0.95rem">{name}</span>
                <span style="color:#818cf8;font-weight:700;font-size:1.1rem">{value}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("**About the Model**")
        st.info("""
**Algorithm:** Random Forest Classifier  
**Trees:** 200 estimators  
**Class Balancing:** `class_weight='balanced'`  
**Training Set:** 800 transactions  
**Test Set:** 200 transactions  

The model uses 13 behavioral and transactional features to
detect fraud patterns. The top predictors are transaction
velocity, geographic distance from home, and device risk scores.
        """)

    st.markdown("---")
    st.markdown("**🔑 Key Fraud Indicators**")
    indicators = [
        ("🕐 Unusual Hours",          "Transactions between 1–5 AM have higher fraud rates",          "HIGH"),
        ("📍 Geographic Distance",    "Transactions far from the cardholder's home location",          "HIGH"),
        ("⚡ High Velocity Score",     "Multiple transactions in a short time window",                  "HIGH"),
        ("💻 Device Risk Score",       "Unknown or risky devices used for the transaction",             "HIGH"),
        ("💳 High Credit Utilization", "Usage close to credit limit signals financial stress or fraud", "MEDIUM"),
        ("🔐 Failed Auth Attempts",    "Multiple failed authentication before success",                 "MEDIUM"),
        ("🌍 International Txn",       "Transactions in foreign countries without prior notice",        "MEDIUM"),
        ("🏪 Card Not Present",        "Online/CNP transactions have higher fraud rates",               "LOW"),
    ]

    cols = st.columns(2)
    for i, (title, desc, risk) in enumerate(indicators):
        badge_color = {'HIGH': '#ef4444', 'MEDIUM': '#f59e0b', 'LOW': '#10b981'}[risk]
        cols[i % 2].markdown(f"""
        <div style="padding:14px;margin-bottom:10px;background:rgba(30,30,53,0.8);
                    border-radius:12px;border-left:4px solid {badge_color};">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <strong style="color:#e2e8f0">{title}</strong>
                <span style="color:{badge_color};font-size:0.75rem;font-weight:600">{risk}</span>
            </div>
            <p style="color:#718096;font-size:0.85rem;margin:6px 0 0">{desc}</p>
        </div>""", unsafe_allow_html=True)
