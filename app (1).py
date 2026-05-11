import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Credit Risk Analyzer", page_icon="🏦", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');
:root{--bg:#0d1117;--surface:#161b22;--surface2:#1c2128;--border:#30363d;--text:#e6edf3;--muted:#7d8590;--low:#3fb950;--med:#d29922;--high:#f85149;--accent:#388bfd;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background-color:var(--bg);color:var(--text);}
.stApp{background-color:var(--bg);}
.hero{text-align:center;padding:2.5rem 0 1.5rem;border-bottom:1px solid var(--border);margin-bottom:2rem;}
.hero h1{font-family:'DM Serif Display',serif;font-size:2.8rem;letter-spacing:-.5px;margin:0;background:linear-gradient(135deg,#e6edf3 30%,#388bfd);-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.hero p{color:var(--muted);font-size:1rem;margin-top:.4rem;font-weight:300;}
.section-label{font-size:.7rem;font-weight:600;letter-spacing:2px;text-transform:uppercase;color:var(--muted);margin-bottom:.8rem;padding-bottom:.4rem;border-bottom:1px solid var(--border);}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.4rem 1.6rem;margin-bottom:1rem;}
.badge-low{display:inline-block;background:rgba(63,185,80,.15);border:1px solid var(--low);color:var(--low);border-radius:999px;padding:.25rem .9rem;font-weight:600;font-size:.85rem;}
.badge-med{display:inline-block;background:rgba(210,153,34,.15);border:1px solid var(--med);color:var(--med);border-radius:999px;padding:.25rem .9rem;font-weight:600;font-size:.85rem;}
.badge-high{display:inline-block;background:rgba(248,81,73,.15);border:1px solid var(--high);color:var(--high);border-radius:999px;padding:.25rem .9rem;font-weight:600;font-size:.85rem;}
.result-label{font-family:'DM Serif Display',serif;font-size:3.2rem;line-height:1;}
.result-low{color:var(--low);}.result-med{color:var(--med);}.result-high{color:var(--high);}
.prob-bar-wrap{margin-bottom:.6rem;}.prob-label{font-size:.8rem;color:var(--muted);margin-bottom:2px;display:flex;justify-content:space-between;}
.prob-bar-bg{background:var(--surface2);border-radius:4px;height:8px;overflow:hidden;}
.prob-bar-fill-low{background:var(--low);height:8px;border-radius:4px;}
.prob-bar-fill-med{background:var(--med);height:8px;border-radius:4px;}
.prob-bar-fill-high{background:var(--high);height:8px;border-radius:4px;}
.metric-row{display:flex;gap:.8rem;margin-bottom:1rem;flex-wrap:wrap;}
.metric-tile{flex:1;min-width:90px;background:var(--surface2);border:1px solid var(--border);border-radius:8px;padding:.8rem 1rem;text-align:center;}
.metric-tile .val{font-size:1.4rem;font-weight:600;}.metric-tile .lbl{font-size:.7rem;color:var(--muted);text-transform:uppercase;letter-spacing:1px;}
label{color:var(--text) !important;font-weight:500;}
.stButton>button{background:var(--accent) !important;color:#fff !important;border:none !important;border-radius:8px !important;padding:.6rem 2rem !important;font-size:1rem !important;font-weight:600 !important;width:100%;}
.stButton>button:hover{opacity:.85 !important;}
#MainMenu,footer,header{visibility:hidden;}.block-container{padding-top:0 !important;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    bundle_path = os.path.join(os.path.dirname(__file__), 'model_bundle.pkl')
    with open(bundle_path, 'rb') as f:
        bundle = pickle.load(f)
    return bundle['model'], bundle['scaler'], bundle['feature_cols'], bundle['cols_to_scale']

model, scaler, feature_cols, cols_to_scale = load_model()

def predict_risk(inputs):
    row = {col: 0 for col in feature_cols}
    row['Age']                   = inputs['age']
    row['Income']                = inputs['income']
    row['Credit Score']          = inputs['credit_score']
    row['Loan Amount']           = inputs['loan_amount']
    row['Years at Current Job']  = inputs['years_job']
    row['Debt-to-Income Ratio']  = inputs['dti']
    row['Assets Value']          = inputs['assets']
    row['Number of Dependents']  = inputs['dependents']
    row['Previous Defaults']     = inputs['prev_defaults']
    row['Marital Status Change'] = inputs['marital_change']
    for prefix, val in [('Gender', inputs['gender']), ('Loan Purpose', inputs['loan_purpose']), ('Payment History', inputs['payment_history'])]:
        key = f"{prefix}_{val}"
        if key in row:
            row[key] = 1
    df_row = pd.DataFrame([row])[feature_cols].copy()
    df_row[cols_to_scale] = scaler.transform(df_row[cols_to_scale])
    proba = model.predict_proba(df_row)[0]
    return int(np.argmax(proba)), proba

st.markdown('<div class="hero"><h1>Credit Risk Analyzer</h1><p>AI-powered financial risk assessment · Enter client profile to predict risk rating</p></div>', unsafe_allow_html=True)

left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown('<div class="section-label">Personal Information</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: age = st.number_input("Age", 18, 80, 35)
    with c2: dependents = st.number_input("Dependents", 0, 10, 1)
    with c3: marital_change = st.number_input("Marital Changes", 0, 6, 0)
    with c4: gender = st.selectbox("Gender", ["Male", "Female", "Non-binary"])

    st.markdown('<div class="section-label" style="margin-top:1.5rem;">Financial Profile</div>', unsafe_allow_html=True)
    c5, c6 = st.columns(2)
    with c5: income = st.number_input("Annual Income", 0, 5_000_000, 60_000, step=1000)
    with c6: assets = st.number_input("Total Assets Value", 0, 10_000_000, 150_000, step=5000)
    c7, c8 = st.columns(2)
    with c7: credit_score = st.slider("Credit Score", 300, 850, 680)
    with c8: dti = st.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.30, step=0.01, format="%.2f")
    c9, c10 = st.columns(2)
    with c9: years_job = st.number_input("Years at Current Job", 0, 45, 5)
    with c10: prev_defaults = st.number_input("Previous Defaults", 0, 10, 0)

    st.markdown('<div class="section-label" style="margin-top:1.5rem;">Loan Details</div>', unsafe_allow_html=True)
    c11, c12, c13 = st.columns(3)
    with c11: loan_amount = st.number_input("Loan Amount", 1000, 2_000_000, 50_000, step=1000)
    with c12: loan_purpose = st.selectbox("Loan Purpose", ["Home", "Auto", "Personal", "Business"])
    with c13: payment_history = st.selectbox("Payment History", ["Excellent", "Good", "Fair", "Poor"])

    st.markdown("<br>", unsafe_allow_html=True)
    analyze = st.button("🔍  Analyze Risk", use_container_width=True)

with right:
    st.markdown('<div class="section-label">Risk Assessment</div>', unsafe_allow_html=True)
    if analyze or "last_pred" in st.session_state:
        inputs = dict(age=age, income=income, credit_score=credit_score, loan_amount=loan_amount,
                      years_job=years_job, dti=dti, assets=assets, dependents=dependents,
                      prev_defaults=prev_defaults, marital_change=marital_change,
                      gender=gender, loan_purpose=loan_purpose, payment_history=payment_history)
        if analyze:
            pred, proba = predict_risk(inputs)
            st.session_state["last_pred"] = (pred, proba.tolist())
        else:
            pred, proba = st.session_state["last_pred"]
            proba = np.array(proba)

        labels = {0:"Low", 1:"Medium", 2:"High"}
        colors = {0:"low",  1:"med",   2:"high"}
        icons  = {0:"✅",   1:"⚠️",    2:"🚨"}
        advice = {
            0:"This client presents a <b>low financial risk</b>. Loan approval is generally recommended with standard terms.",
            1:"This client presents a <b>moderate risk</b>. Consider additional documentation and possibly adjusted interest rates.",
            2:"This client presents a <b>high risk</b>. Careful review required. Consider collateral requirements or loan denial."
        }
        rating, cls = labels[pred], colors[pred]

        st.markdown(f'<div class="card" style="text-align:center;padding:2rem 1.6rem;"><div style="margin-bottom:.6rem;"><span class="badge-{cls}">{icons[pred]} {rating} Risk</span></div><div class="result-label result-{cls}">{rating}</div><div style="color:var(--muted);font-size:.85rem;margin-top:.5rem;">Risk Rating</div></div>', unsafe_allow_html=True)

        st.markdown('<div class="card"><b>Probability Distribution</b>', unsafe_allow_html=True)
        for i, (lbl, col) in enumerate(zip(["Low","Medium","High"],["low","med","high"])):
            pct = proba[i]*100
            st.markdown(f'<div class="prob-bar-wrap"><div class="prob-label"><span>{lbl}</span><span>{pct:.1f}%</span></div><div class="prob-bar-bg"><div class="prob-bar-fill-{col}" style="width:{pct}%"></div></div></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        ltv = loan_amount/(assets+1)*100
        st.markdown(f'<div class="metric-row"><div class="metric-tile"><div class="val">{credit_score}</div><div class="lbl">Credit Score</div></div><div class="metric-tile"><div class="val">{dti:.0%}</div><div class="lbl">DTI Ratio</div></div><div class="metric-tile"><div class="val">{prev_defaults}</div><div class="lbl">Defaults</div></div><div class="metric-tile"><div class="val">{ltv:.0f}%</div><div class="lbl">LTV Ratio</div></div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="card"><div class="section-label">Recommendation</div>{advice[pred]}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="card" style="text-align:center;padding:3rem 1.6rem;color:var(--muted);"><div style="font-size:2.5rem;margin-bottom:.8rem;">🏦</div><div style="font-weight:500;">Fill in the client profile</div><div style="font-size:.85rem;margin-top:.4rem;">and click <b>Analyze Risk</b> to see results</div></div>', unsafe_allow_html=True)
        st.markdown('<div class="card" style="color:var(--muted);font-size:.85rem;"><b style="color:var(--text);">About this model</b><br><br>Powered by your <b>trained Random Forest Classifier</b> loaded directly from <code>model_bundle.pkl</code>.<br><br>Features: Age · Income · Credit Score · Loan Amount · Years at Job · DTI Ratio · Assets · Dependents · Previous Defaults · Marital Changes · Gender · Loan Purpose · Payment History</div>', unsafe_allow_html=True)
