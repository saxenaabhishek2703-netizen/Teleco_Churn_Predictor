"""Telco Customer Churn Prediction - Streamlit app.
Run with:  streamlit run app.py
Needs model.pkl and scaler.pkl (created by capstone_model.ipynb) and the assets/ folder.
Optional: the Telco churn CSV anywhere in the repo enables the Insights tab charts.
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
plt.rcParams.update({"text.color": "#F3E8FF", "axes.labelcolor": "#F3E8FF", "xtick.color": "#CDB4F6",
                     "ytick.color": "#CDB4F6", "axes.edgecolor": "#7C5CC4", "figure.facecolor": "none",
                     "axes.facecolor": "none", "savefig.transparent": True})
PURPLE, LILAC = "#A855F7", "#E9D5FF"
# Purple dark theme, set in code so no .streamlit/config.toml file is needed
for _k, _v in {"base": "dark", "primaryColor": "#A855F7", "backgroundColor": "#1B1033",
               "secondaryBackgroundColor": "#2A1A4D", "textColor": "#F3E8FF"}.items():
    st._config.set_option(f"theme.{_k}", _v)

st.set_page_config(page_title="Telco Churn Predictor", page_icon=str(BASE / "assets/logo.png"), layout="wide")

st.markdown("""
<style>
.stApp {background:#1B1033; color:#F3E8FF;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {background:#2A1A4D;}
.stApp p, .stApp label, .stApp span, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stWidgetLabel"] * {color:#F3E8FF;}
[data-testid="stCaptionContainer"] * {color:#CDB4F6 !important;}
.stApp a {color:#C4B5FD;}
[data-testid="stForm"] {background:#241545; border:1px solid #5B3A9B; border-radius:14px;}
div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"],
.stNumberInput input {background:#1B1033 !important; border-color:#5B3A9B !important; color:#F3E8FF !important;}
div[data-baseweb="select"] * {color:#F3E8FF !important;}
button[data-baseweb="tab"] {color:#CDB4F6 !important;}
button[data-baseweb="tab"][aria-selected="true"] {color:#E9D5FF !important;}
div[data-baseweb="tab-highlight"] {background:#A855F7 !important;}
div[data-baseweb="tab-border"] {background:#3B2478 !important;}
.stAlert {background:#2F1D57; color:#F3E8FF; border:1px solid #5B3A9B;}
.stSlider [data-baseweb="slider"] div[role="slider"] {background:#A855F7 !important;}
.stButton>button, .stFormSubmitButton>button {background:#A855F7; color:#fff; border:none;}
.stButton>button:hover, .stFormSubmitButton>button:hover {background:#9333EA; color:#fff;}
.block-container {padding-top: 1.2rem;}
div[data-testid="stMetric"] {background:#2F1D57; border:1px solid #5B3A9B; border-radius:14px; padding:14px 18px;}
div[data-testid="stMetric"] * {color:#F3E8FF !important;}
div[data-testid="stMetricLabel"] * {color:#CDB4F6 !important;}
.card {border-radius:14px; padding:16px 20px; margin-top:8px; color:#F3E8FF;}
.card.high {background:#4C1D95; border-left:6px solid #E9D5FF;}
.card.mid  {background:#3B2478; border-left:6px solid #A78BFA;}
.card.low  {background:#2E2060; border-left:6px solid #7C3AED;}
.stButton>button, .stFormSubmitButton>button {width:100%; border-radius:10px; font-weight:600; padding:.6rem 0;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model, scaler = joblib.load(BASE / "model.pkl"), joblib.load(BASE / "scaler.pkl")
    return model, scaler, list(scaler.feature_names_in_)  # training columns, in order


@st.cache_data
def load_data():
    # find the CSV anywhere in the repo (any folder, any capitalisation, e.g. "telco-customer-churn.csv")
    found = [f for f in sorted(BASE.rglob("*.csv")) if "telco" in f.name.lower()]
    if not found:
        found = sorted(BASE.rglob("*.csv"))
    if not found:
        return None
    d = pd.read_csv(found[0])
    if "Churn" not in d.columns or "TotalCharges" not in d.columns:
        return None
    d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce").fillna(0)
    d["ChurnFlag"] = (d["Churn"] == "Yes").astype(int)
    return d


def gauge(prob, threshold):
    fig, ax = plt.subplots(figsize=(5, 3.2), subplot_kw={"projection": "polar"})
    fig.patch.set_alpha(0); ax.set_facecolor("none")
    for lo, hi, c in [(0, .3, "#C4B5FD"), (.3, .6, "#8B5CF6"), (.6, 1, "#5B21B6")]:
        ax.barh(1, np.pi * (hi - lo), left=np.pi - np.pi * hi, height=.45, color=c, alpha=.9)
    ang = np.pi - np.pi * prob
    ax.annotate("", xy=(ang, .95), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=3, color="#F3E8FF"))
    ax.plot([np.pi - np.pi * threshold] * 2, [.75, 1.25], color="#F3E8FF", lw=1.5, ls="--")
    ax.set_ylim(0, 1.3); ax.set_axis_off(); ax.set_thetamin(0); ax.set_thetamax(180)
    fig.text(0.5, 0.12, f"{prob:.0%}", ha="center", va="center", fontsize=28, fontweight="bold", color="#F3E8FF")
    fig.subplots_adjust(top=1.05, bottom=0.22)
    return fig


def risk_tips(r):
    up, down = [], []
    if r["Contract"] == "Month-to-month": up.append("Month-to-month contract (43% of these customers churn vs 3% on two-year)")
    else: down.append(f"{r['Contract']} contract lowers churn risk")
    if r["tenure"] <= 12: up.append("New customer (first 12 months is the highest-risk period)")
    elif r["tenure"] >= 48: down.append("Long tenure (4+ years) - loyal customer")
    if r["InternetService"] == "Fiber optic": up.append("Fibre optic internet (42% churn rate, often price-related)")
    if r["PaymentMethod"] ==
