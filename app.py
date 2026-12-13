"""Telco Customer Churn Prediction - Streamlit app.
Run with:  streamlit run app.py
Needs model.pkl and scaler.pkl (created by capstone_model.ipynb) and the assets/ folder.
Optional: Telco_Customer_Churn.csv in the same folder enables the Insights tab charts.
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
    if r["PaymentMethod"] == "Electronic check": up.append("Pays by electronic check (45% churn rate)")
    if r["TechSupport"] == "No" and r["InternetService"] != "No": up.append("No tech support")
    if r["OnlineSecurity"] == "No" and r["InternetService"] != "No": up.append("No online security")
    if r["TechSupport"] == "Yes": down.append("Has tech support")
    if r["OnlineSecurity"] == "Yes": down.append("Has online security")
    return up, down


model, scaler, feature_columns = load_artifacts()
data = load_data()

# ---------------- sidebar ----------------
st.sidebar.image(str(BASE / "assets/logo.png"), width=110)
st.sidebar.title("Churn Predictor")
threshold = st.sidebar.slider("Decision threshold", 0.1, 0.9, 0.4, 0.05,
                              help="Flag as 'likely to churn' when probability >= this value. "
                                   "Lower = catch more churners but more false alarms.")
st.sidebar.caption("Default 0.4 gives better recall on churners than 0.5.")

st.image(str(BASE / "assets/banner.png"), width="stretch")
tab_pred, tab_ins, tab_about = st.tabs(["🔮 Predict", "📊 Insights", "ℹ️ About"])

# ---------------- predict ----------------
with tab_pred:
    YN = ["Yes", "No"]
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.form("customer"):
            t1, t2, t3 = st.tabs(["👤 Customer", "💳 Account & billing", "📡 Services"])
            with t1:
                a, b = st.columns(2)
                gender = a.selectbox("Gender", ["Female", "Male"])
                senior = b.selectbox("Senior citizen", ["No", "Yes"])
                partner = a.selectbox("Partner", YN)
                dependents = b.selectbox("Dependents", YN)
            with t2:
                a, b = st.columns(2)
                tenure = a.slider("Tenure (months)", 0, 72, 12)
                contract = b.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                paperless = a.selectbox("Paperless billing", YN)
                payment = b.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                         "Bank transfer (automatic)", "Credit card (automatic)"])
                monthly = a.number_input("Monthly charges ($)", 18.0, 120.0, 70.0, step=0.5)
                total = b.number_input("Total charges ($)", 0.0, 9000.0, 840.0, step=10.0)
            with t3:
                a, b = st.columns(2)
                phone = a.selectbox("Phone service", YN)
                multi = b.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
                internet = a.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
                opts = ["No", "Yes", "No internet service"]
                security = b.selectbox("Online security", opts)
                backup = a.selectbox("Online backup", opts)
                protection = b.selectbox("Device protection", opts)
                support = a.selectbox("Tech support", opts)
                tv = b.selectbox("Streaming TV", opts)
                movies = a.selectbox("Streaming movies", opts)
            submitted = st.form_submit_button("🔮 Predict churn", type="primary", width="stretch")
        st.caption("Tip: fill all three tabs, then press Predict. Total charges is roughly tenure × monthly charges.")

    with right:
        if not submitted:
            st.info("Fill in the customer details and press **Predict churn** to see the result here.")
        else:
            raw = pd.DataFrame([{
                "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
                "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": multi,
                "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
                "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
                "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
                "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total}])
            X = pd.get_dummies(raw, dtype=int).reindex(columns=feature_columns, fill_value=0)
            prob = float(model.predict_proba(scaler.transform(X))[0, 1])

            st.pyplot(gauge(prob, threshold), width="stretch")
            st.caption("Dashed line = your decision threshold")
            c1, c2 = st.columns(2)
            c1.metric("Churn probability", f"{prob:.1%}")
            c2.metric("Expected to stay", f"{1 - prob:.1%}")
            if prob >= threshold:
                st.markdown("<div class='card high'><b>⚠️ High churn risk</b><br>Consider a retention offer: "
                            "a longer contract discount, a tech-support bundle, or a loyalty call.</div>", unsafe_allow_html=True)
            elif prob >= threshold * 0.6:
                st.markdown("<div class='card mid'><b>🔶 Moderate risk</b><br>Worth monitoring this customer.</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='card low'><b>✅ Low churn risk</b><br>This customer looks stable.</div>", unsafe_allow_html=True)
            up, down = risk_tips(raw.iloc[0])
            with st.expander("What is driving this?", expanded=True):
                for u in up: st.markdown(f"🔺 {u}")
                for d_ in down: st.markdown(f"🔹 {d_}")
                if not up and not down: st.write("No strong risk signals.")

# ---------------- insights ----------------
with tab_ins:
    if data is None:
        st.warning("Data charts need the Telco churn CSV file in the same GitHub repo as app.py (any folder, any name containing 'telco').")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Customers", f"{len(data):,}")
        k2.metric("Churn rate", f"{data.ChurnFlag.mean():.1%}")
        k3.metric("Avg monthly charge", f"${data.MonthlyCharges.mean():.0f}")
        k4.metric("Avg tenure", f"{data.tenure.mean():.0f} months")
        cols = st.columns(2)
        for i, (col, title) in enumerate([("Contract", "Contract type"), ("InternetService", "Internet service"),
                                          ("PaymentMethod", "Payment method"), ("TechSupport", "Tech support")]):
            s = (data.groupby(col).ChurnFlag.mean() * 100).sort_values()
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.barh(s.index, s.values, color=PURPLE)
            for y, v in enumerate(s.values): ax.text(v + .5, y, f"{v:.0f}%", va="center")
            ax.set_title(f"Churn rate by {title}", fontweight="bold"); ax.set_xlim(0, max(s.values) * 1.2)
            ax.spines[["top", "right"]].set_visible(False)
            cols[i % 2].pyplot(fig, width="stretch")
        bins = pd.cut(data.tenure, [-1, 6, 12, 24, 48, 72], labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
        s = data.groupby(bins, observed=True).ChurnFlag.mean() * 100
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(s.index.astype(str), s.values, marker="o", color=PURPLE, lw=3)
        ax.fill_between(range(len(s)), s.values, alpha=.25, color=PURPLE)
        ax.set_title("Churn rate by tenure (months)", fontweight="bold"); ax.set_ylabel("%")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig, width="stretch")

# ---------------- about ----------------
with tab_about:
    st.markdown("""
### About this project
Predicts whether a telecom customer will **churn** (leave) using the IBM Telco Customer Churn dataset
([Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)).

**Pipeline:** data cleaning → one-hot encoding → `StandardScaler` → 8 classifiers compared
(Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, Naive Bayes)
→ best model tuned with 5-fold cross-validation → saved as `model.pkl` and `scaler.pkl`.

**Metrics:** ROC-AUC ≈ 0.85, accuracy ≈ 80% (test set). Because churners are a minority,
the default decision threshold is 0.4 to catch more of them.
""")
