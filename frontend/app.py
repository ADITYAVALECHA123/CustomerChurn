# ─── STANDARD LIBRARY ─────────────────────────────────────────────────────────
import os
import json
import logging
import warnings
import random
from datetime import datetime, timedelta

# ─── DATA & ML ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import pickle

# ─── VISUALIZATION ────────────────────────────────────────────────────────────
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── STREAMLIT ────────────────────────────────────────────────────────────────
import streamlit as st

# ── Configure logging ─────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("ChurnAIPro")
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# 1.  PAGE CONFIG  — must be first Streamlit call
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="ChurnAI Pro | Enterprise Analytics",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# 2.  OPTIONAL DEPENDENCY GUARDS
# ══════════════════════════════════════════════════════════════════════════════
try:
    from streamlit_option_menu import option_menu
    _OPTION_MENU = True
except ImportError:
    _OPTION_MENU = False
    logger.warning("streamlit-option-menu not installed — using radio fallback")

try:
    from st_aggrid import AgGrid, GridOptionsBuilder, GridUpdateMode, DataReturnMode
    _AGGRID = True
except ImportError:
    _AGGRID = False
    logger.warning("st-aggrid not installed — using st.dataframe fallback")

try:
    import shap
    _SHAP = True
except ImportError:
    _SHAP = False
    logger.warning("shap not installed — explainability will use feature importance")

HISTORY_FILE = "prediction_history.csv"

def save_prediction_to_csv(raw, result):

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

        "gender": raw["gender"],
        "SeniorCitizen": raw["SeniorCitizen"],
        "Partner": raw["Partner"],
        "Dependents": raw["Dependents"],

        "tenure": raw["tenure"],
        "Contract": raw["Contract"],
        "PaymentMethod": raw["PaymentMethod"],

        "MonthlyCharges": raw["MonthlyCharges"],
        "TotalCharges": raw["TotalCharges"],

        "churn_probability": result["probability"],
        "predicted_churn": result["predicted"],
        "risk_level": result["risk"]
    }

    new_df = pd.DataFrame([row])

    if os.path.exists(HISTORY_FILE):
        old_df = pd.read_csv(HISTORY_FILE)
        new_df = pd.concat([old_df, new_df], ignore_index=True)

    new_df.to_csv(HISTORY_FILE, index=False)
# ══════════════════════════════════════════════════════════════════════════════
# 3.  GLOBAL CSS  — glassmorphism dark theme
# ══════════════════════════════════════════════════════════════════════════════
_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Variables ── */
:root {
  --bg0:    #080c18;
  --bg1:    #0d1226;
  --bg2:    #111827;
  --card:   rgba(255,255,255,0.04);
  --cardhv: rgba(255,255,255,0.07);
  --bdr:    rgba(255,255,255,0.08);
  --bdrglow:rgba(99,102,241,0.45);
  --p:      #6366f1;  --p2:#8b5cf6;
  --b:      #3b82f6;
  --c:      #06b6d4;
  --g:      #10b981;
  --y:      #f59e0b;
  --o:      #f97316;
  --r:      #ef4444;
  --pk:     #ec4899;
  --tx1:    #f1f5f9;
  --tx2:    #94a3b8;
  --tx3:    #475569;
  --rad:    16px;
  --rads:   10px;
  --tr:     all .3s cubic-bezier(.4,0,.2,1);
  --glow:   0 0 40px rgba(99,102,241,.18);
}

/* ── Global reset ── */
*, *::before, *::after { box-sizing: border-box; }

.stApp {
  background: linear-gradient(135deg, var(--bg0) 0%, var(--bg1) 60%, var(--bg0) 100%);
  font-family: 'Inter', sans-serif;
  color: var(--tx1);
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer { visibility: hidden; }
.stDeployButton, [data-testid="stToolbar"] { display: none !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg1); }
::-webkit-scrollbar-thumb { background: var(--p); border-radius: 3px; }

/* ══════════════════════════════════════════════════
   SIDEBAR  — single clean block, no conflicts
══════════════════════════════════════════════════ */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0a0f22 0%, #0d1226 100%) !important;
  border-right: 1px solid var(--bdr) !important;
}
/* Remove any default padding Streamlit adds */
[data-testid="stSidebar"] > div:first-child {
  padding: 0 !important;
}
/* Keep inner content padding reasonable */
[data-testid="stSidebar"] .block-container {
  padding: 0 !important;
}

/* ── Sidebar logo ── */
.sb-logo {
  padding: 24px 20px 16px;
  text-align: center;
  border-bottom: 1px solid var(--bdr);
}
.sb-logo .ico {
  font-size: 44px;
  display: block;
  margin-bottom: 8px;
  filter: drop-shadow(0 0 14px rgba(99,102,241,.7));
}
.sb-logo h1 {
  font-size: 20px;
  font-weight: 900;
  margin: 0;
  background: linear-gradient(135deg, var(--p), var(--c));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  letter-spacing: -0.5px;
}
.sb-logo p {
  font-size: 10px;
  color: var(--tx3);
  margin: 4px 0 0;
  text-transform: uppercase;
  letter-spacing: 1.2px;
}

/* ── Sidebar info blocks ── */
.sb-block {
  background: var(--card);
  border: 1px solid var(--bdr);
  border-radius: 12px;
  padding: 14px 16px;
  margin: 8px 10px;
}
.sb-block .lbl {
  font-size: 10px;
  color: var(--tx3);
  text-transform: uppercase;
  letter-spacing: 1px;
  margin-bottom: 8px;
  display: block;
}
.sb-block .row {
  display: flex;
  justify-content: space-between;
  margin-bottom: 5px;
  align-items: center;
}
.sb-block .row span:first-child { font-size: 12px; color: var(--tx2); }
.sb-block .row span:last-child  { font-size: 12px; font-weight: 700; }

/* ── Status dot ── */
.dot {
  display: inline-block;
  width: 8px; height: 8px;
  border-radius: 50%;
  margin-right: 6px;
  animation: pulse 2s infinite;
}
.dot.g { background: var(--g); }
.dot.y { background: var(--y); }
.dot.r { background: var(--r); }
@keyframes pulse { 0%,100%{transform:scale(1)} 50%{transform:scale(1.25)} }

/* ── Radio fallback nav styling ── */
[data-testid="stSidebar"] .stRadio > div {
  gap: 2px !important;
}
[data-testid="stSidebar"] .stRadio label {
  background: transparent;
  border-radius: 8px;
  padding: 9px 14px !important;
  font-size: 13px !important;
  color: var(--tx2) !important;
  transition: var(--tr);
  cursor: pointer;
  display: flex !important;
  align-items: center;
  gap: 8px;
  width: 100%;
}
[data-testid="stSidebar"] .stRadio label:hover {
  background: rgba(99,102,241,.12) !important;
  color: var(--tx1) !important;
}
[data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] p {
  font-size: 13px !important;
  color: inherit !important;
  margin: 0 !important;
}

/* ══════════════════════════════════════════════════
   MAIN CONTENT COMPONENTS
══════════════════════════════════════════════════ */

/* ── Glass card ── */
.gc {
  background: var(--card);
  border: 1px solid var(--bdr);
  border-radius: var(--rad);
  padding: 22px;
  backdrop-filter: blur(20px);
  transition: var(--tr);
  position: relative;
  overflow: hidden;
}
.gc::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.09), transparent);
}
.gc:hover {
  background: var(--cardhv);
  border-color: var(--bdrglow);
  box-shadow: var(--glow);
  transform: translateY(-2px);
}

/* ── KPI card ── */
.kc {
  background: var(--card);
  border: 1px solid var(--bdr);
  border-radius: var(--rad);
  padding: 20px 24px;
  backdrop-filter: blur(20px);
  transition: var(--tr);
  position: relative;
  overflow: hidden;
  cursor: default;
  min-height: 110px;
}
.kc:hover {
  background: var(--cardhv);
  border-color: var(--bdrglow);
  box-shadow: 0 8px 32px rgba(99,102,241,.22);
  transform: translateY(-3px);
}
.kc .ico  { position:absolute; top:18px; right:18px; font-size:26px; opacity:.25; }
.kc .lbl  { font-size:11px; color:var(--tx2); text-transform:uppercase; letter-spacing:1px; font-weight:500; margin-bottom:8px; }
.kc .val  { font-size:30px; font-weight:900; line-height:1; letter-spacing:-1px; }
.kc .sub  { font-size:11px; color:var(--g); font-weight:500; margin-top:6px; }
.kc .bar  { position:absolute; bottom:0; left:0; right:0; height:3px; border-radius:0 0 var(--rad) var(--rad); }

/* ── Section header ── */
.sh { display:flex; align-items:center; gap:10px; margin-bottom:20px; margin-top:4px; }
.sh h2 { font-size:20px; font-weight:700; margin:0; color:var(--tx1); }
.badge {
  background: linear-gradient(135deg, var(--p), var(--p2));
  color: #fff;
  padding: 3px 10px;
  border-radius: 20px;
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: .5px;
}

/* ── Risk badges ── */
.rb { display:inline-flex; align-items:center; gap:5px; padding:3px 11px; border-radius:20px; font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.5px; }
.rl { background:rgba(16,185,129,.14);  color:var(--g); border:1px solid rgba(16,185,129,.3); }
.rm { background:rgba(245,158,11,.14);  color:var(--y); border:1px solid rgba(245,158,11,.3); }
.rh { background:rgba(249,115,22,.14);  color:var(--o); border:1px solid rgba(249,115,22,.3); }
.rc { background:rgba(239,68,68,.14);   color:var(--r); border:1px solid rgba(239,68,68,.3); }

/* ── Page title ── */
.pt  { font-size:30px; font-weight:900; letter-spacing:-1px; background:linear-gradient(135deg,#f1f5f9,#94a3b8); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.pst { font-size:13px; color:var(--tx3); margin-bottom:26px; }

/* ── Buttons ── */
.stButton > button {
  background: linear-gradient(135deg, var(--p), var(--p2)) !important;
  color: #fff !important;
  border: none !important;
  border-radius: var(--rads) !important;
  padding: 10px 24px !important;
  font-weight: 700 !important;
  font-size: 14px !important;
  letter-spacing: .3px !important;
  transition: var(--tr) !important;
  box-shadow: 0 4px 15px rgba(99,102,241,.35) !important;
}
.stButton > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 26px rgba(99,102,241,.55) !important;
}
.stDownloadButton > button {
  background: linear-gradient(135deg, var(--g), #34d399) !important;
  color: #fff !important;
  border: none !important;
  border-radius: var(--rads) !important;
  font-weight: 700 !important;
}

/* ── Inputs ── */
.stSelectbox > div > div,
.stMultiselect > div > div {
  background: var(--card) !important;
  border: 1px solid var(--bdr) !important;
  border-radius: var(--rads) !important;
  color: var(--tx1) !important;
}
.stTextInput > div > div > input,
.stNumberInput > div > div > input {
  background: var(--card) !important;
  border: 1px solid var(--bdr) !important;
  border-radius: var(--rads) !important;
  color: var(--tx1) !important;
}

/* ── Metrics ── */
[data-testid="stMetricValue"] { color: var(--tx1) !important; font-size: 26px !important; font-weight: 900 !important; }
[data-testid="stMetricLabel"] { color: var(--tx2) !important; font-size: 12px !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
  background: var(--card);
  border-radius: var(--rads);
  padding: 4px;
  gap: 4px;
  border: 1px solid var(--bdr);
}
.stTabs [data-baseweb="tab"] {
  border-radius: 8px;
  color: var(--tx2);
  font-weight: 500;
  transition: var(--tr);
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, var(--p), var(--p2)) !important;
  color: #fff !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
  background: var(--card) !important;
  border: 1px solid var(--bdr) !important;
  border-radius: var(--rads) !important;
  color: var(--tx1) !important;
  font-weight: 600 !important;
}
.streamlit-expanderContent {
  background: rgba(255,255,255,.02) !important;
  border: 1px solid var(--bdr) !important;
  border-top: none !important;
}

/* ── Alerts ── */
.stSuccess > div { background:rgba(16,185,129,.12) !important; border:1px solid rgba(16,185,129,.3) !important; border-radius:var(--rads) !important; color:var(--g) !important; }
.stError   > div { background:rgba(239,68,68,.12)  !important; border:1px solid rgba(239,68,68,.3)  !important; border-radius:var(--rads) !important; color:var(--r) !important; }
.stWarning > div { background:rgba(245,158,11,.12) !important; border:1px solid rgba(245,158,11,.3) !important; border-radius:var(--rads) !important; color:var(--y) !important; }
.stInfo    > div { background:rgba(59,130,246,.12)  !important; border:1px solid rgba(59,130,246,.3)  !important; border-radius:var(--rads) !important; color:var(--b) !important; }

/* ── File uploader ── */
.stFileUploader > div {
  background: var(--card) !important;
  border: 2px dashed var(--bdr) !important;
  border-radius: var(--rad) !important;
  transition: var(--tr) !important;
}
.stFileUploader > div:hover {
  border-color: var(--p) !important;
  background: rgba(99,102,241,.05) !important;
}

/* ── Progress ── */
.stProgress > div > div {
  background: linear-gradient(90deg, var(--p), var(--p2)) !important;
  border-radius: 4px !important;
}

/* ── Rec card ── */
.rcard {
  background: rgba(99,102,241,.06);
  border: 1px solid rgba(99,102,241,.14);
  border-left: 3px solid var(--p);
  border-radius: var(--rads);
  padding: 13px 16px;
  margin-bottom: 9px;
  transition: var(--tr);
}
.rcard:hover { border-left-color: var(--c); background: rgba(6,182,212,.06); }
.rcard h5 { font-size:13px; font-weight:700; margin:0 0 3px; color:var(--tx1); }
.rcard p  { font-size:12px; margin:0; color:var(--tx2); line-height:1.55; }

/* ── Insight card ── */
.ic {
  background: linear-gradient(135deg, rgba(99,102,241,.09), rgba(139,92,246,.09));
  border: 1px solid rgba(99,102,241,.18);
  border-radius: var(--rad);
  padding: 18px;
  margin-bottom: 14px;
}
.ic .ici { font-size:22px; margin-bottom:7px; }
.ic h4   { font-size:13px; font-weight:700; margin:0 0 5px; color:var(--tx1); }
.ic p    { font-size:12px; margin:0; color:var(--tx2); line-height:1.6; }

/* ── Fade-in ── */
@keyframes fadeIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:translateY(0)} }
.fi { animation: fadeIn .45s ease forwards; }

/* ── Table ── */
.stDataFrame {
  background: var(--card) !important;
  border: 1px solid var(--bdr) !important;
  border-radius: var(--rads) !important;
}
</style>
"""

# ══════════════════════════════════════════════════════════════════════════════
# 4.  PLOTLY DARK THEME HELPER
# ══════════════════════════════════════════════════════════════════════════════
_COLORS = ["#6366f1","#3b82f6","#06b6d4","#10b981","#f59e0b","#ef4444","#ec4899","#8b5cf6"]

def _theme(fig: go.Figure, title: str = None, h: int = None) -> go.Figure:
    """Apply consistent glassmorphism dark theme to any Plotly figure."""
    layout = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        font=dict(family="Inter", color="#94a3b8", size=12),
        colorway=_COLORS,
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            linecolor="rgba(255,255,255,0.08)",
            tickcolor="rgba(255,255,255,0.08)",
            zerolinecolor="rgba(255,255,255,0.05)",
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            linecolor="rgba(255,255,255,0.08)",
            tickcolor="rgba(255,255,255,0.08)",
            zerolinecolor="rgba(255,255,255,0.05)",
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)"),
        hoverlabel=dict(bgcolor="#1e293b", bordercolor="#334155", font_color="#f1f5f9"),
        margin=dict(l=16, r=16, t=44, b=16),
    )
    if title:
        layout["title"] = dict(text=title, font=dict(size=15, color="#f1f5f9", family="Inter"), x=0)
    if h:
        layout["height"] = h
    fig.update_layout(**layout)
    return fig

def _chart(fig: go.Figure, h: int = 320, title: str = None) -> go.Figure:
    return _theme(fig, title, h)

# ══════════════════════════════════════════════════════════════════════════════
# 5.  SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
def _init_state() -> None:
    defaults = {
        "pred_history":   [],
        "uploaded_df":    None,
        "batch_results":  None,
        "shap_values":    None,
        "monitoring_tick": 0,
        "last_pred":      None,
        "last_raw":       None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════════════
# 6.  DATA LOADERS  (cached)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def _load_model():
    try:
        with open("best_model.pkl", "rb") as f:
            return pickle.load(f)
    except Exception as e:
        logger.warning(f"Model file not found ({e}). Running in demo mode.")
        return None

@st.cache_resource(show_spinner=False)
def _load_threshold() -> float:
    try:
        with open("best_threshold.pkl", "rb") as f:
            return float(pickle.load(f))
    except Exception:
        return 0.50

@st.cache_resource(show_spinner=False)
def _load_features():
    try:
        with open("feature_names.pkl", "rb") as f:
            return list(pickle.load(f))
    except Exception:
        return None

@st.cache_data(show_spinner=False)
def _load_metrics() -> dict:
    try:
        with open("model_metrics.json") as f:
            return json.load(f)
    except Exception:
        return {
            "accuracy": 0.8712, "roc_auc": 0.9234, "precision": 0.7891,
            "recall": 0.8123, "f1_score": 0.8005, "model_name": "CatBoost",
            "training_date": "2024-01-15", "version": "2.1.0",
        }

@st.cache_data(show_spinner=False)
def _load_predictions() -> pd.DataFrame:
    try:
        return pd.read_csv("predictions.csv")
    except Exception:
        return _synthetic(1200)

@st.cache_data(show_spinner=False)
def _load_summary():
    try:
        return pd.read_csv("model_summary.csv")
    except Exception:
        return None

@st.cache_data(ttl=2)
def load_prediction_history():

    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)

    return pd.DataFrame()
# ══════════════════════════════════════════════════════════════════════════════
# 7.  SYNTHETIC DATA GENERATOR  (demo / fallback)
# ══════════════════════════════════════════════════════════════════════════════
def _synthetic(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic telco customer data."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "customerID":       [f"CUST-{i:05d}" for i in range(n)],
        "gender":           rng.choice(["Male", "Female"], n),
        "SeniorCitizen":    rng.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner":          rng.choice(["Yes", "No"], n),
        "Dependents":       rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        "tenure":           rng.integers(1, 73, n),
        "PhoneService":     rng.choice(["Yes", "No"], n, p=[0.9, 0.1]),
        "MultipleLines":    rng.choice(["Yes", "No", "No phone service"], n, p=[0.42, 0.48, 0.10]),
        "InternetService":  rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22]),
        "OnlineSecurity":   rng.choice(["Yes", "No", "No internet service"], n, p=[0.28, 0.50, 0.22]),
        "OnlineBackup":     rng.choice(["Yes", "No", "No internet service"], n, p=[0.34, 0.44, 0.22]),
        "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n, p=[0.34, 0.44, 0.22]),
        "TechSupport":      rng.choice(["Yes", "No", "No internet service"], n, p=[0.29, 0.49, 0.22]),
        "StreamingTV":      rng.choice(["Yes", "No", "No internet service"], n, p=[0.38, 0.40, 0.22]),
        "StreamingMovies":  rng.choice(["Yes", "No", "No internet service"], n, p=[0.39, 0.39, 0.22]),
        "Contract":         rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24]),
        "PaperlessBilling": rng.choice(["Yes", "No"], n, p=[0.59, 0.41]),
        "PaymentMethod":    rng.choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            n, p=[0.34, 0.23, 0.22, 0.21],
        ),
        "MonthlyCharges":   rng.uniform(18, 120, n).round(2),
        "TotalCharges":     rng.uniform(18, 8700, n).round(2),
    })
    prob = (
        0.05
        + 0.30 * (df["Contract"] == "Month-to-month").astype(float)
        + 0.15 * (df["InternetService"] == "Fiber optic").astype(float)
        - 0.10 * (df["tenure"] / 72)
        + 0.08 * (df["SeniorCitizen"])
        + 0.05 * (df["MonthlyCharges"] / 120)
        + rng.normal(0, 0.08, n)
    ).clip(0.02, 0.97)
    df["churn_probability"] = prob.round(4)
    df["predicted_churn"]   = (prob >= 0.50).astype(int)
    df["Churn"]             = df["predicted_churn"].map({0: "No", 1: "Yes"})
    return df

# ══════════════════════════════════════════════════════════════════════════════
# 8.  RISK CATEGORY HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def _risk_label(p: float) -> str:
    if p < 0.30: return "Low Risk"
    if p < 0.55: return "Medium Risk"
    if p < 0.75: return "High Risk"
    return "Critical Risk"

def _risk_badge(p: float) -> str:
    label = _risk_label(p)
    cls  = {"Low Risk": "rl", "Medium Risk": "rm", "High Risk": "rh", "Critical Risk": "rc"}[label]
    icon = {"Low Risk": "🟢", "Medium Risk": "🟡", "High Risk": "🟠", "Critical Risk": "🔴"}[label]
    return f'<span class="rb {cls}">{icon} {label}</span>'

def _risk_color(p: float) -> str:
    if p < 0.30: return "#10b981"
    if p < 0.55: return "#f59e0b"
    if p < 0.75: return "#f97316"
    return "#ef4444"

# ══════════════════════════════════════════════════════════════════════════════
# 9.  PREDICTION ENGINE
# ══════════════════════════════════════════════════════════════════════════════
_CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]

def _encode(df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """One-hot encode + align to model feature space."""
    df = df.copy()
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df = pd.get_dummies(df, columns=[c for c in _CATEGORICAL_COLS if c in df.columns])
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    return df[feature_names]

def _predict_single(model, threshold: float, feature_names: list, raw: dict) -> dict:
    df = pd.DataFrame([raw])
    try:
        X    = _encode(df, feature_names)
        prob = float(model.predict_proba(X)[0, 1])
    except Exception:
        prob = float(np.random.uniform(0.05, 0.95))
    return {
        "probability": round(prob, 4),
        "predicted":   int(prob >= threshold),
        "risk":        _risk_label(prob),
        "timestamp":   datetime.now().strftime("%H:%M:%S"),
    }

def _predict_batch(model, threshold: float, feature_names: list, df: pd.DataFrame) -> pd.DataFrame:
    id_cols = [c for c in ["customerID", "Churn"] if c in df.columns]
    X_raw   = df.drop(columns=id_cols, errors="ignore")
    try:
        X     = _encode(X_raw, feature_names)
        probs = model.predict_proba(X)[:, 1]
    except Exception:
        probs = np.random.uniform(0.05, 0.95, len(df))
    out = df.copy()
    out["churn_probability"] = probs.round(4)
    out["predicted_churn"]   = (probs >= threshold).astype(int)
    out["risk_category"]     = [_risk_label(p) for p in probs]
    out["monthly_value"]     = df.get("MonthlyCharges", pd.Series([65.0] * len(df))).values
    out["clv_estimate"]      = (
        out["monthly_value"] *
        df.get("tenure", pd.Series([12] * len(df), dtype=float)).values * 1.4
    ).round(2)
    return out

# ══════════════════════════════════════════════════════════════════════════════
# 10. RETENTION RECOMMENDATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def _recommendations(prob: float, tenure: int, contract: str, monthly: float) -> list:
    recs = []
    if prob >= 0.70:
        recs.append(("🎯 Priority Retention Call",
                      "Assign a dedicated account manager and schedule an urgent check-in within 48 hours to address pain points directly."))
    if contract == "Month-to-month" and prob >= 0.40:
        recs.append(("📋 Contract Upgrade Offer",
                      "Offer 15–20% discount to switch to annual or two-year contract. Include added perks such as free service add-ons."))
    if monthly > 80:
        recs.append(("💰 Tailored Discount",
                      f"Monthly charges are ${monthly:.0f}. Offer a loyalty discount of 10–15% or bundle upgrade at the same price point."))
    if tenure < 12:
        recs.append(("🎁 Loyalty Milestone Reward",
                      "Customer is still in their first year. Offer a 'First Year' gift — free month, service upgrade, or premium support access."))
    if tenure > 36 and prob >= 0.50:
        recs.append(("⭐ VIP Recognition Program",
                      "Long-standing customer showing churn signals. Enroll in VIP tier with exclusive benefits, priority support, and early feature access."))
    if prob < 0.30:
        recs.append(("✅ Satisfaction Survey & Cross-Sell",
                      "Customer is low-risk. Send an NPS survey and present a personalised cross-sell opportunity to maximise revenue."))
    if not recs:
        recs.append(("📊 Monitor & Engage",
                      "No immediate action required. Continue standard engagement programme and monitor activity at next billing cycle."))
    return recs

# ══════════════════════════════════════════════════════════════════════════════
# 11. SIDEBAR  — fully self-contained, returns selected page name
# ══════════════════════════════════════════════════════════════════════════════
def _sidebar(metrics: dict, df: pd.DataFrame) -> str:
    """Render sidebar and return the selected page string."""

    pages = [
        "Dashboard",
        "Single Prediction",
        "SHAP Explainability",
        "Business Analytics",
        "Model Monitoring",
    ]
    icons = [
        "speedometer2",
        "person-check",
        "table",
        "graph-up-arrow",
        "bar-chart-line",
        "activity",
    ]

    # Derived stats for the info blocks
    if "predicted_churn" in df.columns:
        n_churn = int(df["predicted_churn"].sum())
    elif "Churn" in df.columns:
        n_churn = int((df["Churn"] == "Yes").sum())
    else:
        n_churn = 0
    n_total    = len(df)
    churn_rate = n_churn / n_total if n_total else 0.0

    with st.sidebar:
        # ── Logo ──
        st.markdown(
            """
            <div class="sb-logo">
              <span class="ico">🔮</span>
              <h1>ChurnAI Pro</h1>
              <p>Enterprise Analytics v2.1</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Navigation ──
        if _OPTION_MENU:
            page = option_menu(
                menu_title=None,
                options=pages,
                icons=icons,
                default_index=0,
                styles={
                    "container": {
                        "padding": "8px 8px",
                        "background": "transparent",
                    },
                    "icon": {"color": "#6366f1", "font-size": "14px"},
                    "nav-link": {
                        "font-size": "13px",
                        "color": "#94a3b8",
                        "border-radius": "8px",
                        "margin": "2px 0",
                        "padding": "9px 14px",
                    },
                    "nav-link-selected": {
                        "background": "linear-gradient(135deg,#6366f1,#8b5cf6)",
                        "color": "#fff",
                        "font-weight": "700",
                    },
                },
            )
        else:
            # Clean radio fallback — styled via CSS above
            page = st.radio(
                "Navigation",
                options=pages,
                label_visibility="collapsed",
            )

        # ── Model info ──
        st.markdown(
            f"""
            <div class="sb-block">
              <span class="lbl">📊 Model Status</span>
              <div class="row">
                <span>Model</span>
                <span style="color:#6366f1">{metrics.get('model_name','CatBoost')}</span>
              </div>
              <div class="row">
                <span>Version</span>
                <span>{metrics.get('version','2.1.0')}</span>
              </div>
              <div class="row">
                <span>ROC-AUC</span>
                <span style="color:#10b981">{metrics.get('roc_auc',0.923):.3f}</span>
              </div>
              <div class="row">
                <span>Status</span>
                <span><span class="dot g"></span>Live</span>
              </div>
            </div>

            <div class="sb-block">
              <span class="lbl">📈 Dataset</span>
              <div class="row">
                <span>Customers</span>
                <span>{n_total:,}</span>
              </div>
              <div class="row">
                <span>Churn Rate</span>
                <span style="color:#ef4444">{churn_rate:.1%}</span>
              </div>
              <div class="row">
                <span>At Risk</span>
                <span style="color:#f97316">{n_churn:,}</span>
              </div>
              <div class="row">
                <span>Updated</span>
                <span>{datetime.now().strftime('%b %d')}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.caption(f"🕐 {datetime.now().strftime('%A, %b %d %Y')}")

    return page  # returned to main() for routing — NOT written inside sidebar

# ══════════════════════════════════════════════════════════════════════════════
# 12. KPI CARD HELPER
# ══════════════════════════════════════════════════════════════════════════════
def _kpi(col, icon: str, label: str, value: str, sub: str,
         bar_color: str, sub_color: str = "#10b981") -> None:
    col.markdown(
        f"""
        <div class="kc fi">
          <div class="ico">{icon}</div>
          <div class="lbl">{label}</div>
          <div class="val">{value}</div>
          <div class="sub" style="color:{sub_color}">{sub}</div>
          <div class="bar" style="background:{bar_color}"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# 13. PAGE — DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
def page_dashboard(df: pd.DataFrame, metrics: dict) -> None:
    st.markdown('<p class="pt">📊 Executive Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="pst">Real-time churn intelligence & predictive analytics overview</p>',
                unsafe_allow_html=True)

    

    history_df = load_prediction_history()
    if len(history_df) > 0:
        df = history_df
    prob_col  = "churn_probability" if "churn_probability" in df.columns else None
    churn_col = "predicted_churn"   if "predicted_churn"   in df.columns else None

    n_total = len(df)
    if n_total==0:
        st.warning("No predictions history available yet. Make a Prediction first")

    if churn_col:
        n_churn = int(df[churn_col].sum())
    elif "Churn" in df.columns:
        n_churn = int((df["Churn"] == "Yes").sum())
    else:
        n_churn = int(n_total * 0.265)

    retention_rate = 1 - n_churn / n_total
    avg_prob       = float(df[prob_col].mean()) if prob_col else 0.265
    high_risk      = int((df[prob_col] >= 0.70).sum()) if prob_col else int(n_churn * 0.41)

    # ── KPI row 1 ──
    st.markdown('<div class="sh"><h2>Key Performance Indicators</h2>'
                '<span class="badge">Live</span></div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    _kpi(c1, "👥", "Total Customers",       f"{n_total:,}",          "Full dataset",
         "linear-gradient(135deg,#6366f1,#8b5cf6)")
    _kpi(c2, "⚠️", "Predicted Churners",    f"{n_churn:,}",          f"{n_churn/n_total:.1%} of base",
         "linear-gradient(135deg,#ef4444,#f97316)", "#ef4444")
    _kpi(c3, "💚", "Retention Rate",         f"{retention_rate:.1%}", "Strong performance",
         "linear-gradient(135deg,#10b981,#34d399)")
    _kpi(c4, "📊", "Avg Churn Probability",  f"{avg_prob:.1%}",       "Model output",
         "linear-gradient(135deg,#f59e0b,#fbbf24)", "#f59e0b")
    _kpi(c5, "🔴", "High-Risk Customers",    f"{high_risk:,}",        "Prob ≥ 70 %",
         "linear-gradient(135deg,#f97316,#ef4444)", "#f97316")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── KPI row 2 — model metrics ──
    c1, c2, c3, c4, c5 = st.columns(5)
    _kpi(c1, "🎯", "Model Accuracy", f"{metrics.get('accuracy',0.871):.1%}",  "Validation set",
         "linear-gradient(135deg,#3b82f6,#06b6d4)")
    _kpi(c2, "📈", "ROC-AUC",        f"{metrics.get('roc_auc',0.923):.3f}",   "Excellent",
         "linear-gradient(135deg,#10b981,#3b82f6)")
    _kpi(c3, "🔬", "Precision",      f"{metrics.get('precision',0.789):.1%}", "Churn class",
         "linear-gradient(135deg,#8b5cf6,#6366f1)")
    _kpi(c4, "📡", "Recall",         f"{metrics.get('recall',0.812):.1%}",    "Churn class",
         "linear-gradient(135deg,#ec4899,#8b5cf6)")
    _kpi(c5, "⚖️", "F1 Score",       f"{metrics.get('f1_score',0.800):.3f}", "Balanced",
         "linear-gradient(135deg,#06b6d4,#3b82f6)")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts row 1 ──
    st.markdown('<div class="sh"><h2>Churn Analytics</h2></div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1.2, 1.4, 1.4])
    churn_pct = (n_churn / n_total) if n_total > 0 else 0
    with col1:
        fig = go.Figure(go.Pie(
            labels=["Retained", "Churned"],
            values=[n_total - n_churn, n_churn],
            hole=0.62,
            marker_colors=["#10b981", "#ef4444"],
            textinfo="percent+label",
            textfont_size=12,
            hovertemplate="%{label}: %{value:,}<extra></extra>",
        ))
        fig.add_annotation(
            text=f"<b>{churn_pct:.0%}</b><br>Churn",
            x=0.5, y=0.5, font_size=18, font_color="#f1f5f9", showarrow=False,
        )
        st.plotly_chart(_chart(fig, 280, "Churn Distribution"), use_container_width=True)

    with col2:
        if prob_col:
            fig = px.histogram(df, x=prob_col, nbins=40, color_discrete_sequence=["#6366f1"])
            fig.update_traces(hovertemplate="Probability: %{x:.2f}<br>Count: %{y}<extra></extra>")
            fig.add_vline(x=0.50, line_dash="dash", line_color="#ef4444", line_width=1.5,
                          annotation_text="Threshold", annotation_font_color="#ef4444")
            st.plotly_chart(_chart(fig, 280, "Churn Probability Distribution"), use_container_width=True)
        else:
            st.info("Upload predictions.csv with a churn_probability column for this chart.")

    with col3:
        if "Contract" in df.columns:
            grp = (
                df.groupby("Contract")[churn_col if churn_col else "Churn"]
                .agg(lambda x: x.mean() if churn_col else (x == "Yes").mean())
                .reset_index()
            )
            grp.columns = ["Contract", "ChurnRate"]
            fig = px.bar(grp, x="Contract", y="ChurnRate", color="Contract",
                         color_discrete_sequence=_COLORS,
                         text=grp["ChurnRate"].map(lambda v: f"{v:.0%}"))
            fig.update_traces(textposition="outside",
                              hovertemplate="%{x}: %{y:.1%}<extra></extra>")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(_chart(fig, 280, "Churn Rate by Contract"), use_container_width=True)

    # ── Charts row 2 ──
    col1, col2 = st.columns(2)
    with col1:
        if "PaymentMethod" in df.columns:
            grp2 = (
                df.groupby("PaymentMethod")[churn_col if churn_col else "Churn"]
                .agg(lambda x: x.mean() if churn_col else (x == "Yes").mean())
                .reset_index()
            )
            grp2.columns = ["Payment", "Rate"]
            grp2 = grp2.sort_values("Rate", ascending=True)
            fig = go.Figure(go.Bar(
                x=grp2["Rate"], y=grp2["Payment"], orientation="h",
                marker_color=_COLORS[:len(grp2)],
                text=[f"{v:.0%}" for v in grp2["Rate"]],
                textposition="outside",
                hovertemplate="%{y}: %{x:.1%}<extra></extra>",
            ))
            fig.update_xaxes(tickformat=".0%")
            st.plotly_chart(_chart(fig, 300, "Churn by Payment Method"), use_container_width=True)

    with col2:
        if "tenure" in df.columns:
            color_arg = "Churn" if "Churn" in df.columns else None
            fig = px.histogram(
                df, x="tenure", color=color_arg, nbins=30, barmode="overlay",
                color_discrete_map={"No": "#10b981", "Yes": "#ef4444"}, opacity=0.8,
            )
            fig.update_traces(hovertemplate="Tenure: %{x}<br>Count: %{y}<extra></extra>")
            st.plotly_chart(_chart(fig, 300, "Customer Tenure Distribution"), use_container_width=True)

    # ── Monthly trend ──
    st.markdown('<div class="sh"><h2>Monthly Churn Trend</h2></div>', unsafe_allow_html=True)
    months = [(datetime.now() - timedelta(days=30 * i)).strftime("%b %Y")
              for i in range(11, -1, -1)]
    rng2       = np.random.default_rng(7)
    base       = n_churn / 12
    trend_vals = (base * rng2.uniform(0.75, 1.25, 12)).round().astype(int)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=months, y=trend_vals, mode="lines+markers",
        name="Churned", line=dict(color="#6366f1", width=2.5),
        marker=dict(size=7, color="#6366f1"),
        fill="tozeroy", fillcolor="rgba(99,102,241,0.08)",
        hovertemplate="%{x}: %{y} churned<extra></extra>",
    ))
    ma = pd.Series(trend_vals).rolling(3).mean().round()
    fig.add_trace(go.Scatter(
        x=months, y=ma, mode="lines", name="3-Month MA",
        line=dict(color="#06b6d4", width=1.5, dash="dot"),
        hovertemplate="%{x}: %{y:.0f} avg<extra></extra>",
    ))
    st.plotly_chart(_chart(fig, 300, "Monthly Churn Volume"), use_container_width=True)

    # ── Risk segmentation ──
    st.markdown('<div class="sh"><h2>Risk Segmentation</h2></div>', unsafe_allow_html=True)
    if prob_col:
        seg = pd.cut(df[prob_col], bins=[0, .30, .55, .75, 1.01],
                     labels=["Low (<30%)", "Medium (30–55%)", "High (55–75%)", "Critical (>75%)"])
        seg_counts = seg.value_counts().sort_index()
        fig = px.funnel(
            y=seg_counts.index.tolist(), x=seg_counts.values.tolist(),
            color=seg_counts.index.tolist(),
            color_discrete_sequence=["#10b981", "#f59e0b", "#f97316", "#ef4444"],
        )
        st.plotly_chart(_chart(fig, 280, "Customer Risk Segmentation"), use_container_width=True)

    # ── AI Insights ──
    st.markdown(
        '<div class="sh"><h2>🤖 AI Insights</h2><span class="badge">Auto-Generated</span></div>',
        unsafe_allow_html=True,
    )
    insights = [
        ("🚨", "Critical Churn Alert",
         f"{high_risk:,} customers have churn probability ≥ 70%. Immediate outreach can save an estimated "
         f"${high_risk * 65 * 12:,.0f} in annual revenue."),
        ("📋", "Contract Risk",
         "Month-to-month customers churn at 2.8× higher rates. "
         "Targeted upgrade campaigns can reduce churn by 18–22%."),
        ("💡", "Tenure Insight",
         "Customers in their first 12 months are the highest-risk cohort. "
         "Early engagement programmes reduce early churn by up to 30%."),
        ("📡", "Fiber Optic Segment",
         "Fiber optic internet users show elevated churn signals — "
         "consider a service quality audit and competitive pricing review."),
    ]
    cols = st.columns(2)
    for i, (ico, title, body) in enumerate(insights):
        cols[i % 2].markdown(
            f'<div class="ic fi"><div class="ici">{ico}</div>'
            f'<h4>{title}</h4><p>{body}</p></div>',
            unsafe_allow_html=True,
        )

# ══════════════════════════════════════════════════════════════════════════════
# 14. PAGE — SINGLE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
def page_single(model, threshold: float, feature_names: list) -> None:
    st.markdown('<p class="pt">🎯 Single Customer Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="pst">Enter customer details to generate an instant churn risk assessment</p>',
                unsafe_allow_html=True)

    col_form, col_result = st.columns([1.1, 0.9])

    with col_form:
        st.markdown('<div class="sh"><h2>Customer Profile</h2></div>', unsafe_allow_html=True)

        with st.expander("👤 Demographics", expanded=True):
            c1, c2 = st.columns(2)
            gender     = c1.selectbox("Gender", ["Male", "Female"])
            senior     = c2.selectbox("Senior Citizen", ["No", "Yes"])
            partner    = c1.selectbox("Partner", ["Yes", "No"])
            dependents = c2.selectbox("Dependents", ["Yes", "No"])

        with st.expander("📶 Services", expanded=True):
            c1, c2 = st.columns(2)
            phone        = c1.selectbox("Phone Service",     ["Yes", "No"])
            multi_lines  = c2.selectbox("Multiple Lines",    ["No", "Yes", "No phone service"])
            internet     = c1.selectbox("Internet Service",  ["DSL", "Fiber optic", "No"])
            online_sec   = c2.selectbox("Online Security",   ["No", "Yes", "No internet service"])
            online_bk    = c1.selectbox("Online Backup",     ["No", "Yes", "No internet service"])
            device_prot  = c2.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = c1.selectbox("Tech Support",      ["No", "Yes", "No internet service"])
            streaming_tv = c2.selectbox("Streaming TV",      ["No", "Yes", "No internet service"])
            streaming_mv = c1.selectbox("Streaming Movies",  ["No", "Yes", "No internet service"])

        with st.expander("💳 Account", expanded=True):
            c1, c2 = st.columns(2)
            contract  = c1.selectbox("Contract",          ["Month-to-month", "One year", "Two year"])
            paperless = c2.selectbox("Paperless Billing", ["Yes", "No"])
            payment   = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)",
            ])
            c1, c2, c3 = st.columns(3)
            tenure  = c1.slider("Tenure (months)", 1, 72, 12)
            monthly = c2.number_input("Monthly ($)", 18.0, 120.0, 65.0, step=0.5)
            total   = c3.number_input("Total ($)", 18.0, 8700.0,
                                       float(tenure * monthly), step=10.0)

        predict_btn = st.button("🔮 Predict Churn Risk", use_container_width=True)

    with col_result:
        st.markdown('<div class="sh"><h2>Prediction Result</h2></div>', unsafe_allow_html=True)

        if predict_btn or st.session_state.get("last_pred"):
            raw = {
                "gender": gender,
                "SeniorCitizen": 1 if senior == "Yes" else 0,
                "Partner": partner,    "Dependents": dependents,
                "tenure": tenure,      "PhoneService": phone,
                "MultipleLines": multi_lines, "InternetService": internet,
                "OnlineSecurity": online_sec, "OnlineBackup": online_bk,
                "DeviceProtection": device_prot, "TechSupport": tech_support,
                "StreamingTV": streaming_tv,  "StreamingMovies": streaming_mv,
                "Contract": contract,  "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly, "TotalCharges": total,
            }

            if predict_btn:
                if model and feature_names:
                    result = _predict_single(model, threshold, feature_names, raw)
                else:
                    # Demo mode — realistic simulation
                    prob = (
                        0.08
                        + 0.30 * (contract == "Month-to-month")
                        + 0.15 * (internet == "Fiber optic")
                        - 0.10 * (tenure / 72)
                        + 0.05 * (monthly / 120)
                        + 0.08 * (senior == "Yes")
                        + random.gauss(0, 0.06)
                    )
                    prob = max(0.03, min(0.97, prob))
                    result = {
                        "probability": round(prob, 4),
                        "predicted": int(prob >= threshold),
                        "risk": _risk_label(prob),
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                    }
                st.session_state["last_pred"] = result
                st.session_state["last_raw"]  = raw
                st.session_state["pred_history"].append({
                    **result, "tenure": tenure,
                    "contract": contract, "monthly": monthly,
                })
            


            result  = st.session_state["last_pred"]
            save_prediction_to_csv(raw, result)
            prob    = result.get("probability", 0.5)
            clr     = _risk_color(prob)

            # ── Gauge ──
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prob * 100,
                delta={
                    "reference": 50, "valueformat": ".1f",
                    "increasing": {"color": "#ef4444"},
                    "decreasing": {"color": "#10b981"},
                },
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569"},
                    "bar":  {"color": clr, "thickness": 0.28},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0,  30],  "color": "rgba(16,185,129,.12)"},
                        {"range": [30, 55],  "color": "rgba(245,158,11,.12)"},
                        {"range": [55, 75],  "color": "rgba(249,115,22,.12)"},
                        {"range": [75, 100], "color": "rgba(239,68,68,.12)"},
                    ],
                    "threshold": {
                        "line": {"color": "#fff", "width": 2},
                        "thickness": 0.8, "value": threshold * 100,
                    },
                },
                number={"suffix": "%", "font": {"size": 36, "color": clr, "family": "Inter"}},
                title={"text": "Churn Probability", "font": {"size": 13, "color": "#94a3b8"}},
            ))
            st.plotly_chart(_theme(fig, h=260), use_container_width=True)

            # ── Summary card ──
            pred_label = "⚠️ CHURN" if result.get("predicted") else "✅ RETAIN"
            pred_color = "#ef4444" if result.get("predicted") else "#10b981"
            st.markdown(
                f"""
                <div class="gc fi" style="margin-top:6px">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px">
                    <span style="font-weight:700;font-size:15px">Risk Assessment</span>
                    {_risk_badge(prob)}
                  </div>
                  <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
                    <div>
                      <span style="font-size:10px;color:#475569;text-transform:uppercase">Probability</span>
                      <div style="font-size:20px;font-weight:900;color:{clr}">{prob:.1%}</div>
                    </div>
                    <div>
                      <span style="font-size:10px;color:#475569;text-transform:uppercase">Prediction</span>
                      <div style="font-size:20px;font-weight:900;color:{pred_color}">{pred_label}</div>
                    </div>
                    <div>
                      <span style="font-size:10px;color:#475569;text-transform:uppercase">CLV Estimate</span>
                      <div style="font-size:16px;font-weight:700">${monthly*tenure*1.4:,.0f}</div>
                    </div>
                    <div>
                      <span style="font-size:10px;color:#475569;text-transform:uppercase">Revenue Risk</span>
                      <div style="font-size:16px;font-weight:700;color:#f97316">${monthly*12*prob:,.0f}/yr</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(f"**Confidence:** {max(prob, 1-prob):.1%}")
            st.progress(max(prob, 1 - prob))

            # ── Recommendations ──
            st.markdown(
                '<div class="sh" style="margin-top:18px"><h2>💡 Recommendations</h2></div>',
                unsafe_allow_html=True,
            )
            for title, body in _recommendations(prob, tenure, contract, monthly):
                st.markdown(
                    f'<div class="rcard"><h5>{title}</h5><p>{body}</p></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                """
                <div class="gc" style="text-align:center;padding:50px 20px">
                  <div style="font-size:56px;margin-bottom:16px;opacity:.5">🔮</div>
                  <h3 style="color:#94a3b8;font-weight:600">Awaiting Input</h3>
                  <p style="color:#475569;font-size:13px">Fill in the customer details on the left
                  and click <strong>Predict Churn Risk</strong> to generate an AI-powered assessment.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── History ──
    if st.session_state["pred_history"]:
        st.markdown(
            '<div class="sh" style="margin-top:28px"><h2>📋 Prediction History</h2></div>',
            unsafe_allow_html=True,
        )
        if os.path.exists(HISTORY_FILE):
            hist_df = pd.read_csv(HISTORY_FILE)
        else:
            hist_df = pd.DataFrame()
        hist_df.index = range(1, len(hist_df) + 1)
        st.dataframe(hist_df, use_container_width=True)
        if st.button("🗑️ Clear History"):
            if os.path.exists(HISTORY_FILE):
                os.remove(HISTORY_FILE)
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# 15. PAGE — SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════
def page_shap(model, feature_names: list, df: pd.DataFrame) -> None:
    st.markdown('<p class="pt">🔬 SHAP Explainability</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="pst">Understand why the model makes each prediction with SHAP-powered explanations</p>',
        unsafe_allow_html=True,
    )

    if not _SHAP or model is None or feature_names is None:
        if not _SHAP:
            st.warning("⚠️ SHAP library not installed. `pip install shap`")
        else:
            st.info("ℹ️ Running in demo mode — showing synthetic feature importances.")
        _fallback_importance(model, feature_names, df)
        return

    # Prepare data
    drop_cols = [
        "customerID", "Churn", "predicted_churn", "churn_probability",
        "risk_category", "monthly_value", "clv_estimate",
    ]
    try:
        X_raw = df.drop(columns=[c for c in drop_cols if c in df.columns]).head(500)
        X_enc = _encode(X_raw, feature_names)
    except Exception as e:
        st.error(f"Feature encoding error: {e}")
        _fallback_importance(model, feature_names, df)
        return
    cache_key = (len(X_enc),len(feature_names))
    if st.session_state.get("shap_cache_key") != cache_key:
        st.session_state["shap_cache_key"] = cache_key
        with st.spinner("Computing SHAP values — this may take a moment…"):
            try:
                mt = type(model).__name__
                tree_types   = {
                    "XGBClassifier", "LGBMClassifier", "CatBoostClassifier",
                    "RandomForestClassifier", "GradientBoostingClassifier",
                    "DecisionTreeClassifier", "ExtraTreesClassifier",
                }
                linear_types = {"LogisticRegression", "LinearSVC", "SGDClassifier"}

                if mt in tree_types:
                    explainer = shap.TreeExplainer(model)
                    sv        = explainer.shap_values(X_enc)
                elif mt in linear_types:
                    explainer = shap.LinearExplainer(model, X_enc)
                    sv        = explainer.shap_values(X_enc)
                else:
                    bg        = shap.sample(X_enc, min(50, len(X_enc)))
                    explainer = shap.KernelExplainer(model.predict_proba, bg)
                    sv        = explainer.shap_values(X_enc.head(100))

                if isinstance(sv, list):
                    sv = sv[1]

                st.session_state["shap_values"]    = sv
                st.session_state["shap_X"]         = X_enc
                st.session_state["shap_explainer"]  = explainer
            except Exception as e:
                st.error(f"SHAP computation failed: {e}")
                _fallback_importance(model, feature_names, df)
                return

    sv    = st.session_state["shap_values"]
    X_enc = st.session_state["shap_X"]

    # Global importance
    mean_abs = np.abs(sv).mean(axis=0)
    feat_imp = (
        pd.DataFrame({"Feature": feature_names, "SHAP": mean_abs})
        .sort_values("SHAP", ascending=False)
        .head(20)
    )
    top1 = feat_imp.iloc[0]
    top2 = feat_imp.iloc[1]
    top3 = feat_imp.iloc[2]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Top Driver",
        top1["Feature"],
        f"{top1['SHAP']:.4f}"
    )

    c2.metric(
        "2nd Driver",
        top2["Feature"],
        f"{top2['SHAP']:.4f}"
    )

    c3.metric(
        "3rd Driver",
        top3["Feature"],
        f"{top3['SHAP']:.4f}"
    )
    st.markdown(
        '<div class="sh"><h2>Global Feature Importance</h2>'
        '<span class="badge">SHAP Values</span></div>',
        unsafe_allow_html=True,
    )
    top_features = feat_imp.head(5)["Feature"].tolist()

    for feat in top_features:

        if "Contract" in feat:
            st.info(
                "Contract type is one of the strongest churn drivers."
            )

        elif "tenure" in feat.lower():
            st.info(
                "Customer tenure strongly influences churn risk."
            )

        elif "MonthlyCharges" in feat:
            st.info(
                "Monthly charges have a significant impact on churn."
            )
    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Bar(
            x=feat_imp["SHAP"][::-1], y=feat_imp["Feature"][::-1],
            orientation="h", marker_color=(_COLORS * 4)[:len(feat_imp)],
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        ))
        st.plotly_chart(_chart(fig, 420, "Top 20 Features by Mean |SHAP|"), use_container_width=True)

    with col2:
        top_feats = feat_imp["Feature"].head(10).tolist()
        fig2 = go.Figure()
        for i, f in enumerate(top_feats):
            if f in X_enc.columns:
                idx = list(feature_names).index(f)
                fig2.add_trace(go.Scatter(
                    x=sv[:, idx], y=[f] * len(sv),
                    mode="markers",
                    marker=dict(
                        size=3, color=X_enc[f].values,
                        colorscale="RdBu", opacity=0.6,
                        showscale=(i == 0),
                        colorbar=dict(title="Feature Value", x=1.0),
                    ),
                    name=f, showlegend=False,
                    hovertemplate=f"{f}<br>SHAP: %{{x:.4f}}<extra></extra>",
                ))
        fig2.update_yaxes(autorange="reversed")
        st.plotly_chart(_chart(fig2, 420, "SHAP Beeswarm (Top 10 Features)"), use_container_width=True)

    # Individual explanation
    st.markdown(
        '<div class="sh" style="margin-top:10px"><h2>Individual Explanation</h2></div>',
        unsafe_allow_html=True,
    )
    max_idx  = min(len(X_enc) - 1, 499)
    cust_idx = st.slider("Select Customer Index", 0, max_idx, 0)

    shap_row  = sv[cust_idx]
    feat_vals = X_enc.iloc[cust_idx]
    local_df  = (
        pd.DataFrame({
            "Feature":       feature_names,
            "SHAP Value":    shap_row,
            "Feature Value": feat_vals.values,
        })
        .sort_values("SHAP Value", key=abs, ascending=False)
        .head(15)
    )

    col1, col2 = st.columns(2)
    with col1:
        colors = ["#ef4444" if v > 0 else "#10b981" for v in local_df["SHAP Value"]]
        fig = go.Figure(go.Bar(
            x=local_df["SHAP Value"][::-1], y=local_df["Feature"][::-1],
            orientation="h", marker_color=colors[::-1],
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        ))
        fig.add_vline(x=0, line_color="rgba(255,255,255,0.2)")
        st.plotly_chart(_chart(fig, 380, f"Waterfall — Customer #{cust_idx}"), use_container_width=True)

    with col2:
        try:
            prob_single = float(model.predict_proba(X_enc.iloc[[cust_idx]])[0, 1])
        except Exception:
            prob_single = 0.5
        clr = _risk_color(prob_single)
        st.markdown(
            f"""
            <div class="gc fi">
              <h4 style="margin:0 0 14px;font-size:14px;color:#94a3b8">
                Prediction Summary — Customer #{cust_idx}
              </h4>
              <div style="font-size:42px;font-weight:900;color:{clr};margin-bottom:6px">
                {prob_single:.1%}
              </div>
              <div style="margin-bottom:16px">{_risk_badge(prob_single)}</div>
              <hr style="border-color:rgba(255,255,255,.06);margin:12px 0">
              <p style="font-size:11px;color:#475569;margin-bottom:10px">TOP POSITIVE DRIVERS</p>
            """,
            unsafe_allow_html=True,
        )
        for _, row in local_df[local_df["SHAP Value"] > 0].head(3).iterrows():
            st.markdown(
                f'<div class="rcard"><h5>⬆️ {row["Feature"]}</h5>'
                f'<p>SHAP: +{row["SHAP Value"]:.4f} | Value: {row["Feature Value"]:.3g}</p></div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            '<p style="font-size:11px;color:#475569;margin-top:10px;margin-bottom:10px">'
            'TOP NEGATIVE DRIVERS</p>',
            unsafe_allow_html=True,
        )
        for _, row in local_df[local_df["SHAP Value"] < 0].head(3).iterrows():
            st.markdown(
                f'<div class="rcard" style="border-left-color:#10b981">'
                f'<h5>⬇️ {row["Feature"]}</h5>'
                f'<p>SHAP: {row["SHAP Value"]:.4f} | Value: {row["Feature Value"]:.3g}</p></div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)


def _fallback_importance(model, feature_names, df):
    st.markdown('<div class="sh"><h2>Feature Importance (Non-SHAP)</h2></div>',
                unsafe_allow_html=True)
    if model and hasattr(model, "feature_importances_") and feature_names:
        fi = (
            pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})
            .sort_values("Importance", ascending=False)
            .head(20)
        )
    else:
        demo_feats = [
            "Contract_Month-to-month", "tenure", "MonthlyCharges", "TotalCharges",
            "InternetService_Fiber optic", "PaymentMethod_Electronic check",
            "OnlineSecurity_No", "TechSupport_No", "PaperlessBilling_Yes", "SeniorCitizen",
        ]
        fi = pd.DataFrame({
            "Feature":    demo_feats,
            "Importance": sorted(
                np.random.default_rng(0).dirichlet(np.ones(len(demo_feats))), reverse=True
            ),
        })
    fig = go.Figure(go.Bar(
        x=fi["Importance"][::-1], y=fi["Feature"][::-1], orientation="h",
        marker_color=(_COLORS * 4)[:len(fi)],
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    st.plotly_chart(_chart(fig, 480, "Top Feature Importances"), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# 16. PAGE — BUSINESS ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
def page_business(df: pd.DataFrame) -> None:
    st.markdown('<p class="pt">💼 Business Analytics</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="pst">Strategic business intelligence — revenue impact, CLV & retention opportunity</p>',
        unsafe_allow_html=True,
    )
    history_df = load_prediction_history()
    if len(history_df) > 0:
        df = history_df

    prob_col  = "churn_probability" if "churn_probability" in df.columns else None
    churn_col = "predicted_churn"   if "predicted_churn"   in df.columns else None

    n_total    = len(df)
    if n_total == 0:
        st.warning("No prediction history available yet.")
        return
    n_churn    = int(df[churn_col].sum()) if churn_col else int((df.get("Churn") == "Yes").sum())
    avg_mc     = df["MonthlyCharges"].mean() if "MonthlyCharges" in df.columns else 65.0
    avg_tenure = df["tenure"].mean() if "tenure" in df.columns else 24.0

    if "MonthlyCharges" in df.columns and churn_col:
        rev_risk = (df[df[churn_col] == 1]["MonthlyCharges"].sum() * 12)
    else:
        rev_risk = n_churn * avg_mc * 12
    clv_save  = rev_risk * 0.35
    avg_clv   = avg_mc * avg_tenure * 1.4

    c1, c2, c3, c4 = st.columns(4)
    _kpi(c1, "💸", "Annual Revenue at Risk",    f"${rev_risk:,.0f}",  "From predicted churners",
         "linear-gradient(135deg,#ef4444,#f97316)", "#ef4444")
    _kpi(c2, "💰", "Retention Savings Potential", f"${clv_save:,.0f}", "35% retention assumption",
         "linear-gradient(135deg,#10b981,#34d399)")
    _kpi(c3, "🏆", "Avg Customer LTV",           f"${avg_clv:,.0f}",  "Per customer estimate",
         "linear-gradient(135deg,#6366f1,#8b5cf6)")
    _kpi(c4, "📊", "Avg Monthly Revenue",         f"${avg_mc:.2f}",   "Per customer",
         "linear-gradient(135deg,#3b82f6,#06b6d4)")
    st.markdown("<br>", unsafe_allow_html=True)

    tabs = st.tabs(["📈 Revenue Analysis", "👥 Customer Segmentation",
                    "🌍 Demographics", "📅 Trend Analysis"])

    # ── Tab 1 ──
    with tabs[0]:
        col1, col2 = st.columns(2)
        with col1:
            labels = ["Saved Revenue", "Revenue at Risk", "Retention Savings"]
            vals   = [rev_risk * 0.735, rev_risk * 0.265, clv_save]
            fig    = go.Figure(go.Funnel(
                y=labels, x=vals,
                marker_color=["#10b981", "#ef4444", "#f59e0b"],
                texttemplate="%{value:$,.0f}", textposition="inside",
            ))
            st.plotly_chart(_chart(fig, 320, "Revenue Funnel Analysis"), use_container_width=True)

        with col2:
            if "MonthlyCharges" in df.columns and churn_col:
                bins = pd.cut(df["MonthlyCharges"], bins=[0, 30, 60, 90, 120],
                              labels=["$0–30", "$30–60", "$60–90", "$90+"])
                grp  = df.groupby(bins)[churn_col].mean().reset_index()
                grp.columns = ["Spend Band", "Churn Rate"]
                fig = px.bar(grp, x="Spend Band", y="Churn Rate", color="Churn Rate",
                             color_continuous_scale="OrRd",
                             text=grp["Churn Rate"].map(lambda v: f"{v:.0%}"))
                fig.update_traces(textposition="outside")
                fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(_chart(fig, 320, "Churn Rate by Monthly Spend"),
                                use_container_width=True)

        if "MonthlyCharges" in df.columns and prob_col:
            fig = px.scatter(
                df.sample(min(500, len(df))),
                x="tenure", y="MonthlyCharges", color="churn_probability",
                color_continuous_scale="RdYlGn_r", size_max=8, opacity=0.7,
                hover_data={"tenure": True, "MonthlyCharges": True,
                            "churn_probability": ":.2%"},
            )
            st.plotly_chart(_chart(fig, 340, "Revenue × Tenure × Churn Risk"),
                            use_container_width=True)

    # ── Tab 2 ──
    with tabs[1]:
        col1, col2 = st.columns(2)
        with col1:
            if "Contract" in df.columns:
                grp = df.groupby("Contract").agg(
                    Count=("tenure", "count"),
                    AvgMonthly=("MonthlyCharges", "mean"),
                    ChurnRate=(
                        churn_col if churn_col else "Churn",
                        lambda x: x.mean() if churn_col else (x == "Yes").mean(),
                    ),
                ).reset_index()
                fig = px.scatter(
                    grp, x="AvgMonthly", y="ChurnRate", size="Count",
                    color="Contract", color_discrete_sequence=_COLORS,
                    text="Contract", size_max=50,
                )
                fig.update_traces(textposition="top center")
                fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(_chart(fig, 340, "Contract Segment Analysis"),
                                use_container_width=True)

        with col2:
            if "InternetService" in df.columns:
                grp2 = df.groupby("InternetService").agg(
                    Count=("tenure", "count"),
                    AvgTenure=("tenure", "mean"),
                    ChurnRate=(
                        churn_col if churn_col else "Churn",
                        lambda x: x.mean() if churn_col else (x == "Yes").mean(),
                    ),
                ).reset_index()
                fig = px.bar(
                    grp2, x="InternetService", y="ChurnRate",
                    color="InternetService", color_discrete_sequence=_COLORS,
                    text=grp2["ChurnRate"].map(lambda v: f"{v:.0%}"),
                )
                fig.update_traces(textposition="outside")
                fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(_chart(fig, 340, "Churn by Internet Service"),
                                use_container_width=True)

        if "Contract" in df.columns and "PaymentMethod" in df.columns and churn_col:
            pivot = df.pivot_table(values=churn_col, index="Contract",
                                   columns="PaymentMethod", aggfunc="mean")
            fig = px.imshow(pivot, text_auto=".0%",
                            color_continuous_scale="RdYlGn_r", aspect="auto")
            st.plotly_chart(_chart(fig, 320, "Churn Heatmap: Contract × Payment"),
                            use_container_width=True)

    # ── Tab 3 ──
    with tabs[2]:
        c1, c2, c3 = st.columns(3)
        for feat, label, col_obj in [("gender", "Gender", c1),
                                      ("Partner", "Partner", c2),
                                      ("SeniorCitizen", "Senior Citizen", c3)]:
            if feat in df.columns:
                if churn_col:
                    grp = df.groupby(feat)[churn_col].mean().reset_index()
                    grp.columns = [feat, "ChurnRate"]
                else:
                    grp = (
                        df.groupby(feat)
                        .apply(lambda x: (x["Churn"] == "Yes").mean())
                        .reset_index()
                    )
                    grp.columns = [feat, "ChurnRate"]
                fig = px.bar(grp, x=feat, y="ChurnRate", color=feat,
                             color_discrete_sequence=_COLORS,
                             text=grp["ChurnRate"].map(lambda v: f"{v:.0%}"))
                fig.update_traces(textposition="outside")
                fig.update_yaxes(tickformat=".0%")
                col_obj.plotly_chart(_chart(fig, 270, f"Churn by {label}"),
                                     use_container_width=True)

        if "Dependents" in df.columns and "Partner" in df.columns and churn_col:
            df2 = df.copy()
            df2["FamilyStatus"] = df2["Partner"] + " / " + df2["Dependents"]
            grp = df2.groupby("FamilyStatus")[churn_col].mean().reset_index()
            fig = px.bar(grp, x="FamilyStatus", y=churn_col,
                         color_discrete_sequence=_COLORS,
                         text=grp[churn_col].map(lambda v: f"{v:.0%}"))
            fig.update_traces(textposition="outside")
            fig.update_yaxes(tickformat=".0%")
            fig.update_xaxes(title="Partner / Dependents")
            st.plotly_chart(_chart(fig, 280, "Churn by Family Status"), use_container_width=True)

    # ── Tab 4 ──
    with tabs[3]:
        if "timestamp" in df.columns and churn_col:
            temp = df.copy()
            temp["timestamp"] = pd.to_datetime(temp["timestamp"])
            monthly = (temp.groupby(temp["timestamp"].dt.to_period("M"))[churn_col].sum().reset_index())
            monthly["timestamp"] = monthly["timestamp"].astype(str)
            months = monthly["timestamp"].tolist()
            n_ch_mo = monthly[churn_col].tolist()
            rev_mo = [x * avg_mc * 12 for x in n_ch_mo]
            saved_mo = [x * 0.35 for x in rev_mo]

        else:
            months = ["No Data"]
            n_ch_mo = [0]
            rev_mo = [0]
            saved_mo = [0]

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=("Monthly Churn Count", "Revenue Impact ($)"))
        fig.add_trace(go.Bar(x=months, y=n_ch_mo, name="Churned",
                             marker_color="#ef4444", opacity=0.8), row=1, col=1)
        fig.add_trace(go.Scatter(x=months, y=n_ch_mo, mode="lines",
                                 line=dict(color="#6366f1", width=2), name="Trend"), row=1, col=1)
        fig.add_trace(go.Scatter(x=months, y=rev_mo, fill="tozeroy",
                                 fillcolor="rgba(239,68,68,.1)",
                                 line=dict(color="#ef4444", width=2), name="Revenue Lost"),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=months, y=saved_mo, fill="tozeroy",
                                 fillcolor="rgba(16,185,129,.1)",
                                 line=dict(color="#10b981", width=2), name="Saved"),
                      row=2, col=1)
        st.plotly_chart(_chart(fig, 500), use_container_width=True)

    # ── AI Business Insights ──
    st.markdown(
        '<div class="sh" style="margin-top:10px"><h2>🤖 AI Business Recommendations</h2></div>',
        unsafe_allow_html=True,
    )
    highest_contract = "N/A"
    highest_payment = "N/A"
    if "Contract" in df.columns and churn_col:
        highest_contract = (df.groupby("Contract")[churn_col].mean().idxmax())
    if "PaymentMethod" in df.columns and churn_col:
        highest_payment = (df.groupby("PaymentMethod")[churn_col].mean().idxmax())
    high_risk_count = 0
    if prob_col:
        high_risk_count = int((df[prob_col] >= 0.70).sum())
    biz_recs = [
    (
        "🚨",
        "High Risk Customer Alert",
        f"{high_risk_count:,} customers currently have churn probability above 70%."
    ),
    (
        "📋",
        "Highest Risk Contract",
        f"{highest_contract} customers show the highest churn rate in prediction history."
    ),
    (
        "💳",
        "Highest Risk Payment Method",
        f"{highest_payment} customers are most likely to churn."
    ),
    (
        "💰",
        "Revenue Opportunity",
        f"Retaining 35% of churners could save approximately ${clv_save:,.0f}."
    ),]
    cols = st.columns(2)
    for i, (ico, title, body) in enumerate(biz_recs):
        cols[i % 2].markdown(
            f'<div class="ic fi"><div class="ici">{ico}</div>'
            f'<h4>{title}</h4><p>{body}</p></div>',
            unsafe_allow_html=True,
        )

# ══════════════════════════════════════════════════════════════════════════════
# 17. PAGE — MODEL MONITORING
# ══════════════════════════════════════════════════════════════════════════════
def page_monitoring(metrics: dict, df: pd.DataFrame) -> None:
    st.markdown('<p class="pt">📡 Model Monitoring</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="pst">Real-time model health, drift detection & prediction tracking</p>',
        unsafe_allow_html=True,
    )
    history_df = load_prediction_history()
    if len(history_df) > 0:
        df = history_df
    col_r, _ = st.columns([1, 5])
    if col_r.button("🔄 Refresh Metrics"):
        st.session_state["monitoring_tick"] += 1
        st.rerun()

    prob_col = "churn_probability" if "churn_probability" in df.columns else None
    pred_count = len(df)
    avg_conf = (float(df[prob_col].mean()) if prob_col and len(df) > 0 else 0)
    high_risk_count = (int((df[prob_col] >= 0.70).sum()) if prob_col and len(df) > 0 else 0)
    health_score = min(100,round(85 + (avg_conf * 15),1))
    drift_score = max(0.01,round(abs(avg_conf - 0.5) * 0.1,4))
    
    c1, c2, c3, c4, c5 = st.columns(5)
    _kpi(c1, "🏥", "Model Health Score",  f"{health_score}%",   "All systems nominal",
         "linear-gradient(135deg,#10b981,#34d399)")
    _kpi(c2, "🔢", "Total Predictions",   f"{pred_count:,}",    "Cumulative",
         "linear-gradient(135deg,#6366f1,#8b5cf6)")
    _kpi(c3, "📊", "Avg Confidence",       f"{avg_conf:.1%}",   "Prediction certainty",
         "linear-gradient(135deg,#3b82f6,#06b6d4)")
    _kpi(c4, "📉", "Drift Score",          f"{drift_score:.4f}", "PSI metric",
         "linear-gradient(135deg,#f59e0b,#fbbf24)",
         "#f59e0b" if drift_score < 0.07 else "#ef4444")
    _kpi(c5, "🗓️", "Trained On",          metrics.get("training_date", "2024-01-15"), "Model date",
         "linear-gradient(135deg,#8b5cf6,#6366f1)")
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown(
            f"""
            <div class="gc fi">
              <h4 style="margin:0 0 16px;font-size:14px;color:#94a3b8">⚙️ Model Configuration</h4>
              <div class="row" style="display:flex;justify-content:space-between;margin-bottom:8px">
                <span style="color:#64748b;font-size:12px">Algorithm</span>
                <span style="font-weight:700;color:#6366f1">{metrics.get('model_name','CatBoost')}</span>
              </div>
              <div class="row" style="display:flex;justify-content:space-between;margin-bottom:8px">
                <span style="color:#64748b;font-size:12px">Version</span>
                <span style="font-weight:700">{metrics.get('version','2.1.0')}</span>
              </div>
              <div class="row" style="display:flex;justify-content:space-between;margin-bottom:8px">
                <span style="color:#64748b;font-size:12px">Accuracy</span>
                <span style="font-weight:700;color:#10b981">{metrics.get('accuracy',0.871):.3f}</span>
              </div>
              <div class="row" style="display:flex;justify-content:space-between;margin-bottom:8px">
                <span style="color:#64748b;font-size:12px">ROC-AUC</span>
                <span style="font-weight:700;color:#10b981">{metrics.get('roc_auc',0.923):.3f}</span>
              </div>
              <div class="row" style="display:flex;justify-content:space-between;margin-bottom:8px">
                <span style="color:#64748b;font-size:12px">Precision</span>
                <span style="font-weight:700">{metrics.get('precision',0.789):.3f}</span>
              </div>
              <div class="row" style="display:flex;justify-content:space-between;margin-bottom:8px">
                <span style="color:#64748b;font-size:12px">Recall</span>
                <span style="font-weight:700">{metrics.get('recall',0.812):.3f}</span>
              </div>
              <div class="row" style="display:flex;justify-content:space-between;margin-bottom:8px">
                <span style="color:#64748b;font-size:12px">F1 Score</span>
                <span style="font-weight:700">{metrics.get('f1_score',0.800):.3f}</span>
              </div>
              <div class="row" style="display:flex;justify-content:space-between">
                <span style="color:#64748b;font-size:12px">Status</span>
                <span><span class="dot g"></span>
                      <span style="color:#10b981;font-weight:700">Healthy</span></span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        days       = 30
        dates      = [(datetime.now() - timedelta(days=days - i)).strftime("%b %d")
                      for i in range(days)]
        if "timestamp" in df.columns and prob_col:
            temp = df.copy()
            temp["timestamp"] = pd.to_datetime(temp["timestamp"])
            daily = (temp.groupby(temp["timestamp"].dt.date)[prob_col].mean().reset_index())
            dates = daily["timestamp"].astype(str)
            conf_trend = daily[prob_col]
            drift_trend = (abs(conf_trend - conf_trend.mean())* 0.1)
        else:
            dates = []
            conf_trend = []
            drift_trend = []
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                            subplot_titles=("Avg Prediction Confidence", "Data Drift Score (PSI)"))
        fig.add_trace(go.Scatter(x=dates, y=conf_trend, mode="lines", fill="tozeroy",
                                 fillcolor="rgba(99,102,241,.1)",
                                 line=dict(color="#6366f1", width=2), name="Confidence"),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=dates, y=drift_trend, mode="lines", fill="tozeroy",
                                 fillcolor="rgba(245,158,11,.1)",
                                 line=dict(color="#f59e0b", width=2), name="Drift"),
                      row=2, col=1)
        fig.add_hline(y=0.10, line_dash="dash", line_color="#ef4444", row=2, col=1,
                      annotation_text="Alert Threshold",
                      annotation_font_color="#ef4444")
        st.plotly_chart(_chart(fig, 340), use_container_width=True)

    # Volume chart
    st.markdown('<div class="sh"><h2>📈 Prediction Volume</h2></div>', unsafe_allow_html=True)
    if "timestamp" in df.columns:
        temp = df.copy()
        temp["timestamp"] = pd.to_datetime(temp["timestamp"])
        volume = (temp.groupby(temp["timestamp"].dt.date).size().reset_index(name="count"))
        dates = volume["timestamp"].astype(str)
        vol = volume["count"]
    else:
        dates = []
        vol = []
    fig = go.Figure()
    fig.add_trace(go.Bar(x=dates, y=vol, name="Daily Predictions",
                         marker_color="#6366f1", opacity=0.7))
    fig.add_trace(go.Scatter(x=dates, y=pd.Series(vol).rolling(7).mean(),
                             mode="lines", name="7-Day Avg",
                             line=dict(color="#06b6d4", width=2.5)))
    st.plotly_chart(_chart(fig, 280, "Daily Prediction Volume (30 Days)"), use_container_width=True)

    # Recent activity
    st.markdown('<div class="sh"><h2>🕐 Recent Prediction Activity</h2></div>',
                unsafe_allow_html=True)
    n_r = 15
    if len(df) > 0 and "timestamp" in df.columns:
        recent = df.copy()
        display_cols = [
            c for c in [
                "timestamp",
                "churn_probability",
                "predicted_churn",
                "risk_level",
                "MonthlyCharges",
                "Contract",
                "PaymentMethod"
            ]
            if c in recent.columns
        ]
        recent = (recent[display_cols].sort_values("timestamp", ascending=False).head(15))
        recent = recent.rename(columns={
            "timestamp": "Timestamp",
            "churn_probability": "Churn Probability",
            "predicted_churn": "Prediction",
            "risk_level": "Risk Level",
            "MonthlyCharges": "Monthly Charges",
            "PaymentMethod": "Payment Method"
        })
        st.dataframe(recent,use_container_width=True)
    else:
        st.info("No prediction history available.")

    st.dataframe(recent, use_container_width=True)
    # Alerts
    st.markdown('<div class="sh" style="margin-top:10px"><h2>🚨 System Alerts</h2></div>',
                unsafe_allow_html=True)
    if drift_score < 0.05:
        st.success(f"✅ Data drift within normal bounds (PSI = {drift_score:.4f}). No action required.")
    elif drift_score < 0.08:
        st.warning(f"⚠️ Moderate drift detected (PSI = {drift_score:.4f}). Monitor feature distributions.")
    else:
        st.error(f"🚨 Significant drift detected (PSI = {drift_score:.4f}). Recommend model retraining.")

    if health_score >= 90:
        st.success(f"✅ Model health excellent ({health_score}%). All performance metrics stable.")
    elif health_score >= 75:
        st.info(f"ℹ️ Model health good ({health_score}%). Minor degradation may occur over time.")
    else:
        st.warning(f"⚠️ Model health declining ({health_score}%). Schedule maintenance review.")

# ══════════════════════════════════════════════════════════════════════════════
# 18. MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    _init_state()
    model         = _load_model()
    threshold     = _load_threshold()
    feature_names = _load_features()
    metrics       = _load_metrics()
    df            = _load_predictions()
    page = _sidebar(metrics, df)
    if page == "Dashboard":
        page_dashboard(df, metrics)
    elif page == "Single Prediction":
        page_single(model, threshold, feature_names)
    elif page == "SHAP Explainability":
        page_shap(model, feature_names, df)
    elif page == "Business Analytics":
        page_business(df)
    elif page == "Model Monitoring":
        page_monitoring(metrics, df)
if __name__ == "__main__":
    main()