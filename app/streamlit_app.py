"""
GoMav_FMD  --  Fractal Malware Detector
Streamlit Dashboard  |  Anthropic-Inspired UI

Launch:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from scipy.stats import linregress

# -- project imports ----------------------------------------------------------
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.binary_to_image import binary_to_grayscale
from src.config import DBC_SCALES, FEATURE_COLUMNS, MODEL_PATH, SCALER_PATH
from src.fractal_features import extract_all_features

# =============================================================================
#  Page config
# =============================================================================
st.set_page_config(
    page_title="GoMav FMD",
    page_icon="https://em-content.zobj.net/source/apple/391/shield_1f6e1-fe0f.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
#  Session state defaults
# =============================================================================
for key, default in {
    "scan_history": [],
    "active_tab": "upload",
    "animation_done": False,
    "nav_view": "Scan",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

model_ready = MODEL_PATH.exists() and SCALER_PATH.exists()

# =============================================================================
#  Giant CSS block -- Anthropic look & feel
# =============================================================================
st.markdown(
    """
<style>
/* ---- Fonts ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Source+Serif+4:ital,opsz,wght@0,8..60,300;0,8..60,400;0,8..60,600;1,8..60,400&family=JetBrains+Mono:wght@400;500&display=swap');

/* ---- Anthropic palette ---- */
:root {
    --bg:          #F5F0E8;
    --bg-alt:      #EDE7DB;
    --bg-card:     #FFFFFF;
    --text:        #1A1915;
    --text-dim:    #76746D;
    --text-muted:  #9C9A93;
    --border:      #DDD8CC;
    --border-hover:#C8C1B2;
    --accent:      #C96442;
    --accent-soft: #D9845F;
    --safe:        #3A7D53;
    --safe-bg:     #E8F3EC;
    --danger:      #B53D2C;
    --danger-bg:   #FAEAE7;
    --radius:      14px;
    --radius-sm:   10px;
    --shadow:      0 1px 3px rgba(26,25,21,0.06), 0 6px 16px rgba(26,25,21,0.04);
    --shadow-hover:0 2px 8px rgba(26,25,21,0.10), 0 12px 28px rgba(26,25,21,0.07);
    --transition:  0.22s cubic-bezier(0.4,0,0.2,1);
}

/* ---- Global canvas ---- */
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Inter', -apple-system, system-ui, sans-serif !important;
}

/* ---- Hide Streamlit chrome ---- */
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu, footer {
    display: none !important;
}

/* ---- Main container ---- */
.block-container {
    max-width: 1200px !important;
    padding: 2.5rem 2.5rem 4rem !important;
}

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    background: var(--bg-alt) !important;
    border-right: 1px solid var(--border) !important;
}

/* ============================================================
   COMPONENTS
   ============================================================ */

/* -- Top bar -- */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.6rem 0 1.6rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2.5rem;
}
.topbar-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}
.topbar-logo {
    width: 32px; height: 32px;
    background: var(--accent);
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    color: #fff; font-weight: 700; font-size: 15px;
}
.topbar-name {
    font-weight: 700;
    font-size: 1.05rem;
    letter-spacing: -0.02em;
    color: var(--text);
}
.topbar-name span { color: var(--text-dim); font-weight: 400; }
.topbar-pills {
    display: flex; gap: 0.4rem;
}
.topbar-pill {
    font-size: 0.78rem;
    font-weight: 500;
    padding: 0.32rem 0.85rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text-dim);
    cursor: pointer;
    transition: all var(--transition);
    text-decoration: none;
    user-select: none;
}
.topbar-pill:hover {
    border-color: var(--accent);
    color: var(--accent);
    background: var(--bg-alt);
}
.topbar-pill.active {
    background: var(--accent);
    color: #FFFFFF;
    border-color: var(--accent);
}
.topbar-status {
    display: flex; align-items: center; gap: 0.45rem;
    font-size: 0.8rem; font-weight: 500; color: var(--text-dim);
}
.topbar-status .dot {
    width: 7px; height: 7px; border-radius: 50%;
    animation: pulse 2.5s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%      { opacity: 0.4; }
}

/* -- Hero -- */
.hero {
    max-width: 780px;
    margin-bottom: 2.5rem;
}
.hero h1 {
    font-family: 'Source Serif 4', Georgia, serif;
    font-weight: 400;
    font-size: 2.6rem;
    line-height: 1.18;
    letter-spacing: -0.025em;
    color: var(--text);
    margin: 0 0 1rem;
}
.hero h1 strong {
    font-weight: 600;
    background: linear-gradient(135deg, var(--accent), #E8A87C);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero p {
    font-size: 1.08rem;
    line-height: 1.65;
    color: var(--text-dim);
    max-width: 640px;
}

/* -- Cards -- */
.acard {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem 1.6rem;
    box-shadow: var(--shadow);
    transition: all var(--transition);
    position: relative;
    overflow: hidden;
}
.acard::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent), transparent);
    opacity: 0;
    transition: opacity var(--transition);
}
.acard:hover {
    border-color: var(--border-hover);
    box-shadow: var(--shadow-hover);
    transform: translateY(-2px);
}
.acard:hover::before { opacity: 1; }

.acard-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.9rem;
}
.acard-icon {
    width: 36px; height: 36px;
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px;
    flex-shrink: 0;
}
.acard-title {
    font-weight: 600;
    font-size: 1rem;
    letter-spacing: -0.01em;
    color: var(--text);
}
.acard-body {
    font-size: 0.9rem;
    line-height: 1.6;
    color: var(--text-dim);
    margin-bottom: 1.1rem;
}
.acard-meta {
    display: flex;
    justify-content: space-between;
    padding: 0.55rem 0;
    border-top: 1px solid #F0ECE4;
    font-size: 0.82rem;
}
.acard-meta-label { font-weight: 500; color: var(--text); }
.acard-meta-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--text-muted);
}
.acard-tag {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    margin-top: 0.6rem;
}

/* -- Verdict banners -- */
.verdict-banner {
    border-radius: var(--radius);
    padding: 1.4rem 1.8rem;
    margin: 0.5rem 0 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    animation: slideInUp 0.5s ease-out;
}
.verdict-safe {
    background: var(--safe-bg);
    border: 1px solid #B8D9C5;
}
.verdict-danger {
    background: var(--danger-bg);
    border: 1px solid #E0B5AD;
}
.verdict-left {}
.verdict-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.75;
    margin-bottom: 0.15rem;
}
.verdict-title {
    font-family: 'Source Serif 4', Georgia, serif;
    font-size: 1.7rem;
    font-weight: 600;
    letter-spacing: -0.015em;
}
.verdict-safe .verdict-eyebrow,
.verdict-safe .verdict-title { color: var(--safe); }
.verdict-danger .verdict-eyebrow,
.verdict-danger .verdict-title { color: var(--danger); }
.verdict-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.88rem;
    font-weight: 500;
    padding: 0.4rem 1rem;
    border-radius: 999px;
    background: rgba(255,255,255,0.75);
    backdrop-filter: blur(4px);
}
.verdict-safe .verdict-badge  { color: var(--safe); }
.verdict-danger .verdict-badge { color: var(--danger); }

/* -- Section headers -- */
.section-eyebrow {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--accent);
    margin-bottom: 0.25rem;
}
.section-title {
    font-family: 'Source Serif 4', Georgia, serif;
    font-size: 1.45rem;
    font-weight: 400;
    color: var(--text);
    margin-bottom: 1rem;
}

/* -- Metric tiles -- */
[data-testid="stMetric"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    padding: 1rem 1.15rem !important;
    box-shadow: var(--shadow) !important;
    transition: all var(--transition) !important;
}
[data-testid="stMetric"]:hover {
    box-shadow: var(--shadow-hover) !important;
    transform: translateY(-1px);
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
    color: var(--text-dim) !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
}
[data-testid="stMetricValue"] {
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.3rem !important;
}

/* -- File uploader -- */
[data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 1.4rem !important;
    box-shadow: var(--shadow) !important;
    transition: all var(--transition) !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
    box-shadow: var(--shadow-hover) !important;
}
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label p,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploaderDropzoneInstructions"] div,
[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: var(--text) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--text-dim) !important;
}
[data-testid="stFileUploader"] section {
    background: var(--bg) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius-sm) !important;
    padding: 1.2rem !important;
    transition: border-color var(--transition) !important;
}
[data-testid="stFileUploader"] section:hover {
    border-color: var(--accent) !important;
}
[data-testid="stFileUploader"] button {
    background: var(--accent) !important;
    color: #FFFFFF !important;
    border-radius: 999px !important;
    border: none !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.5rem 1.3rem !important;
    transition: all var(--transition) !important;
    letter-spacing: 0.01em !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
[data-testid="stFileUploader"] button:hover {
    background: #B55838 !important;
    transform: scale(1.02);
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
[data-testid="stFileUploader"] button span,
[data-testid="stFileUploader"] button p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFileData"] small {
    color: var(--text) !important;
}

/* -- Expander -- */
[data-testid="stExpander"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow) !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: var(--text) !important;
    font-weight: 500 !important;
}

/* -- Tabs -- */
[data-testid="stTabs"] button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    color: var(--text-dim) !important;
    padding: 0.6rem 1.2rem !important;
    border-radius: var(--radius-sm) var(--radius-sm) 0 0 !important;
    transition: all var(--transition) !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}
[data-testid="stTabs"] button:hover {
    color: var(--text) !important;
    background: var(--bg-alt) !important;
}

/* -- Dataframe -- */
[data-testid="stDataFrame"] {
    border-radius: var(--radius-sm) !important;
    overflow: hidden !important;
}

/* -- Animations -- */
@keyframes slideInUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
    from { opacity: 0; }
    to   { opacity: 1; }
}
.animate-in {
    animation: slideInUp 0.45s ease-out both;
}
.animate-fade {
    animation: fadeIn 0.5s ease-out both;
}

/* -- Footer -- */
.app-footer {
    text-align: center;
    padding: 2rem 0 1rem;
    font-size: 0.78rem;
    color: var(--text-muted);
    border-top: 1px solid var(--border);
    margin-top: 3rem;
}
.app-footer a { color: var(--accent); text-decoration: none; }
.app-footer a:hover { text-decoration: underline; }

/* -- Scan progress -- */
.scan-bar-outer {
    width: 100%; height: 6px;
    background: var(--bg-alt);
    border-radius: 3px;
    overflow: hidden;
    margin: 0.6rem 0;
}
.scan-bar-inner {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), #E8A87C);
    border-radius: 3px;
    transition: width 0.3s ease;
}

/* -- Global Streamlit buttons -- */
.stButton > button,
.stDownloadButton > button,
[data-testid="stBaseButton-secondary"] {
    background: var(--bg-card) !important;
    color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 999px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.5rem 1.5rem !important;
    letter-spacing: 0.01em !important;
    box-shadow: var(--shadow) !important;
    transition: all 0.22s cubic-bezier(0.4,0,0.2,1) !important;
    cursor: pointer !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stBaseButton-secondary"]:hover {
    background: var(--bg-alt) !important;
    border-color: var(--accent) !important;
    color: var(--accent) !important;
    -webkit-text-fill-color: var(--accent) !important;
    box-shadow: var(--shadow-hover) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active,
.stDownloadButton > button:active {
    transform: translateY(0px) !important;
}

/* Primary buttons (active nav, main CTA) */
[data-testid="stBaseButton-primary"] {
    background: var(--accent) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.5rem 1.5rem !important;
    box-shadow: 0 1px 3px rgba(201,100,66,0.25) !important;
    transition: all 0.22s cubic-bezier(0.4,0,0.2,1) !important;
    cursor: pointer !important;
}
[data-testid="stBaseButton-primary"]:hover {
    background: #B55838 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(201,100,66,0.35) !important;
    transform: translateY(-1px) !important;
}
[data-testid="stBaseButton-primary"] span,
[data-testid="stBaseButton-primary"] p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.stButton > button span,
.stButton > button p,
.stDownloadButton > button span,
.stDownloadButton > button p {
    color: inherit !important;
    -webkit-text-fill-color: inherit !important;
}

/* -- Uploader dropzone text full visibility fix -- */
[data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploaderDropzone"] button span,
[data-testid="stFileUploaderDropzone"] span[data-testid="stMarkdownContainer"],
[data-testid="stFileUploaderDropzone"] p {
    color: var(--text) !important;
}
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
[data-testid="stFileUploaderDropzone"] small {
    color: var(--text-dim) !important;
}

hr { border-color: var(--border) !important; }
</style>
""",
    unsafe_allow_html=True,
)

# =============================================================================
#  Top navigation bar  (native Streamlit buttons so they actually work)
# =============================================================================
status_color = "#3A7D53" if model_ready else "#D97757"
status_label = "Model Active" if model_ready else "No Model"

st.markdown(
    f"""
<div class="topbar">
    <div class="topbar-brand">
        <div class="topbar-logo">G</div>
        <div class="topbar-name">GoMav <span>FMD</span></div>
    </div>
    <div class="topbar-status">
        <span class="dot" style="background:{status_color};"></span>
        {status_label}
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# Real clickable navigation using Streamlit columns + buttons
nav1, nav2, nav3, nav_spacer = st.columns([1, 1, 1, 5])
with nav1:
    if st.button("Scan", use_container_width=True, type="primary" if st.session_state.nav_view == "Scan" else "secondary"):
        st.session_state.nav_view = "Scan"
        st.rerun()
with nav2:
    if st.button("Methodology", use_container_width=True, type="primary" if st.session_state.nav_view == "Methodology" else "secondary"):
        st.session_state.nav_view = "Methodology"
        st.rerun()
with nav3:
    if st.button("History", use_container_width=True, type="primary" if st.session_state.nav_view == "History" else "secondary"):
        st.session_state.nav_view = "History"
        st.rerun()

st.markdown("<div style='margin-bottom:1.5rem;'></div>", unsafe_allow_html=True)

# =============================================================================
#  VIEW: Scan  (Hero + Upload + Analysis with images shown directly)
# =============================================================================
if st.session_state.nav_view == "Scan":
    st.markdown(
        """
    <div class="hero animate-in">
        <h1><strong>Fractal malware detection</strong> that sees
        structure invisible to signatures.</h1>
        <p>Upload any executable. GoMav maps its byte stream into a grayscale
        surface, measures geometric roughness with Differential Box-Counting,
        and classifies the binary — without ever running it.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Drop a binary to scan (.exe, .dll, .bin, .sys, .dat, .so, .dylib)",
        type=["exe", "dll", "bin", "sys", "dat", "so", "dylib"],
        help="Purely static -- zero code execution.",
    )

    if uploaded is not None:
        # -- animated scanning progress --
        progress_placeholder = st.empty()

        for pct in range(0, 101, 5):
            stage = (
                "Reading byte stream..."
                if pct < 30
                else "Computing fractal geometry..."
                if pct < 60
                else "Extracting texture features..."
                if pct < 85
                else "Running classifier..."
            )
            progress_placeholder.markdown(
                f"""
    <div class="acard" style="padding:1rem 1.4rem;margin-bottom:0;">
        <div style="display:flex;justify-content:space-between;font-size:0.82rem;
                    font-weight:500;color:var(--text-dim);margin-bottom:0.3rem;">
            <span>{stage}</span>
            <span style="font-family:'JetBrains Mono',monospace;color:var(--accent);">{pct}%</span>
        </div>
        <div class="scan-bar-outer">
            <div class="scan-bar-inner" style="width:{pct}%;"></div>
        </div>
    </div>
    """,
                unsafe_allow_html=True,
            )
            time.sleep(0.025)

        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded.name}") as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = Path(tmp.name)

        try:
            image = binary_to_grayscale(tmp_path)
            features = extract_all_features(image)

            # finish progress
            progress_placeholder.markdown(
                """
    <div class="acard" style="padding:1rem 1.4rem;margin-bottom:0;">
        <div style="display:flex;justify-content:space-between;font-size:0.82rem;
                    font-weight:500;color:var(--safe);margin-bottom:0.3rem;">
            <span>Analysis complete</span>
            <span style="font-family:'JetBrains Mono',monospace;">100%</span>
        </div>
        <div class="scan-bar-outer">
            <div class="scan-bar-inner" style="width:100%;background:var(--safe);"></div>
        </div>
    </div>
    """,
                unsafe_allow_html=True,
            )

            # ── Verdict ─────────────────────────────────────────────────
            prob = None
            label = None
            if model_ready:
                import joblib

                model = joblib.load(MODEL_PATH)
                scaler = joblib.load(SCALER_PATH)
                available = [c for c in FEATURE_COLUMNS if c in features]
                X = np.array([[features[c] for c in available]])
                X_scaled = scaler.transform(X)
                prob = float(model.predict_proba(X_scaled)[0, 1])
                label = int(model.predict(X_scaled)[0])

                verdict_title = (
                    "Malicious Signature Detected"
                    if label == 1
                    else "Benign Structural Profile"
                )
                banner_cls = "verdict-danger" if label == 1 else "verdict-safe"

                st.markdown(
                    f"""
    <div class="verdict-banner {banner_cls} animate-in">
        <div class="verdict-left">
            <div class="verdict-eyebrow">Classification Verdict</div>
            <div class="verdict-title">{verdict_title}</div>
        </div>
        <div class="verdict-badge">P(malware) = {prob:.2%}</div>
    </div>
    """,
                    unsafe_allow_html=True,
                )

                # save to history
                st.session_state.scan_history.append(
                    {
                        "file": uploaded.name,
                        "verdict": "MALWARE" if label == 1 else "BENIGN",
                        "confidence": f"{prob:.2%}",
                        "fractal_dim": f"{features['dbc_fractal_dim']:.4f}",
                        "entropy": f"{features['shannon_entropy']:.4f}",
                    }
                )
            else:
                st.warning(
                    "No trained model found. Run `python -m src.train` first."
                )

            # ── Visual Inspection Grid (image + graph side by side) ──────
            st.markdown(
                '<div class="section-eyebrow">Visual Inspection</div>'
                '<div class="section-title">Byte-Map & Fractal Geometry</div>',
                unsafe_allow_html=True,
            )

            col1, col2 = st.columns(2, gap="large")

            # -- LEFT: Grayscale byte-map --
            with col1:
                st.markdown(
                    '<div class="section-eyebrow">Stage 01 -- Byte Topology</div>'
                    '<div class="section-title">2-D Grayscale Byte-Map</div>',
                    unsafe_allow_html=True,
                )
                fig1, ax1 = plt.subplots(figsize=(6, 5.2), facecolor="#FFFFFF")
                ax1.set_facecolor("#FAF8F3")
                ax1.imshow(image, cmap="gray", aspect="auto", interpolation="nearest")
                ax1.set_title(
                    f"{uploaded.name}  ({image.shape[0]} x {image.shape[1]} px)",
                    fontsize=11, color="#1A1915", fontweight=500, pad=10,
                )
                ax1.set_xlabel("Byte offset (column)", fontsize=9, color="#76746D")
                ax1.set_ylabel("Row index", fontsize=9, color="#76746D")
                ax1.tick_params(colors="#76746D", labelsize=8)
                for spine in ax1.spines.values():
                    spine.set_edgecolor("#DDD8CC")
                st.pyplot(fig1)
                plt.close(fig1)

            # -- RIGHT: DBC log-log regression --
            with col2:
                st.markdown(
                    '<div class="section-eyebrow">Stage 02 -- Scale Invariance</div>'
                    '<div class="section-title">DBC Log-Log Regression</div>',
                    unsafe_allow_html=True,
                )

                img_f = image.astype(np.float64)
                H_img, W_img = img_f.shape
                M_img = max(H_img, W_img)
                G_img = 256
                valid_scales = [s for s in DBC_SCALES if s <= min(H_img, W_img)]

                log_inv, log_n = [], []
                for s in valid_scales:
                    nr, nc = H_img // s, W_img // s
                    if nr == 0 or nc == 0:
                        continue
                    cropped = img_f[: nr * s, : nc * s]
                    blocks = cropped.reshape(nr, s, nc, s).transpose(0, 2, 1, 3)
                    bmin = blocks.reshape(nr, nc, -1).min(axis=2)
                    bmax = blocks.reshape(nr, nc, -1).max(axis=2)
                    s_z = G_img * s / M_img
                    nb = np.floor((bmax - bmin) / s_z).astype(np.int64) + 1
                    total = int(nb.sum())
                    if total > 0:
                        log_inv.append(np.log(1.0 / s))
                        log_n.append(np.log(total))

                D = features["dbc_fractal_dim"]
                R2 = features["dbc_r_squared"]

                fig2, ax2 = plt.subplots(figsize=(6, 5.2), facecolor="#FFFFFF")
                ax2.set_facecolor("#FAF8F3")
                if log_inv:
                    ax2.scatter(
                        log_inv, log_n, c="#1A1915", s=60, zorder=3,
                        edgecolors="#C8C1B2", linewidths=0.8, label="Grid box counts",
                    )
                    xs = np.linspace(min(log_inv), max(log_inv), 100)
                    slope, intercept, _, _, _ = linregress(log_inv, log_n)
                    ax2.plot(
                        xs, slope * xs + intercept, "--", c="#C96442", linewidth=2.4,
                        label=f"Slope D = {D:.3f}  (R-sq = {R2:.3f})",
                    )
                    ax2.legend(
                        frameon=True, facecolor="#FFFFFF",
                        edgecolor="#DDD8CC", fontsize=9,
                    )
                ax2.set_xlabel("log(1 / s)", fontsize=9, color="#76746D")
                ax2.set_ylabel("log(N)", fontsize=9, color="#76746D")
                ax2.set_title(
                    "Multi-Scale Surface Roughness Fit",
                    fontsize=11, color="#1A1915", fontweight=500, pad=10,
                )
                ax2.grid(True, color="#EDE7DB", linestyle="-", linewidth=0.7)
                ax2.tick_params(colors="#76746D", labelsize=8)
                for spine in ax2.spines.values():
                    spine.set_edgecolor("#DDD8CC")
                st.pyplot(fig2)
                plt.close(fig2)

            # ── Key Metrics Row ──────────────────────────────────────────
            st.markdown("---")
            st.markdown(
                '<div class="section-eyebrow">Stage 03 -- Extracted Signature</div>'
                '<div class="section-title">Key Metrics at a Glance</div>',
                unsafe_allow_html=True,
            )
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Fractal Dim (D)", f"{features['dbc_fractal_dim']:.4f}")
            m2.metric("R-squared", f"{features['dbc_r_squared']:.4f}")
            m3.metric("Shannon Entropy", f"{features['shannon_entropy']:.4f}")
            m4.metric("Byte Mean", f"{features['byte_mean']:.1f}")
            m5.metric(
                "GLCM Correlation",
                f"{features.get('glcm_correlation_d1', 0.0):.4f}",
            )

            # ── Detailed tabs (Feature Table, Radar, What-If) ────────────
            tab_features, tab_radar = st.tabs(
                ["Feature Table", "Threat Radar & What-If"]
            )

            with tab_features:
                feat_records = []
                for k, v in features.items():
                    if k.startswith("dbc"):
                        cat = "Fractal"
                    elif k.startswith("glcm"):
                        cat = "GLCM Texture"
                    elif k.startswith("shannon"):
                        cat = "Information Theory"
                    else:
                        cat = "Byte Statistics"
                    feat_records.append(
                        {"Category": cat, "Feature": k, "Value": f"{v:.6f}"}
                    )
                feat_df = pd.DataFrame(feat_records)
                st.dataframe(
                    feat_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Category": st.column_config.TextColumn(width="small"),
                        "Feature": st.column_config.TextColumn(width="medium"),
                        "Value": st.column_config.TextColumn(width="small"),
                    },
                )
                csv_data = feat_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download features as CSV",
                    csv_data,
                    file_name=f"{uploaded.name}_features.csv",
                    mime="text/csv",
                )

            with tab_radar:
                st.markdown(
                    '<div class="section-eyebrow">Interactive Analysis</div>'
                    '<div class="section-title">Threat Signal Radar</div>',
                    unsafe_allow_html=True,
                )

                radar_labels = [
                    "Fractal Dim", "Entropy", "Byte Std",
                    "GLCM Contrast", "GLCM Correlation",
                ]
                raw_vals = [
                    features["dbc_fractal_dim"],
                    features["shannon_entropy"],
                    features["byte_std"],
                    features.get("glcm_contrast_d1", 0),
                    features.get("glcm_correlation_d1", 0),
                ]
                norm_bounds = [
                    (2.0, 3.0), (0.0, 8.0), (0.0, 128.0),
                    (0.0, 15000), (0.0, 1.0),
                ]
                norm_vals = [
                    max(0.0, min(1.0, (v - lo) / (hi - lo)))
                    for v, (lo, hi) in zip(raw_vals, norm_bounds)
                ]

                n_axes = len(radar_labels)
                angle_step = 2 * math.pi / n_axes
                cx, cy, radius = 200, 200, 160

                svg_parts = [
                    '<svg viewBox="0 0 400 420" xmlns="http://www.w3.org/2000/svg" '
                    'style="max-width:450px;margin:auto;display:block;font-family:Inter,sans-serif;">'
                ]
                for ring in [0.25, 0.5, 0.75, 1.0]:
                    r = radius * ring
                    pts = " ".join(
                        f"{cx + r * math.cos(-math.pi/2 + i*angle_step):.1f},"
                        f"{cy + r * math.sin(-math.pi/2 + i*angle_step):.1f}"
                        for i in range(n_axes)
                    )
                    svg_parts.append(
                        f'<polygon points="{pts}" fill="none" stroke="#DDD8CC" stroke-width="0.8"/>'
                    )
                for i in range(n_axes):
                    a = -math.pi / 2 + i * angle_step
                    svg_parts.append(
                        f'<line x1="{cx}" y1="{cy}" '
                        f'x2="{cx + radius * math.cos(a):.1f}" '
                        f'y2="{cy + radius * math.sin(a):.1f}" '
                        f'stroke="#DDD8CC" stroke-width="0.8"/>'
                    )

                fill_color = (
                    "rgba(201,100,66,0.22)"
                    if (prob is not None and prob > 0.5)
                    else "rgba(58,125,83,0.22)"
                )
                stroke_color = "#C96442" if (prob is not None and prob > 0.5) else "#3A7D53"

                data_pts = " ".join(
                    f"{cx + radius * nv * math.cos(-math.pi/2 + i*angle_step):.1f},"
                    f"{cy + radius * nv * math.sin(-math.pi/2 + i*angle_step):.1f}"
                    for i, nv in enumerate(norm_vals)
                )
                svg_parts.append(
                    f'<polygon points="{data_pts}" fill="{fill_color}" '
                    f'stroke="{stroke_color}" stroke-width="2"/>'
                )

                for i, (nv, lbl, rv) in enumerate(zip(norm_vals, radar_labels, raw_vals)):
                    a = -math.pi / 2 + i * angle_step
                    r = radius * nv
                    dx, dy = cx + r * math.cos(a), cy + r * math.sin(a)
                    svg_parts.append(
                        f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="5" '
                        f'fill="{stroke_color}" stroke="#fff" stroke-width="2">'
                        f'<title>{lbl}: {rv:.4f}</title></circle>'
                    )
                    lx = cx + (radius + 25) * math.cos(a)
                    ly = cy + (radius + 25) * math.sin(a)
                    anchor = "start" if math.cos(a) > 0.3 else ("end" if math.cos(a) < -0.3 else "middle")
                    svg_parts.append(
                        f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
                        f'dominant-baseline="middle" font-size="11" fill="#76746D" '
                        f'font-weight="500">{lbl}</text>'
                    )

                svg_parts.append("</svg>")
                st.markdown(
                    f'<div class="acard" style="padding:1.5rem;">{"".join(svg_parts)}</div>',
                    unsafe_allow_html=True,
                )

                # What-If Explorer
                st.markdown("---")
                st.markdown(
                    '<div class="section-eyebrow">What-If Explorer</div>'
                    '<div class="section-title">Adjust features and see how the model reacts</div>',
                    unsafe_allow_html=True,
                )

                if model_ready:
                    import joblib

                    wi_model = joblib.load(MODEL_PATH)
                    wi_scaler = joblib.load(SCALER_PATH)

                    wi_cols = st.columns(3)
                    with wi_cols[0]:
                        wi_fractal = st.slider(
                            "Fractal Dimension",
                            2.0, 3.0, float(features["dbc_fractal_dim"]), step=0.01,
                        )
                        wi_entropy = st.slider(
                            "Shannon Entropy",
                            0.0, 8.0, float(features["shannon_entropy"]), step=0.01,
                        )
                    with wi_cols[1]:
                        wi_mean = st.slider(
                            "Byte Mean",
                            0.0, 255.0, float(features["byte_mean"]), step=0.5,
                        )
                        wi_std = st.slider(
                            "Byte Std Dev",
                            0.0, 128.0, float(features["byte_std"]), step=0.5,
                        )
                    with wi_cols[2]:
                        wi_contrast = st.slider(
                            "GLCM Contrast (d1)",
                            0.0, 20000.0, float(features.get("glcm_contrast_d1", 0)), step=10.0,
                        )
                        wi_corr = st.slider(
                            "GLCM Correlation (d1)",
                            0.0, 1.0, float(features.get("glcm_correlation_d1", 0)), step=0.01,
                        )

                    wi_features = dict(features)
                    wi_features["dbc_fractal_dim"] = wi_fractal
                    wi_features["shannon_entropy"] = wi_entropy
                    wi_features["byte_mean"] = wi_mean
                    wi_features["byte_std"] = wi_std
                    wi_features["glcm_contrast_d1"] = wi_contrast
                    wi_features["glcm_correlation_d1"] = wi_corr

                    available = [c for c in FEATURE_COLUMNS if c in wi_features]
                    X_wi = np.array([[wi_features[c] for c in available]])
                    X_wi_scaled = wi_scaler.transform(X_wi)
                    wi_prob = float(wi_model.predict_proba(X_wi_scaled)[0, 1])

                    wi_cls = "verdict-danger" if wi_prob > 0.5 else "verdict-safe"
                    wi_verdict = "MALWARE" if wi_prob > 0.5 else "BENIGN"

                    st.markdown(
                        f"""
    <div class="verdict-banner {wi_cls}" style="margin-top:1rem;">
        <div class="verdict-left">
            <div class="verdict-eyebrow">What-If Result</div>
            <div class="verdict-title">{wi_verdict}</div>
        </div>
        <div class="verdict-badge">P(malware) = {wi_prob:.2%}</div>
    </div>
    """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("Train the model first to unlock what-if exploration.")

        except Exception as exc:
            st.error(f"Error processing binary: {exc}")
            import traceback

            st.code(traceback.format_exc())
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass

# =============================================================================
#  VIEW: Methodology
# =============================================================================
elif st.session_state.nav_view == "Methodology":
    st.markdown(
        '<div class="section-eyebrow animate-fade">Architecture & Methodology</div>'
        '<div class="section-title animate-fade">How GoMav FMD evaluates binaries</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        st.markdown(
            """
    <div class="acard">
        <div class="acard-header">
            <div class="acard-icon" style="background:#EDE7DB;">
                <span style="font-size:18px;">&#128065;</span>
            </div>
            <div class="acard-title">Nataraj Byte-Map Projection</div>
        </div>
        <div class="acard-body">
            Raw executable bytes are mapped into 2-D grayscale matrices using
            size-adaptive widths from the Nataraj lookup table. Section
            boundaries, headers, and resource tables are preserved spatially.
        </div>
        <div class="acard-meta">
            <span class="acard-meta-label">Input Space</span>
            <span class="acard-meta-val">uint8 [0-255]</span>
        </div>
        <div class="acard-meta">
            <span class="acard-meta-label">Execution Risk</span>
            <span class="acard-meta-val">Zero (Static)</span>
        </div>
        <span class="acard-tag" style="background:#EDE7DB;color:var(--accent);">
            Stage 01 &middot; Visualization</span>
    </div>
    """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
    <div class="acard">
        <div class="acard-header">
            <div class="acard-icon" style="background:#E8F3EC;">
                <span style="font-size:18px;">&#128200;</span>
            </div>
            <div class="acard-title">Differential Box-Counting</div>
        </div>
        <div class="acard-body">
            The grayscale byte-map is treated as a 3-D intensity surface.
            Multi-scale box counting with Sarkar-Chaudhuri scaling yields
            fractal dimension D in [2, 3], capturing self-similarity even in
            packed or obfuscated payloads.
        </div>
        <div class="acard-meta">
            <span class="acard-meta-label">Grid Scales</span>
            <span class="acard-meta-val">[2, 3, 4, 6, 8, 12, 16, 32, 64]</span>
        </div>
        <div class="acard-meta">
            <span class="acard-meta-label">Output</span>
            <span class="acard-meta-val">Slope D &amp; R-sq</span>
        </div>
        <span class="acard-tag" style="background:#E8F3EC;color:var(--safe);">
            Stage 02 &middot; Fractal Geometry</span>
    </div>
    """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            """
    <div class="acard">
        <div class="acard-header">
            <div class="acard-icon" style="background:#FAEAE7;">
                <span style="font-size:18px;">&#128737;</span>
            </div>
            <div class="acard-title">Hybrid Texture Ensemble</div>
        </div>
        <div class="acard-body">
            Combines DBC fractal metrics with Shannon entropy and
            GLCM co-occurrence descriptors. A Random Forest ensemble
            separates legitimate high-entropy binaries from packed malware
            with high precision.
        </div>
        <div class="acard-meta">
            <span class="acard-meta-label">Feature Vector</span>
            <span class="acard-meta-val">15 Static Signals</span>
        </div>
        <div class="acard-meta">
            <span class="acard-meta-label">Classifier</span>
            <span class="acard-meta-val">Random Forest</span>
        </div>
        <span class="acard-tag" style="background:#FAEAE7;color:var(--danger);">
            Stage 03 &middot; Classification</span>
    </div>
    """,
            unsafe_allow_html=True,
        )

# =============================================================================
#  VIEW: History
# =============================================================================
elif st.session_state.nav_view == "History":
    st.markdown(
        '<div class="section-eyebrow">Session Log</div>'
        '<div class="section-title">Scan History</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.scan_history:
        history_df = pd.DataFrame(st.session_state.scan_history)
        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "file": "File Name",
                "verdict": st.column_config.TextColumn("Verdict", width="small"),
                "confidence": st.column_config.TextColumn("P(malware)", width="small"),
                "fractal_dim": st.column_config.TextColumn("Fractal D", width="small"),
                "entropy": st.column_config.TextColumn("Entropy", width="small"),
            },
        )

        if st.button("Clear scan history"):
            st.session_state.scan_history = []
            st.rerun()
    else:
        st.markdown(
            '<div class="acard" style="text-align:center;padding:2rem;color:var(--text-dim);">'
            '<p style="margin:0;font-size:0.95rem;">No scans yet. '
            'Switch to Scan view and upload a binary to get started.</p>'
            '</div>',
            unsafe_allow_html=True,
        )

# =============================================================================
#  Footer
# =============================================================================
st.markdown(
    """
<div class="app-footer">
    GoMav FMD -- Fractal Malware Detector &middot;
    Static analysis &middot; No code execution &middot;
    Built with <a href="https://streamlit.io" target="_blank">Streamlit</a>
</div>
""",
    unsafe_allow_html=True,
)
