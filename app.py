"""
Diabetes Risk Prediction — Streamlit Application
==================================================
Full-featured ML dashboard with EDA, model comparison arena,
SHAP explainability, patient risk profiling, and interactive prediction.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import streamlit as st
import joblib

from src.config import settings
from src.data_processor import DataProcessor
from src.model_trainer import ModelTrainer

matplotlib.use("Agg")

# ──────────────────────────── Page Config ────────────────────────────

st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────── Custom CSS ─────────────────────────────

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #0d1b2a 50%, #1b2838 100%);
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    /* Global text visibility — all text bright and readable */
    .stApp, .stApp p, .stApp span, .stApp div, .stApp label, .stApp li {
        color: #e2e8f0 !important;
        font-weight: 500;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 {
        color: #f1f5f9 !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    .stMarkdown p, .stMarkdown span, .stCaption, [data-testid="stCaptionContainer"] {
        color: #cbd5e1 !important;
        font-size: 0.95rem !important;
        font-weight: 500 !important;
    }
    /* Sidebar text */
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] {
        background: #1a2332 !important;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] .stCheckbox label span,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        font-weight: 800 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stThumbValue"],
    section[data-testid="stSidebar"] [data-testid="stTickBarMin"],
    section[data-testid="stSidebar"] [data-testid="stTickBarMax"] {
        color: #94a3b8 !important;
        font-weight: 500 !important;
    }
    section[data-testid="stSidebar"] button:not([kind="checkbox"]):not([role="checkbox"]) {
        color: #ffffff !important;
        font-weight: 600 !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        background: rgba(255,255,255,0.08) !important;
    }
    section[data-testid="stSidebar"] button:not([kind="checkbox"]):not([role="checkbox"]):hover {
        background: rgba(255,255,255,0.15) !important;
        border-color: rgba(255,255,255,0.4) !important;
    }
    /* File uploader — dark themed & compact */
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
        max-height: 80px;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
        padding: 0.4rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: rgba(59,130,246,0.08) !important;
        border: 1.5px dashed rgba(59,130,246,0.4) !important;
        border-radius: 10px !important;
        padding: 0.5rem 0.8rem !important;
        min-height: auto !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
        background: rgba(59,130,246,0.15) !important;
        border-color: rgba(59,130,246,0.7) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] p {
        color: #cbd5e1 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        color: #60a5fa !important;
        background: rgba(59,130,246,0.15) !important;
        border: 1px solid rgba(59,130,246,0.4) !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] svg {
        fill: #60a5fa !important;
        color: #60a5fa !important;
    }
    /* Hide extra label checkbox on file uploader */
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] > label > div[data-testid="stWidgetLabel"] ~ div {
        display: none !important;
    }
    /* Fix checkbox — hide duplicate native box */
    section[data-testid="stSidebar"] .stCheckbox input[type="checkbox"] {
        display: none !important;
    }
    /* Dataframe text */
    .stDataFrame, .stDataFrame th, .stDataFrame td {
        color: #e2e8f0 !important;
    }
    /* Dataframe toolbar icons (search, download, expand) */
    [data-testid="stElementToolbar"],
    [data-testid="stElementToolbar"] button,
    [data-testid="stElementToolbarButton"],
    [data-testid="stDataFrame"] [data-testid="stElementToolbar"] {
        background: rgba(17,25,42,0.95) !important;
        color: #e2e8f0 !important;
        border-color: rgba(255,255,255,0.15) !important;
    }
    [data-testid="stElementToolbar"] button svg,
    [data-testid="stElementToolbar"] svg {
        fill: #e2e8f0 !important;
        stroke: #e2e8f0 !important;
        color: #e2e8f0 !important;
    }
    [data-testid="stElementToolbar"] button:hover {
        background: rgba(59,130,246,0.2) !important;
    }
    [data-testid="stElementToolbar"] button:hover svg {
        fill: #60a5fa !important;
        stroke: #60a5fa !important;
        color: #60a5fa !important;
    }
    /* Status / spinner text */
    [data-testid="stStatusWidget"] p, [data-testid="stStatusWidget"] span {
        color: #e2e8f0 !important;
    }
    /* Ensure content doesn't get clipped on the right */
    .block-container {
        max-width: 100% !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        overflow-x: hidden !important;
    }
    section[data-testid="stSidebar"] + div .block-container {
        max-width: 100% !important;
    }
    .main-header {
        text-align: center;
        padding: 2rem 0 1rem 0;
        overflow: visible;
    }
    .main-header h1 {
        background: linear-gradient(90deg, #10b981 0%, #3b82f6 50%, #ef4444 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 10rem !important;
        font-weight: 900 !important;
        letter-spacing: -0.02em;
        line-height: 1.1;
        margin: 0 !important;
        padding: 0 !important;
    }
    .main-header .heading-emoji {
        font-size: 9rem;
        -webkit-text-fill-color: initial;
        margin-right: 0.3rem;
    }
    .main-header p { color: #b0bec5 !important; font-size: 1.15rem; margin-top: 0.5rem; }
    /* Override Streamlit default heading size limits */
    .stApp h1 {
        font-size: inherit !important;
    }
    .stat-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 1.5rem 1.2rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .stat-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.3);
    }
    .stat-card .stat-emoji { font-size: 1.6rem; margin-bottom: 0.3rem; }
    .stat-card h3 { margin: 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -0.03em; }
    .stat-card p { color: #94a3b8 !important; font-size: 0.85rem; margin: 0.3rem 0 0 0; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600; }
    .stat-card.blue  { border-color: rgba(59,130,246,0.4); box-shadow: 0 0 12px rgba(59,130,246,0.1); }
    .stat-card.green { border-color: rgba(16,185,129,0.4); box-shadow: 0 0 12px rgba(16,185,129,0.1); }
    .stat-card.red   { border-color: rgba(239,68,68,0.4);  box-shadow: 0 0 12px rgba(239,68,68,0.1); }
    .stat-card.amber { border-color: rgba(245,158,11,0.4); box-shadow: 0 0 12px rgba(245,158,11,0.1); }
    .risk-card {
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .risk-card h2 { margin: 0; font-size: 2.5rem; }
    .risk-card h3 { margin: 0.5rem 0; font-size: 1.3rem; }
    .risk-card p { font-size: 0.95rem; }
    .recommendation {
        background: rgba(255,255,255,0.05);
        border-left: 4px solid #3b82f6;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        border-radius: 0 8px 8px 0;
        color: #e2e8f0 !important;
    }
    .model-winner {
        background: linear-gradient(135deg, rgba(16,185,129,0.1), rgba(59,130,246,0.1));
        border: 2px solid #10b981;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        margin: 1rem 0;
    }
    .tag {
        display: inline-block;
        background: rgba(59,130,246,0.15);
        color: #60a5fa !important;
        padding: 3px 10px;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
        border: 1px solid rgba(59,130,246,0.25);
    }
    .shap-positive { color: #ef4444 !important; font-weight: 600; }
    .shap-negative { color: #10b981 !important; font-weight: 600; }
    /* Make tab labels visible on dark background */
    .stTabs [data-baseweb="tab-list"] button {
        color: #94a3b8 !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        color: #ffffff !important;
    }
    .stTabs [data-baseweb="tab-list"] button:hover {
        color: #e2e8f0 !important;
    }
    /* All secondary buttons — visible text on dark bg */
    .stApp button[kind="secondary"],
    .stApp [data-testid="stBaseButton-secondary"] button,
    .stApp [data-testid="stBaseButton-secondary"] {
        color: #ffffff !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        background: rgba(255,255,255,0.06) !important;
        font-weight: 600 !important;
    }
    .stApp button[kind="secondary"]:hover,
    .stApp [data-testid="stBaseButton-secondary"]:hover {
        background: rgba(255,255,255,0.12) !important;
        border-color: rgba(255,255,255,0.4) !important;
    }
    /* Number input visible */
    .stApp input[type="number"] {
        color: #e2e8f0 !important;
        background: rgba(255,255,255,0.06) !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
        border-radius: 6px !important;
    }
    /* Status/expander widget — dark theme */
    [data-testid="stStatusWidget"],
    [data-testid="stExpander"],
    .streamlit-expanderHeader,
    details, summary {
        background: rgba(255,255,255,0.04) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
    }
    [data-testid="stStatusWidget"] *,
    [data-testid="stExpander"] *,
    details *, summary * {
        color: #e2e8f0 !important;
    }
    /* st.status container */
    [data-testid="stStatus"],
    [data-testid="stStatus"] > div {
        background: #11192a !important;
        border: 1px solid rgba(59,130,246,0.3) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
    }
    [data-testid="stStatus"] * {
        color: #e2e8f0 !important;
    }
    [data-testid="stStatus"] summary {
        background: #11192a !important;
        border: none !important;
    }
    /* Ensure charts are fully visible */
    .stPlotlyChart, .stVegaLiteChart, [data-testid="stArrowVegaLiteChart"],
    [data-testid="stImage"], .stpyplot {
        width: 100% !important;
        overflow-x: auto !important;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────── Session State ──────────────────────────────

def init_state():
    defaults = {
        "data_processor": None,
        "trainer": None,
        "split_data": None,
        "trained": False,
        "explainer": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


# ──────────────────────── Sidebar ────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    # ── Dataset Upload ──
    st.markdown("### 📂 Dataset")
    uploaded_file = st.file_uploader(
        "Upload your own CSV",
        type=["csv"],
        help="Must contain the same columns: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome",
    )
    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
            required_cols = settings.feature_names + [settings.target_name]
            missing = [c for c in required_cols if c not in uploaded_df.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            else:
                # Reset everything when a new file is uploaded
                if "uploaded_file_name" not in st.session_state or st.session_state.uploaded_file_name != uploaded_file.name:
                    st.session_state.uploaded_file_name = uploaded_file.name
                    st.session_state.uploaded_df = uploaded_df
                    st.session_state.data_processor = None
                    st.session_state.trainer = None
                    st.session_state.trained = False
                    st.session_state.explainer = None
                st.success(f"✅ Loaded: {uploaded_file.name} ({len(uploaded_df)} rows)")
        except Exception as e:
            st.error(f"Error reading file: {e}")
    else:
        st.caption("Using default Pima Indians dataset")

    st.divider()
    settings.test_size = st.slider("Test Split Ratio", 0.1, 0.4, 0.2, 0.05)
    settings.cv_folds = st.slider("CV Folds", 3, 10, 5)
    tune_models = st.checkbox("Hyperparameter Tuning", value=True, help="Slower but better results")

    st.divider()
    st.markdown("### 🎯 Risk Thresholds")
    settings.low_risk_threshold = st.slider("Low Risk (<)", 0.1, 0.5, 0.3, 0.05)
    settings.moderate_risk_threshold = st.slider("Moderate Risk (<)", 0.4, 0.8, 0.6, 0.05)

    st.divider()
    if st.button("🔄 Reset All", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ──────────────────────── Header ─────────────────────────────────────

st.markdown("""
<div class="main-header">
    <div style="
        background: linear-gradient(90deg, #10b981 0%, #3b82f6 50%, #ef4444 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 4.5rem;
        font-weight: 900;
        letter-spacing: -0.02em;
        line-height: 1.2;
        display: inline-block;
    ">🩺 Diabetes Risk Prediction</div>
    <p>ML-powered risk assessment with 8-algorithm comparison, SHAP explainability & patient profiling</p>
</div>""", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center; margin-bottom:1.5rem;">
    <span class="tag">8 ML Algorithms</span>
    <span class="tag">Hyperparameter Tuning</span>
    <span class="tag">SHAP Explainability</span>
    <span class="tag">ROC / Precision-Recall Curves</span>
    <span class="tag">Feature Engineering</span>
    <span class="tag">Risk Profiling</span>
    <span class="tag">FastAPI Backend</span>
    <span class="tag">Docker Ready</span>
</div>
""", unsafe_allow_html=True)


# ──────────────── Tabs ───────────────────────

tab_eda, tab_train, tab_predict, tab_explain = st.tabs([
    "📊 EDA & Data", "🏋️ Train & Compare", "🩺 Predict Risk", "🔍 SHAP Explainability"
])


# ──────────────── EDA TAB ────────────────────

with tab_eda:
    st.markdown("### 📊 Exploratory Data Analysis")

    # Load data
    if st.session_state.data_processor is None:
        dp = DataProcessor()
        if "uploaded_df" in st.session_state and st.session_state.uploaded_df is not None:
            dp.df = st.session_state.uploaded_df.copy()
        else:
            dp.load_data()
        st.session_state.data_processor = dp
    dp = st.session_state.data_processor

    df = dp.df
    eda = dp.get_eda_stats()

    # Top stats
    dist = eda["class_distribution"]
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="stat-card blue"><div class="stat-emoji">📊</div><h3 style="color:#3b82f6;">{eda["shape"][0]}</h3><p>Samples</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stat-card green"><div class="stat-emoji">🧬</div><h3 style="color:#10b981;">{eda["shape"][1]-1}</h3><p>Features</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="stat-card red"><div class="stat-emoji">🩸</div><h3 style="color:#ef4444;">{dist.get(1, 0)}</h3><p>Diabetic Cases</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="stat-card amber"><div class="stat-emoji">⚖️</div><h3 style="color:#f59e0b;">{eda["class_balance_ratio"]}</h3><p>Pos/Neg Ratio</p></div>', unsafe_allow_html=True)

    st.markdown("---")

    # Data preview
    st.markdown("### 📋 Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True, height=300)

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        # Class distribution
        st.markdown("### 🎯 Class Distribution")
        class_df = pd.DataFrame({
            "Class": ["No Diabetes (0)", "Diabetes (1)"],
            "Count": [dist.get(0, 0), dist.get(1, 0)],
        })
        fig_cls, ax_cls = plt.subplots(figsize=(6, 4))
        ax_cls.bar(class_df["Class"], class_df["Count"], color=["#3b82f6", "#ef4444"])
        ax_cls.set_ylabel("Count", color="white")
        fig_cls.patch.set_facecolor("#0d1117")
        ax_cls.set_facecolor("#0d1117")
        ax_cls.tick_params(colors="white")
        ax_cls.spines["top"].set_visible(False)
        ax_cls.spines["right"].set_visible(False)
        ax_cls.spines["bottom"].set_color("#333")
        ax_cls.spines["left"].set_color("#333")
        fig_cls.tight_layout()
        st.pyplot(fig_cls)
        plt.close(fig_cls)

        # Zero value analysis
        st.markdown("### ⚠️ Zero/Missing Value Analysis")
        zero_df = pd.DataFrame({
            "Feature": eda["zero_counts"].keys(),
            "Zero Count": eda["zero_counts"].values(),
        })
        zero_df["% Zero"] = (zero_df["Zero Count"] / len(df) * 100).round(1)
        st.dataframe(zero_df, use_container_width=True, hide_index=True)

    with col_right:
        # Correlation with target
        st.markdown("### 🔗 Correlation with Diabetes")
        corr = eda["correlations"]
        corr_df = pd.DataFrame({
            "Feature": corr.keys(),
            "Correlation": corr.values(),
        }).sort_values("Correlation", ascending=True)
        fig_corr, ax_corr = plt.subplots(figsize=(6, 4))
        colors = ["#ef4444" if v > 0 else "#3b82f6" for v in corr_df["Correlation"]]
        ax_corr.barh(corr_df["Feature"], corr_df["Correlation"], color=colors)
        ax_corr.set_xlabel("Correlation", color="white")
        ax_corr.axvline(0, color="gray", linestyle="--", alpha=0.5)
        fig_corr.patch.set_facecolor("#0d1117")
        ax_corr.set_facecolor("#0d1117")
        ax_corr.tick_params(colors="white")
        ax_corr.spines["top"].set_visible(False)
        ax_corr.spines["right"].set_visible(False)
        ax_corr.spines["bottom"].set_color("#333")
        ax_corr.spines["left"].set_color("#333")
        fig_corr.tight_layout()
        st.pyplot(fig_corr)
        plt.close(fig_corr)

        # Outlier detection
        st.markdown("### 🔎 Outlier Detection (IQR)")
        outliers = dp.detect_outliers_iqr()
        outlier_df = pd.DataFrame([
            {"Feature": k, "Outliers": v["count"], "% Outlier": v["percentage"]}
            for k, v in outliers.items()
        ])
        st.dataframe(outlier_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Feature distributions
    st.markdown("### 📈 Feature Distributions")
    feat_dists = dp.get_feature_distributions()
    dist_df = pd.DataFrame(feat_dists).T
    st.dataframe(dist_df, use_container_width=True)

    # Correlation heatmap
    st.markdown("### 🗺️ Correlation Heatmap")
    corr_matrix = dp.get_correlation_matrix()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr_matrix.values, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_matrix.columns)))
    ax.set_yticks(range(len(corr_matrix.columns)))
    ax.set_xticklabels(corr_matrix.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr_matrix.columns, fontsize=8)
    for i in range(len(corr_matrix)):
        for j in range(len(corr_matrix)):
            ax.text(j, i, f"{corr_matrix.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    ax.tick_params(colors="white")
    st.pyplot(fig)
    plt.close()


# ──────────────── TRAIN TAB ──────────────────

with tab_train:
    st.markdown("### 🏋️ Model Training Arena")
    st.caption("Train 8 ML algorithms with hyperparameter tuning, compare metrics, ROC curves, and confusion matrices.")

    if st.button("🚀 Train All 8 Models", type="primary", use_container_width=True):
        dp = st.session_state.data_processor
        if dp is None:
            dp = DataProcessor()
            dp.load_data()
            st.session_state.data_processor = dp

        with st.status("Training models...", expanded=True) as status:
            # Process data
            st.write("📐 Cleaning data & engineering features...")
            dp.clean_data()
            split = dp.split_and_scale()
            st.session_state.split_data = split
            st.write(f"   Train: {split['train_size']} | Test: {split['test_size']} | Features: {len(split['feature_names'])}")

            # Train all models
            trainer = ModelTrainer()

            def progress_callback(name, current, total):
                st.write(f"🏋️ [{current}/{total}] Training: **{name}**{'  (with tuning)' if tune_models else ''}...")

            results = trainer.train_all(
                split["X_train"], split["X_test"],
                split["y_train"], split["y_test"],
                tune=tune_models,
                callback=progress_callback,
            )
            st.session_state.trainer = trainer
            st.session_state.trained = True
            status.update(label="✅ All 8 models trained!", state="complete")

    # Show results
    if st.session_state.trained and st.session_state.trainer:
        trainer = st.session_state.trainer
        best = trainer.get_best()

        # Winner banner
        st.markdown(f"""
        <div class="model-winner">
            <h3 style="color:#10b981; margin:0;">🏆 Best Model: {best.name}</h3>
            <p style="color:#a0aec0;">ROC AUC: {best.roc_auc:.4f} | Accuracy: {best.accuracy:.4f} | F1: {best.f1:.4f}</p>
        </div>
        """, unsafe_allow_html=True)

        # Comparison table
        st.markdown("### 📊 Model Comparison Table")
        comp_df = trainer.get_comparison_table()
        st.dataframe(
            comp_df.style.highlight_max(
                subset=["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC", "Avg Precision", "CV Mean"],
                color="rgba(16,185,129,0.3)",
            ),
            use_container_width=True,
            hide_index=True,
        )

        # Metric comparison charts
        st.markdown("### 📈 Metric Comparison")
        metric_cols = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
        chart_df = comp_df.set_index("Model")[metric_cols]
        st.bar_chart(chart_df)

        st.markdown("---")

        # ROC Curves
        st.markdown("### 📉 ROC Curves (All Models)")
        fig, ax = plt.subplots(figsize=(10, 7))
        colors = plt.cm.Set2(np.linspace(0, 1, len(trainer.results)))
        for (name, result), color in zip(trainer.results.items(), colors):
            fpr, tpr, _ = result.roc_curve
            label = f"{name} (AUC = {result.roc_auc:.3f})"
            ax.plot(fpr, tpr, label=label, color=color, linewidth=2)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC = 0.5)")
        ax.set_xlabel("False Positive Rate", fontsize=12, color="white")
        ax.set_ylabel("True Positive Rate", fontsize=12, color="white")
        ax.set_title("ROC Curves — All Models", fontsize=14, color="white", fontweight="bold")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, alpha=0.2)
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="white")
        st.pyplot(fig)
        plt.close()

        # Precision-Recall Curves
        st.markdown("### 📉 Precision-Recall Curves")
        fig, ax = plt.subplots(figsize=(10, 7))
        for (name, result), color in zip(trainer.results.items(), colors):
            pr_prec, pr_rec, _ = result.pr_curve
            label = f"{name} (AP = {result.avg_precision:.3f})"
            ax.plot(pr_rec, pr_prec, label=label, color=color, linewidth=2)
        ax.set_xlabel("Recall", fontsize=12, color="white")
        ax.set_ylabel("Precision", fontsize=12, color="white")
        ax.set_title("Precision-Recall Curves", fontsize=14, color="white", fontweight="bold")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.2)
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#0d1117")
        ax.tick_params(colors="white")
        st.pyplot(fig)
        plt.close()

        # Confusion Matrices
        st.markdown("### 🔢 Confusion Matrices")
        cols = st.columns(4)
        for i, (name, result) in enumerate(trainer.results.items()):
            col = cols[i % 4]
            with col:
                cm = result.confusion_matrix
                fig, ax = plt.subplots(figsize=(3, 3))
                im = ax.imshow(cm, cmap="Blues")
                for row in range(2):
                    for c in range(2):
                        ax.text(c, row, str(cm[row, c]), ha="center", va="center",
                                fontsize=14, fontweight="bold", color="white" if cm[row, c] > cm.max()/2 else "black")
                ax.set_xticks([0, 1])
                ax.set_yticks([0, 1])
                ax.set_xticklabels(["0", "1"], fontsize=9)
                ax.set_yticklabels(["0", "1"], fontsize=9)
                ax.set_xlabel("Predicted", fontsize=9, color="white")
                ax.set_ylabel("Actual", fontsize=9, color="white")
                ax.set_title(name, fontsize=9, color="white", fontweight="bold")
                fig.patch.set_facecolor("#0d1117")
                ax.tick_params(colors="white")
                st.pyplot(fig)
                plt.close()

        # Best model details
        st.markdown("---")
        st.markdown(f"### 🏆 Best Model Details: {best.name}")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Best Hyperparameters:**")
            if best.best_params:
                params_html = '<table style="width:100%; border-collapse:collapse;">'
                for k, v in best.best_params.items():
                    params_html += (
                        f'<tr>'
                        f'<td style="padding:6px 10px; border-bottom:1px solid rgba(255,255,255,0.1); color:#60a5fa; font-weight:600;">{k}</td>'
                        f'<td style="padding:6px 10px; border-bottom:1px solid rgba(255,255,255,0.1); color:#e2e8f0;">{v}</td>'
                        f'</tr>'
                    )
                params_html += '</table>'
                st.markdown(params_html, unsafe_allow_html=True)
            else:
                st.write("Default parameters used.")
        with col2:
            st.markdown("**Classification Report:**")
            report_df = pd.DataFrame(best.classification_report).T
            st.dataframe(report_df, use_container_width=True)


# ──────────────── PREDICT TAB ────────────────

with tab_predict:
    st.markdown("### 🩺 Patient Risk Assessment")

    if not st.session_state.trained:
        st.warning("⚠️ Train models first in the **Train & Compare** tab.")
    else:
        st.caption("Adjust the sliders to enter patient health metrics and get a real-time risk prediction.")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            pregnancies = st.slider("Pregnancies", 0, 17, 1)
            glucose = st.slider("Glucose (mg/dL)", 44, 199, 120)
        with col2:
            blood_pressure = st.slider("Blood Pressure (mm Hg)", 24, 122, 72)
            skin_thickness = st.slider("Skin Thickness (mm)", 7, 99, 23)
        with col3:
            insulin = st.slider("Insulin (mu U/ml)", 14, 846, 80)
            bmi = st.slider("BMI", 18.0, 67.0, 32.0, 0.1)
        with col4:
            dpf = st.slider("Diabetes Pedigree", 0.08, 2.42, 0.47, 0.01)
            age = st.slider("Age", 21, 81, 33)

        if st.button("🔬 Predict Risk", type="primary", use_container_width=True):
            trainer = st.session_state.trainer
            dp = st.session_state.data_processor

            # Build feature vector matching training pipeline
            raw = {
                "Pregnancies": pregnancies, "Glucose": glucose,
                "BloodPressure": blood_pressure, "SkinThickness": skin_thickness,
                "Insulin": insulin, "BMI": bmi,
                "DiabetesPedigreeFunction": dpf, "Age": age,
            }

            # Compute engineered features
            bmi_cat = 0 if bmi <= 18.5 else (1 if bmi <= 25 else (2 if bmi <= 30 else 3))
            glucose_cat = 0 if glucose <= 99 else (1 if glucose <= 126 else 2)
            age_group = 0 if age <= 30 else (1 if age <= 45 else (2 if age <= 60 else 3))
            insulin_glucose_ratio = insulin / (glucose + 1)
            high_preg = 1.0 if pregnancies >= 6 else 0.0

            split = st.session_state.split_data
            feature_names = split["feature_names"]
            feature_values = [
                pregnancies, glucose, blood_pressure, skin_thickness,
                insulin, bmi, dpf, age,
                bmi_cat, glucose_cat, age_group,
                insulin_glucose_ratio, high_preg,
            ]

            features_df = pd.DataFrame([feature_values], columns=feature_names)

            # Scale
            scaler = dp.scaler
            features_scaled = pd.DataFrame(
                scaler.transform(features_df),
                columns=feature_names,
            )

            # Predict
            result = trainer.predict_risk(features_scaled.values)

            # ── Display Risk Card ──
            prob_pct = int(result["probability"] * 100)
            rc = result["risk_color"]

            st.markdown(f"""
            <div class="risk-card" style="background:linear-gradient(135deg, {rc}22, {rc}11); border:2px solid {rc};">
                <h2 style="color:{rc};">{prob_pct}%</h2>
                <h3 style="color:{rc};">{result["risk_level"]}</h3>
                <p style="color:#a0aec0;">
                    Prediction: {"Diabetic" if result["prediction"] == 1 else "Non-Diabetic"}
                    &nbsp;|&nbsp; Model: {trainer.best_model_name}
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Risk gauge bar
            st.markdown("#### Risk Probability Gauge")
            gauge_col1, gauge_col2, gauge_col3 = st.columns([3, 3, 4])
            gauge_col1.markdown(f'<div style="background:#10b981; height:8px; border-radius:4px;"></div><small style="color:#10b981;">Low (0-{int(settings.low_risk_threshold*100)}%)</small>', unsafe_allow_html=True)
            gauge_col2.markdown(f'<div style="background:#f59e0b; height:8px; border-radius:4px;"></div><small style="color:#f59e0b;">Moderate ({int(settings.low_risk_threshold*100)}-{int(settings.moderate_risk_threshold*100)}%)</small>', unsafe_allow_html=True)
            gauge_col3.markdown(f'<div style="background:#ef4444; height:8px; border-radius:4px;"></div><small style="color:#ef4444;">High ({int(settings.moderate_risk_threshold*100)}-100%)</small>', unsafe_allow_html=True)

            st.progress(min(result["probability"], 1.0))

            # Recommendations
            st.markdown("#### 💡 Health Recommendations")
            for rec in result["recommendations"]:
                st.markdown(f'<div class="recommendation">{rec}</div>', unsafe_allow_html=True)

            # All model predictions comparison
            st.markdown("---")
            st.markdown("#### 🏟️ All Model Predictions for This Patient")
            model_preds = []
            for name, res in trainer.results.items():
                prob = float(res.model.predict_proba(features_scaled.values)[0][1])
                model_preds.append({
                    "Model": name,
                    "Probability": round(prob, 4),
                    "Prediction": "Diabetic" if prob >= 0.5 else "Non-Diabetic",
                })
            pred_df = pd.DataFrame(model_preds).sort_values("Probability", ascending=False)
            st.dataframe(pred_df, use_container_width=True, hide_index=True)
            st.bar_chart(pred_df.set_index("Model")["Probability"])


# ──────────────── SHAP TAB ───────────────────

with tab_explain:
    st.markdown("### 🔍 SHAP Explainability")

    if not st.session_state.trained:
        st.warning("⚠️ Train models first.")
    else:
        trainer = st.session_state.trainer
        split = st.session_state.split_data

        if st.button("🧠 Compute SHAP Values", type="primary", use_container_width=True):
            with st.spinner("Computing SHAP values (this may take a moment)..."):
                from src.explainer import SHAPExplainer
                best_result = trainer.get_best()
                explainer = SHAPExplainer(
                    best_result.model,
                    split["X_train"],
                )
                st.session_state.explainer = explainer

                # Global importance
                importance_df = explainer.get_global_importance(split["X_test"])
                st.session_state.shap_importance = importance_df

                # SHAP summary data
                summary = explainer.get_shap_summary_data(split["X_test"])
                st.session_state.shap_summary = summary

            st.success("SHAP values computed!")

        if st.session_state.explainer is not None:
            st.markdown(f"**Model:** {trainer.best_model_name}")

            # Global Feature Importance
            st.markdown("### 🌍 Global Feature Importance (Mean |SHAP|)")
            imp = st.session_state.shap_importance
            fig_imp, ax_imp = plt.subplots(figsize=(12, 5))
            bars = ax_imp.barh(imp["Feature"], imp["Importance"], color="#3b82f6")
            ax_imp.set_xlabel("Mean |SHAP Value|", fontsize=11, color="white")
            ax_imp.set_title("Global Feature Importance", fontsize=13, color="white", fontweight="bold")
            ax_imp.invert_yaxis()
            fig_imp.patch.set_facecolor("#0d1117")
            ax_imp.set_facecolor("#0d1117")
            ax_imp.tick_params(colors="white")
            ax_imp.spines["top"].set_visible(False)
            ax_imp.spines["right"].set_visible(False)
            ax_imp.spines["bottom"].set_color("#333")
            ax_imp.spines["left"].set_color("#333")
            fig_imp.tight_layout()
            st.pyplot(fig_imp)
            plt.close(fig_imp)

            # SHAP Summary Plot
            st.markdown("### 📊 SHAP Summary Plot")
            summary = st.session_state.shap_summary
            fig, ax = plt.subplots(figsize=(12, 7))
            shap_abs = np.abs(summary["shap_values"])
            feature_order = np.argsort(shap_abs.mean(axis=0))
            sorted_features = [summary["feature_names"][i] for i in feature_order]
            sorted_shap = summary["shap_values"][:, feature_order]

            bp = ax.boxplot(sorted_shap, vert=False, tick_labels=sorted_features,
                            patch_artist=True)
            for patch in bp["boxes"]:
                patch.set_facecolor("#3b82f6")
                patch.set_alpha(0.6)
            for element in ["whiskers", "caps", "medians"]:
                for item in bp[element]:
                    item.set_color("white")
            ax.set_xlabel("SHAP Value (impact on prediction)", fontsize=11, color="white")
            ax.set_title("Feature Impact Distribution", fontsize=13, color="white", fontweight="bold")
            ax.axvline(0, color="gray", linestyle="--", alpha=0.5)
            fig.patch.set_facecolor("#0d1117")
            ax.set_facecolor("#0d1117")
            ax.tick_params(colors="white")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_color("#333")
            ax.spines["left"].set_color("#333")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Single patient explanation
            st.markdown("---")
            st.markdown("### 🔬 Explain Single Patient")
            sample_idx = st.number_input(
                "Test sample index", 0, len(split["X_test"]) - 1, 0
            )
            if st.button("🔍 Explain This Patient", type="primary", use_container_width=True):
                explainer = st.session_state.explainer
                sample = split["X_test"].iloc[[sample_idx]]
                explanation = explainer.explain_single(sample)
                actual = split["y_test"].iloc[sample_idx]
                prob = trainer.best_model.predict_proba(sample.values)[0][1]

                st.markdown(f"**Actual:** {'Diabetic' if actual == 1 else 'Non-Diabetic'} | "
                            f"**Predicted Probability:** {prob:.2%}")

                st.markdown("#### Feature Contributions")
                for exp in explanation["explanations"]:
                    arrow = "🔴 ↑" if exp["direction"] == "increases" else "🟢 ↓"
                    css_class = "shap-positive" if exp["direction"] == "increases" else "shap-negative"
                    st.markdown(
                        f'{arrow} **{exp["feature"]}** = {exp["value"]} → '
                        f'<span class="{css_class}">SHAP: {exp["shap_value"]:+.4f}</span> '
                        f'({exp["direction"]} risk)',
                        unsafe_allow_html=True,
                    )


# ──────────────── Footer ─────────────────────

st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#5a6785; font-size:0.8rem; padding:1rem 0;">
    Built with Scikit-learn • SHAP • FastAPI • Docker • Streamlit<br/>
    <strong>Diabetes Risk Prediction</strong> — 8-Algorithm Comparison with Explainable AI
</div>
""", unsafe_allow_html=True)
