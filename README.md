
<div align="center">

# 🩺 Diabetes Risk Prediction

### An End-to-End Machine Learning System with Explainable AI

**8 Algorithms** · **SHAP Explainability** · **FastAPI Backend** · **Docker Ready** · **Interactive Dashboard**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-blueviolet?style=for-the-badge)](https://shap.readthedocs.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)

</div>

---

<p align="center">
  <img src="images/dashboard-hero.png" alt="Dashboard Hero" width="100%"/>
</p>

## 📌 Overview

A production-grade ML system that predicts diabetes risk using the **Pima Indians Diabetes Dataset**. The project trains, tunes, and compares **8 classification algorithms**, provides **SHAP-based model interpretability**, offers **real-time patient risk profiling** with health recommendations, and exposes a **REST API** for integration — all wrapped in a stunning dark-themed **Streamlit dashboard** and containerized with **Docker**.

---

## ✨ Key Features at a Glance

| Feature | Description |
|:--------|:------------|
| 🤖 **8 ML Algorithms** | Logistic Regression, KNN, Naive Bayes, Decision Tree, SVM, Random Forest, Gradient Boosting, AdaBoost |
| 🎯 **Hyperparameter Tuning** | GridSearchCV + RandomizedSearchCV with StratifiedKFold cross-validation |
| 🔍 **SHAP Explainability** | Global feature importance + per-patient prediction breakdown |
| 🧬 **Feature Engineering** | 5 engineered features: BMI category, glucose category, age group, insulin-glucose ratio, pregnancy risk |
| 🩺 **Patient Risk Profiling** | 3-tier color-coded risk (Low/Moderate/High) with personalized health recommendations |
| 📊 **Full EDA Dashboard** | Distributions, correlations, outlier detection, class balance, heatmaps |
| 📈 **ROC & PR Curves** | Overlaid curves for all 8 models with AUC/AP scores |
| 🔢 **Confusion Matrices** | Visual 4×2 grid of confusion matrices for every trained model |
| 📂 **Custom Data Upload** | Upload your own CSV dataset with automatic column validation |
| ⚡ **FastAPI REST API** | Production-ready prediction endpoint with Swagger docs |
| 🐳 **Docker Support** | One-command containerized deployment |
| 💾 **Model Persistence** | Best model, scaler, and all results saved via joblib |

---

## 🖼️ Screenshots

### Dashboard & EDA

<p align="center">
  <img src="images/eda-stats-cards.png" alt="EDA Stats Cards" width="100%"/>
  <br/><em>Exploratory Data Analysis — Dataset stats, class distribution, and feature correlations</em>
</p>

<p align="center">
  <img src="images/eda-dataset-charts.png" alt="EDA Charts" width="100%"/>
  <br/><em>Class distribution bar chart & feature-target correlation analysis</em>
</p>

<p align="center">
  <img src="images/correlation-heatmap.png" alt="Correlation Heatmap" width="100%"/>
  <br/><em>Full correlation heatmap with annotated values</em>
</p>

### Model Training Arena

<p align="center">
  <img src="images/train-tab-overview.png" alt="Training Progress" width="100%"/>
  <br/><em>One-click training of all 8 models with live progress tracking</em>
</p>

<p align="center">
  <img src="images/best-model-results.png" alt="Best Model & Comparison" width="100%"/>
  <br/><em>Best model banner + full comparison table with highlighted top scores</em>
</p>

<p align="center">
  <img src="images/roc-curves.png" alt="ROC Curves" width="100%"/>
  <br/><em>ROC curves for all 8 models overlaid with AUC scores</em>
</p>

<p align="center">
  <img src="images/precision-recall-curves.png" alt="Precision-Recall Curves" width="100%"/>
  <br/><em>Precision-Recall curves with Average Precision scores</em>
</p>

<p align="center">
  <img src="images/confusion-matrices.png" alt="Confusion Matrices" width="100%"/>
  <br/><em>Confusion matrices for all 8 models in a 4-column grid</em>
</p>

<p align="center">
  <img src="images/best-model-details.png" alt="Best Model Details" width="100%"/>
  <br/><em>Best hyperparameters + full classification report</em>
</p>

### Patient Risk Prediction

<p align="center">
  <img src="images/predict-risk-assessment.png" alt="Risk Prediction" width="100%"/>
  <br/><em>Interactive sliders for patient input + color-coded risk card with probability</em>
</p>

<p align="center">
  <img src="images/all-model-predictions.png" alt="All Model Predictions" width="100%"/>
  <br/><em>Every model's probability for the same patient — side-by-side comparison</em>
</p>

### SHAP Explainability

<p align="center">
  <img src="images/shap-feature-importance.png" alt="SHAP Feature Importance" width="100%"/>
  <br/><em>Global feature importance ranked by mean |SHAP value|</em>
</p>

<p align="center">
  <img src="images/shap-summary-plot.png" alt="SHAP Summary" width="100%"/>
  <br/><em>Feature impact distribution — box plot of SHAP values per feature</em>
</p>

<p align="center">
  <img src="images/shap-explain-patient.png" alt="Explain Patient" width="100%"/>
  <br/><em>Single patient explanation with per-feature SHAP contributions</em>
</p>

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────┐
│                    DATA PIPELINE                        │
│  Raw Data → Clean (impute zeros) → Feature Engineer     │
│  → Train/Test Split → StandardScaler                    │
└──────────────────────┬─────────────────────────────────┘
                       │
         ┌─────────────┼─────────────┐
         ▼             ▼             ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│  Logistic    │ │  Random      │ │  Gradient    │  ... (8 models)
│  Regression  │ │  Forest      │ │  Boosting    │
│  + GridSearch│ │  + GridSearch│ │  + Randomized│
└──────┬───────┘ └──────┬───────┘ └──────┬───────┘
       │                │                │
       └────────────────┼────────────────┘
                        │
                        ▼
              ┌──────────────────┐
              │  MODEL COMPARISON │
              │  ROC, PR, F1, CM  │
              │  → Best Model     │
              └────────┬─────────┘
                       │
              ┌────────┼────────┐
              ▼                 ▼
    ┌──────────────┐  ┌──────────────┐
    │  SHAP        │  │  FastAPI     │
    │  Explainer   │  │  REST API    │
    └──────────────┘  └──────────────┘
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/saurabhchaudhary05/Diabetes-Risk-Prediction.git
cd Diabetes-Risk-Prediction
pip install -r requirements.txt
```

### 2. Run Streamlit UI

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

### 3. Run FastAPI (optional)

```bash
uvicorn api.main:app --reload --port 8000
```

Visit **http://localhost:8000/docs** for interactive Swagger API docs.

### 4. Docker (optional)

```bash
docker build -t diabetes-predictor .
docker run -p 8501:8501 diabetes-predictor
```

---

## 📁 Project Structure

```
Diabetes-Risk-Prediction/
├── app.py                       # Streamlit dashboard (4 tabs: EDA, Train, Predict, SHAP)
├── src/
│   ├── config.py                # Settings, thresholds, paths, feature lists
│   ├── data_processor.py        # Data loading, cleaning, feature engineering, EDA stats
│   ├── model_trainer.py         # 8-algorithm training, tuning, comparison, risk scoring
│   └── explainer.py             # SHAP global + local explainability engine
├── api/
│   ├── __init__.py
│   └── main.py                  # FastAPI REST API with Pydantic validation
├── data/
│   └── diabetes.csv             # Pima Indians Diabetes Dataset (auto-downloaded)
├── models/                      # Auto-saved: best_model.joblib, scaler.joblib, all_results.joblib
├── images/                      # UI screenshots
├── Dockerfile                   # Production container (Python 3.11-slim)
├── requirements.txt
└── README.md
```

---

## 🤖 8 ML Algorithms Compared

| # | Model | Type | Tuning Strategy | Key Hyperparameters |
|:-:|:------|:-----|:----------------|:--------------------|
| 1 | **Logistic Regression** | Linear | GridSearchCV | C (0.01–10), penalty (L2), solver (lbfgs/liblinear) |
| 2 | **K-Nearest Neighbors** | Distance-based | GridSearchCV | k (3–15), weights (uniform/distance), metric (euclidean/manhattan) |
| 3 | **Naive Bayes** | Probabilistic | GridSearchCV | var_smoothing (1e-9 to 1e-5) |
| 4 | **Decision Tree** | Tree-based | GridSearchCV | max_depth (3–None), criterion (gini/entropy), min_samples |
| 5 | **Support Vector Machine** | Kernel-based | GridSearchCV | C (0.1–10), kernel (rbf/linear/poly), gamma (scale/auto) |
| 6 | **Random Forest** | Ensemble (Bagging) | RandomizedSearchCV | n_estimators (50–200), max_depth (5–None) |
| 7 | **Gradient Boosting** | Ensemble (Boosting) | RandomizedSearchCV | n_estimators, learning_rate (0.01–0.2), subsample, max_depth |
| 8 | **AdaBoost** | Ensemble (Boosting) | GridSearchCV | n_estimators (50–200), learning_rate (0.01–1.0) |

> **Auto-selection:** GridSearchCV when parameter combinations ≤ 50, RandomizedSearchCV (n_iter=30) otherwise. All use `StratifiedKFold` and `roc_auc` scoring with `n_jobs=-1`.

---

## 📊 Feature Engineering

5 domain-informed features are computed automatically during data preprocessing:

| Feature | Logic | Rationale |
|:--------|:------|:----------|
| `BMI_Category` | 0: Underweight (≤18.5), 1: Normal (18.5–25), 2: Overweight (25–30), 3: Obese (>30) | BMI non-linearly affects diabetes risk |
| `Glucose_Category` | 0: Normal (≤99), 1: Pre-diabetic (99–126), 2: Diabetic (>126) | Clinical glucose thresholds |
| `Age_Group` | 0: ≤30, 1: 30–45, 2: 45–60, 3: >60 | Age-stratified risk |
| `Insulin_Glucose_Ratio` | `Insulin / (Glucose + 1)` | Proxy for insulin resistance |
| `High_Pregnancies` | Binary: 1 if Pregnancies ≥ 6 | High pregnancy count is a known risk factor |

---

## 🔬 Data Processing Pipeline

1. **Data Loading** — Auto-downloads Pima Indians dataset from GitHub; supports custom CSV upload with column validation
2. **Zero-Value Handling** — Replaces biologically impossible zeros (Glucose, BloodPressure, SkinThickness, Insulin, BMI) with `NaN`
3. **Grouped Median Imputation** — Imputes missing values by `Outcome` group (smarter than global median)
4. **Feature Engineering** — Computes 5 additional features (see table above)
5. **Stratified Split** — Configurable train/test ratio (default 80/20)
6. **StandardScaler** — Fit on training data only (no data leakage), scaler persisted to disk

---

## 📈 Evaluation Metrics

Each model is evaluated on **9 metrics**:

| Metric | Description |
|:-------|:------------|
| **Accuracy** | Overall correct predictions |
| **Precision** | Positive predictive value |
| **Recall** | True positive rate (sensitivity) |
| **F1 Score** | Harmonic mean of precision & recall |
| **ROC AUC** | Area under the ROC curve |
| **Average Precision** | Area under the Precision-Recall curve |
| **CV Mean** | Mean cross-validation score |
| **CV Std** | Cross-validation standard deviation |
| **Classification Report** | Per-class precision, recall, F1, support |

Plus: **Confusion Matrix**, **ROC Curve data**, **Precision-Recall Curve data** per model.

---

## 🩺 Patient Risk Profiling

The prediction tab provides a complete clinical-style risk assessment:

- **8 interactive sliders** — Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree, Age
- **Real-time feature engineering** — Same 5 engineered features computed on-the-fly during prediction
- **3-tier risk classification:**

| Risk Level | Threshold | Color | Recommendations |
|:-----------|:----------|:------|:----------------|
| 🟢 **Low Risk** | < 30% (configurable) | Green | 3 general health tips |
| 🟡 **Moderate Risk** | 30–60% (configurable) | Amber | 4 targeted lifestyle changes |
| 🔴 **High Risk** | > 60% (configurable) | Red | 6 urgent medical recommendations |

- **Risk probability gauge** — Color-segmented bar with progress indicator
- **All-model comparison** — See every model's probability for the same patient in a sortable table + chart

---

## 🔍 SHAP Explainability

Powered by the [SHAP library](https://shap.readthedocs.io) for model-agnostic interpretability:

- **Auto explainer selection:** `TreeExplainer` for tree-based models (Random Forest, Gradient Boosting, Decision Tree, AdaBoost), `KernelExplainer` with subsampled background (100 samples) for others (LR, KNN, SVM, Naive Bayes)
- **Global Feature Importance** — Horizontal bar chart of mean |SHAP value| per feature
- **SHAP Summary Plot** — Box plot showing distribution of feature impacts across all test samples
- **Single Patient Explanation** — Select any test sample and see:
  - Per-feature SHAP contributions
  - 🔴↑ Features that **increase** risk vs 🟢↓ features that **decrease** risk
  - Sorted by absolute impact magnitude

---

## ⚡ FastAPI REST API

Production-ready API with automatic Swagger documentation:

### Endpoints

| Method | Endpoint | Description |
|:-------|:---------|:------------|
| `GET` | `/health` | Health check — returns model/scaler load status |
| `POST` | `/predict` | Predict diabetes risk for a patient |

### Request Example

```json
POST /predict
{
  "Pregnancies": 6,
  "Glucose": 148,
  "BloodPressure": 72,
  "SkinThickness": 35,
  "Insulin": 0,
  "BMI": 33.6,
  "DiabetesPedigreeFunction": 0.627,
  "Age": 50
}
```

### Response Example

```json
{
  "prediction": 1,
  "probability": 0.82,
  "risk_level": "High Risk",
  "risk_color": "#ef4444",
  "recommendations": [
    "Consult an endocrinologist immediately",
    "Get HbA1c test done",
    "Monitor blood glucose daily",
    ...
  ],
  "model_used": "Gradient Boosting"
}
```

> All 8 input fields have **Pydantic validation** with min/max constraints. API returns HTTP 503 if model is not trained.

---

## ⚙️ Configuration (Sidebar)

All parameters are adjustable in real-time via the sidebar:

| Parameter | Range | Default | Description |
|:----------|:------|:--------|:------------|
| **Dataset Upload** | CSV file | Pima Indians | Upload custom CSV with column validation |
| **Test Split Ratio** | 10% – 40% | 20% | Train/test split percentage |
| **CV Folds** | 3 – 10 | 5 | Cross-validation folds |
| **Hyperparameter Tuning** | On/Off | On | Enable GridSearchCV / RandomizedSearchCV |
| **Low Risk Threshold** | 0.10 – 0.50 | 0.30 | Below this = Low Risk |
| **Moderate Risk Threshold** | 0.40 – 0.80 | 0.60 | Below this = Moderate Risk, above = High Risk |
| **Reset All** | Button | — | Clears all session state and restarts |

---

## 🐳 Docker Deployment

```bash
# Build the image
docker build -t diabetes-predictor .

# Run the container
docker run -p 8501:8501 -p 8000:8000 diabetes-predictor
```

- **Base image:** `python:3.11-slim`
- **Auto-downloads** dataset during build
- **Exposes:** Port 8501 (Streamlit) + Port 8000 (FastAPI)
- **Default CMD:** Streamlit on `0.0.0.0:8501`

---

## 🛠️ Tech Stack

| Category | Technology |
|:---------|:-----------|
| **Machine Learning** | Scikit-learn (8 algorithms, GridSearchCV, RandomizedSearchCV, StratifiedKFold) |
| **Explainability** | SHAP (TreeExplainer, KernelExplainer) |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib (dark-themed charts) |
| **API** | FastAPI, Pydantic, Uvicorn |
| **Frontend** | Streamlit (custom CSS, 4-tab dashboard) |
| **Containerization** | Docker (Python 3.11-slim) |
| **Persistence** | Joblib (model, scaler, results serialization) |

---

## 📋 Requirements

```
scikit-learn>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
joblib>=1.3.0
shap>=0.45.0
matplotlib>=3.7.0
fastapi>=0.110.0
uvicorn>=0.30.0
pydantic>=2.0.0
streamlit>=1.38.0
python-dotenv>=1.0.0
```

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📜 License

MIT License — free for personal and commercial use.

---

<div align="center">

**Built with ❤️ using Scikit-learn · SHAP · FastAPI · Docker · Streamlit**

⭐ **Star this repo if you found it useful!** ⭐

</div>
