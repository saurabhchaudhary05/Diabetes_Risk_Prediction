"""
Model Trainer — Multi-Algorithm Comparison Arena
==================================================
Trains 8 ML algorithms, performs hyperparameter tuning,
generates ROC curves, confusion matrices, and full comparison metrics.
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
from dataclasses import dataclass, field

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)

from sklearn.model_selection import (
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    average_precision_score,
)

from src.config import settings

warnings.filterwarnings("ignore")


# ── Model Registry ───────────────────────────────────────────────────

MODEL_REGISTRY = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=1000, random_state=settings.random_state),
        "params": {
            "C": [0.01, 0.1, 1, 10],
            "penalty": ["l2"],
            "solver": ["lbfgs", "liblinear"],
        },
    },
    "K-Nearest Neighbors": {
        "model": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [3, 5, 7, 9, 11, 15],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"],
        },
    },
    "Naive Bayes": {
        "model": GaussianNB(),
        "params": {
            "var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5],
        },
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=settings.random_state),
        "params": {
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "criterion": ["gini", "entropy"],
        },
    },
    "Support Vector Machine": {
        "model": SVC(probability=True, random_state=settings.random_state),
        "params": {
            "C": [0.1, 1, 10],
            "kernel": ["rbf", "linear", "poly"],
            "gamma": ["scale", "auto"],
        },
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=settings.random_state),
        "params": {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
        },
    },
    "Gradient Boosting": {
        "model": GradientBoostingClassifier(random_state=settings.random_state),
        "params": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "max_depth": [3, 5, 7],
            "subsample": [0.8, 1.0],
        },
    },
    "AdaBoost": {
        "model": AdaBoostClassifier(random_state=settings.random_state),
        "params": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
        },
    },
}


@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    cv_mean: float
    cv_std: float
    best_params: dict
    confusion_matrix: np.ndarray
    roc_curve: tuple  # (fpr, tpr, thresholds)
    pr_curve: tuple   # (precision, recall, thresholds)
    avg_precision: float
    classification_report: dict
    model: object  # trained model object


class ModelTrainer:
    """Trains, tunes, and compares 8 ML algorithms."""

    def __init__(self):
        self.results: dict[str, ModelResult] = {}
        self.best_model_name: str | None = None
        self.best_model: object = None

    def train_single(
        self,
        name: str,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        tune: bool = True,
    ) -> ModelResult:
        """Train a single model with optional hyperparameter tuning."""
        entry = MODEL_REGISTRY[name]
        model = entry["model"]
        params = entry["params"]

        # Hyperparameter tuning
        best_params = {}
        if tune and params:
            cv = StratifiedKFold(n_splits=settings.cv_folds, shuffle=True, random_state=settings.random_state)
            n_combinations = 1
            for v in params.values():
                n_combinations *= len(v)

            if n_combinations <= 50:
                search = GridSearchCV(model, params, cv=cv, scoring="roc_auc", n_jobs=-1)
            else:
                search = RandomizedSearchCV(
                    model, params, n_iter=30, cv=cv,
                    scoring="roc_auc", n_jobs=-1, random_state=settings.random_state,
                )
            search.fit(X_train, y_train)
            model = search.best_estimator_
            best_params = search.best_params_
        else:
            model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # Cross-validation
        cv = StratifiedKFold(n_splits=settings.cv_folds, shuffle=True, random_state=settings.random_state)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")

        # ROC curve
        fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)

        # Precision-Recall curve
        pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_test, y_prob)

        result = ModelResult(
            name=name,
            accuracy=round(accuracy_score(y_test, y_pred), 4),
            precision=round(precision_score(y_test, y_pred), 4),
            recall=round(recall_score(y_test, y_pred), 4),
            f1=round(f1_score(y_test, y_pred), 4),
            roc_auc=round(roc_auc_score(y_test, y_prob), 4),
            cv_mean=round(cv_scores.mean(), 4),
            cv_std=round(cv_scores.std(), 4),
            best_params=best_params,
            confusion_matrix=confusion_matrix(y_test, y_pred),
            roc_curve=(fpr, tpr, roc_thresholds),
            pr_curve=(pr_precision, pr_recall, pr_thresholds),
            avg_precision=round(average_precision_score(y_test, y_prob), 4),
            classification_report=classification_report(y_test, y_pred, output_dict=True),
            model=model,
        )

        self.results[name] = result
        return result

    def train_all(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        tune: bool = True,
        callback=None,
    ) -> dict[str, ModelResult]:
        """Train all 8 models, optionally with tuning. Returns dict of results."""
        self.results = {}
        total = len(MODEL_REGISTRY)

        for i, name in enumerate(MODEL_REGISTRY):
            if callback:
                callback(name, i + 1, total)
            self.train_single(name, X_train, X_test, y_train, y_test, tune=tune)

        # Determine best model by ROC AUC
        self.best_model_name = max(self.results, key=lambda k: self.results[k].roc_auc)
        self.best_model = self.results[self.best_model_name].model

        # Save best model
        os.makedirs(os.path.dirname(settings.best_model_path), exist_ok=True)
        joblib.dump(self.best_model, settings.best_model_path)
        joblib.dump(self.results, settings.all_results_path)

        return self.results

    def get_comparison_table(self) -> pd.DataFrame:
        """Build a comparison DataFrame of all trained models."""
        rows = []
        for name, r in self.results.items():
            rows.append({
                "Model": name,
                "Accuracy": r.accuracy,
                "Precision": r.precision,
                "Recall": r.recall,
                "F1 Score": r.f1,
                "ROC AUC": r.roc_auc,
                "Avg Precision": r.avg_precision,
                "CV Mean": r.cv_mean,
                "CV Std": r.cv_std,
            })
        df = pd.DataFrame(rows).sort_values("ROC AUC", ascending=False).reset_index(drop=True)
        return df

    def get_best(self) -> ModelResult | None:
        """Return the best model result."""
        if self.best_model_name:
            return self.results[self.best_model_name]
        return None

    def predict_risk(self, features: np.ndarray, scaler=None) -> dict:
        """Predict diabetes risk for new patient data using the best model."""
        if self.best_model is None:
            if os.path.exists(settings.best_model_path):
                self.best_model = joblib.load(settings.best_model_path)
            else:
                raise ValueError("No trained model available. Train first.")

        if scaler is not None:
            features = scaler.transform(features)

        probability = self.best_model.predict_proba(features)[0][1]
        prediction = int(probability >= 0.5)

        # Risk level
        if probability < settings.low_risk_threshold:
            risk_level = "Low Risk"
            risk_color = "#10b981"
            recommendations = [
                "Maintain a balanced diet and regular exercise routine.",
                "Continue annual health check-ups.",
                "Monitor glucose levels periodically.",
            ]
        elif probability < settings.moderate_risk_threshold:
            risk_level = "Moderate Risk"
            risk_color = "#f59e0b"
            recommendations = [
                "Schedule a consultation with your healthcare provider.",
                "Consider dietary modifications — reduce sugar and refined carbs.",
                "Increase physical activity to 150+ minutes per week.",
                "Monitor fasting glucose and HbA1c levels quarterly.",
            ]
        else:
            risk_level = "High Risk"
            risk_color = "#ef4444"
            recommendations = [
                "Consult an endocrinologist as soon as possible.",
                "Get a comprehensive metabolic panel and HbA1c test.",
                "Implement strict dietary changes under medical guidance.",
                "Begin a structured exercise program.",
                "Consider glucose monitoring devices.",
                "Screen for related conditions: hypertension, lipid profile.",
            ]

        return {
            "prediction": prediction,
            "probability": round(float(probability), 4),
            "risk_level": risk_level,
            "risk_color": risk_color,
            "recommendations": recommendations,
        }
