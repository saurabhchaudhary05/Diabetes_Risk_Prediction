"""
SHAP Explainer — Model Interpretability
=========================================
Generates SHAP values for global and local (per-patient) explanations.
Provides feature importance rankings and individual prediction breakdowns.
"""

import numpy as np
import pandas as pd
import shap


class SHAPExplainer:
    """Wraps SHAP for model-agnostic explainability."""

    def __init__(self, model, X_train: pd.DataFrame):
        self.model = model
        self.X_train = X_train
        self.explainer = None
        self.shap_values = None
        self._init_explainer()

    def _init_explainer(self):
        """Initialize the appropriate SHAP explainer."""
        # Use TreeExplainer for tree-based models, otherwise KernelExplainer
        model_type = type(self.model).__name__
        tree_models = {
            "RandomForestClassifier", "GradientBoostingClassifier",
            "DecisionTreeClassifier", "AdaBoostClassifier",
            "XGBClassifier", "LGBMClassifier",
        }

        if model_type in tree_models:
            self.explainer = shap.TreeExplainer(self.model)
        else:
            # Use a subsample for KernelExplainer (faster)
            bg = shap.sample(self.X_train, min(100, len(self.X_train)))
            self.explainer = shap.KernelExplainer(
                self.model.predict_proba, bg
            )

    def compute_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Compute SHAP values for a set of samples."""
        sv = self.explainer.shap_values(X)
        # For binary classification, take positive class
        if isinstance(sv, list) and len(sv) == 2:
            sv = sv[1]
        self.shap_values = sv
        return sv

    def get_global_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        """Get global feature importance (mean |SHAP|)."""
        sv = self.compute_shap_values(X)
        importance = np.abs(sv).mean(axis=0)
        df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": importance,
        }).sort_values("Importance", ascending=False).reset_index(drop=True)
        return df

    def explain_single(self, X_single: pd.DataFrame) -> dict:
        """
        Explain a single prediction — which features push toward
        or against diabetes.
        """
        sv = self.compute_shap_values(X_single)
        if sv.ndim == 1:
            values = sv
        else:
            values = sv[0]

        features = X_single.columns.tolist()
        feature_values = X_single.iloc[0].tolist()

        explanations = []
        for feat, val, shap_val in zip(features, feature_values, values):
            direction = "increases" if shap_val > 0 else "decreases"
            explanations.append({
                "feature": feat,
                "value": round(float(val), 2),
                "shap_value": round(float(shap_val), 4),
                "direction": direction,
                "impact": abs(round(float(shap_val), 4)),
            })

        # Sort by absolute impact
        explanations.sort(key=lambda x: x["impact"], reverse=True)

        return {
            "explanations": explanations,
            "base_value": float(self.explainer.expected_value[1])
            if isinstance(self.explainer.expected_value, (list, np.ndarray))
            else float(self.explainer.expected_value),
        }

    def get_shap_summary_data(self, X: pd.DataFrame) -> dict:
        """Return data needed for SHAP summary plots."""
        sv = self.compute_shap_values(X)
        return {
            "shap_values": sv,
            "features": X,
            "feature_names": list(X.columns),
        }
