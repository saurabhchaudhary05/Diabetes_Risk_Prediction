"""
Data Processor & EDA Engine
============================
Loads the Pima Indians Diabetes dataset, handles missing values,
performs feature engineering, and provides rich EDA statistics.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from src.config import settings


class DataProcessor:
    """Handles data loading, cleaning, feature engineering, and splitting."""

    def __init__(self):
        self.df: pd.DataFrame | None = None
        self.df_clean: pd.DataFrame | None = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.feature_names = settings.feature_names

    def load_data(self, path: str | None = None) -> pd.DataFrame:
        """Load dataset from CSV or download if not present."""
        data_path = path or settings.dataset_path

        if not os.path.exists(data_path):
            # Download the dataset
            os.makedirs(os.path.dirname(data_path), exist_ok=True)
            df = pd.read_csv(
                settings.dataset_url,
                header=None,
                names=settings.feature_names + [settings.target_name],
            )
            df.to_csv(data_path, index=False)
        else:
            df = pd.read_csv(data_path)

        self.df = df.copy()
        return df

    def clean_data(self) -> pd.DataFrame:
        """Handle missing/zero values and create engineered features."""
        if self.df is None:
            self.load_data()

        df = self.df.copy()

        # In Pima dataset, 0 values in these columns are biologically impossible → treat as missing
        zero_invalid_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
        for col in zero_invalid_cols:
            if col in df.columns:
                df[col] = df[col].replace(0, np.nan)

        # Impute with median (grouped by Outcome for smarter imputation)
        for col in zero_invalid_cols:
            if col in df.columns:
                df[col] = df.groupby(settings.target_name)[col].transform(
                    lambda x: x.fillna(x.median())
                )

        # ── Feature Engineering ──
        # BMI categories
        df["BMI_Category"] = pd.cut(
            df["BMI"],
            bins=[0, 18.5, 25, 30, 100],
            labels=[0, 1, 2, 3],  # underweight, normal, overweight, obese
        ).astype(float)

        # Glucose categories
        df["Glucose_Category"] = pd.cut(
            df["Glucose"],
            bins=[0, 99, 126, 300],
            labels=[0, 1, 2],  # normal, prediabetic, diabetic range
        ).astype(float)

        # Age groups
        df["Age_Group"] = pd.cut(
            df["Age"],
            bins=[0, 30, 45, 60, 100],
            labels=[0, 1, 2, 3],
        ).astype(float)

        # Insulin resistance proxy
        df["Insulin_Glucose_Ratio"] = df["Insulin"] / (df["Glucose"] + 1)

        # Pregnancy risk factor
        df["High_Pregnancies"] = (df["Pregnancies"] >= 6).astype(float)

        self.df_clean = df
        return df

    def get_features_and_target(self) -> tuple[pd.DataFrame, pd.Series]:
        """Return feature matrix and target vector from cleaned data."""
        if self.df_clean is None:
            self.clean_data()

        feature_cols = [c for c in self.df_clean.columns if c != settings.target_name]
        X = self.df_clean[feature_cols]
        y = self.df_clean[settings.target_name]
        return X, y

    def split_and_scale(self) -> dict:
        """Split into train/test, scale features, and return everything."""
        X, y = self.get_features_and_target()

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=settings.test_size,
            random_state=settings.random_state,
            stratify=y,
        )

        # Fit scaler on training data only
        self.scaler.fit(self.X_train)
        X_train_scaled = pd.DataFrame(
            self.scaler.transform(self.X_train),
            columns=self.X_train.columns,
            index=self.X_train.index,
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(self.X_test),
            columns=self.X_test.columns,
            index=self.X_test.index,
        )

        # Save scaler
        os.makedirs(os.path.dirname(settings.scaler_path), exist_ok=True)
        joblib.dump(self.scaler, settings.scaler_path)

        return {
            "X_train": X_train_scaled,
            "X_test": X_test_scaled,
            "y_train": self.y_train,
            "y_test": self.y_test,
            "feature_names": list(X.columns),
            "train_size": len(X_train_scaled),
            "test_size": len(X_test_scaled),
        }

    # ────────────── EDA Statistics ──────────────

    def get_eda_stats(self) -> dict:
        """Return comprehensive EDA statistics."""
        if self.df is None:
            self.load_data()

        df = self.df
        target = settings.target_name

        return {
            "shape": df.shape,
            "dtypes": df.dtypes.to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "zero_counts": {
                col: int((df[col] == 0).sum())
                for col in settings.feature_names
            },
            "class_distribution": df[target].value_counts().to_dict(),
            "class_balance_ratio": round(
                df[target].value_counts()[1] / df[target].value_counts()[0], 3
            ),
            "describe": df.describe().to_dict(),
            "correlations": df.corr(numeric_only=True)[target].drop(target).sort_values(
                ascending=False
            ).to_dict(),
        }

    def get_correlation_matrix(self) -> pd.DataFrame:
        """Return full correlation matrix."""
        if self.df is None:
            self.load_data()
        return self.df.corr(numeric_only=True)

    def get_feature_distributions(self) -> dict:
        """Return distribution stats for each feature."""
        if self.df is None:
            self.load_data()

        distributions = {}
        for col in settings.feature_names:
            distributions[col] = {
                "mean": round(self.df[col].mean(), 2),
                "std": round(self.df[col].std(), 2),
                "median": round(self.df[col].median(), 2),
                "skew": round(self.df[col].skew(), 3),
                "kurtosis": round(self.df[col].kurtosis(), 3),
                "q25": round(self.df[col].quantile(0.25), 2),
                "q75": round(self.df[col].quantile(0.75), 2),
                "iqr": round(
                    self.df[col].quantile(0.75) - self.df[col].quantile(0.25), 2
                ),
            }
        return distributions

    def detect_outliers_iqr(self) -> dict:
        """Detect outliers using IQR method."""
        if self.df is None:
            self.load_data()

        outliers = {}
        for col in settings.feature_names:
            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            n_outliers = int(((self.df[col] < lower) | (self.df[col] > upper)).sum())
            outliers[col] = {
                "count": n_outliers,
                "percentage": round(n_outliers / len(self.df) * 100, 1),
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
            }
        return outliers
