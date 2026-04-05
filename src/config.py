import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    # Data
    dataset_url: str = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    dataset_path: str = "./data/diabetes.csv"
    feature_names: list[str] = field(default_factory=lambda: [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
    ])
    target_name: str = "Outcome"

    # Training
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5

    # Paths
    best_model_path: str = "./models/best_model.joblib"
    scaler_path: str = "./models/scaler.joblib"
    all_results_path: str = "./models/all_results.joblib"

    # Risk thresholds
    low_risk_threshold: float = 0.30
    moderate_risk_threshold: float = 0.60


settings = Settings()
