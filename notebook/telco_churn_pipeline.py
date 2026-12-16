"""
Telco Customer Churn Prediction Pipeline
Converts EDA findings into a clean, leak-free preprocessing, feature engineering,
cross-validation, and evaluation workflow (notebook-only, no deployment artifacts).
"""

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    recall_score,
    precision_score,
    f1_score,
)


def load_and_clean_data(filepath: str | Path) -> pd.DataFrame:
    """Load raw Telco dataset and apply deterministic schema & missing-value fixes."""
    df = pd.read_csv(filepath)

    # Drop unique identifier
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Coerce TotalCharges (contains whitespace for tenure == 0 customers) and fill with 0.0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Encode binary target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    return df


def engineer_and_select_features(df: pd.DataFrame, drop_low_signal: bool = True) -> pd.DataFrame:
    """
    Create domain-specific features derived from EDA findings and drop low-signal columns.
    All transformations here are stateless row-level operations (no data leakage).
    """
    df = df.copy()

    # 1. Count active add-on services (strong retention signal in EDA)
    addon_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    df["num_addon_services"] = (df[addon_cols] == "Yes").sum(axis=1)

    # 2. Automatic payment flag (manual/electronic checks showed ~45% churn vs ~15-17% auto)
    df["is_auto_pay"] = df["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)

    # 3. Ratio of actual cumulative spend vs. current monthly rate * tenure
    expected_spend = df["tenure"] * df["MonthlyCharges"]
    df["spend_ratio"] = np.where(
        expected_spend > 0,
        df["TotalCharges"] / expected_spend,
        1.0,
    )

    # 4. Feature selection: drop features with near-zero churn separation in EDA
    if drop_low_signal:
        low_signal_cols = [col for col in ["gender", "PhoneService"] if col in df.columns]
        df = df.drop(columns=low_signal_cols)

    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create leak-free preprocessing pipeline for numerical and categorical features."""
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def evaluate_models_cv(X_train: pd.DataFrame, y_train: pd.Series, preprocessor: ColumnTransformer) -> pd.DataFrame:
    """Compare baseline models using Stratified 5-Fold CV prioritizing Recall."""
    models = {
        "LogisticRegression (Balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "RandomForest (Balanced)": RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["recall", "precision", "f1", "roc_auc", "average_precision"]

    results = []
    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        results.append(
            {
                "Model": name,
                "Recall (CV)": scores["test_recall"].mean(),
                "Precision (CV)": scores["test_precision"].mean(),
                "F1 (CV)": scores["test_f1"].mean(),
                "ROC-AUC (CV)": scores["test_roc_auc"].mean(),
                "PR-AUC (CV)": scores["test_average_precision"].mean(),
            }
        )

    return pd.DataFrame(results).sort_values(by="Recall (CV)", ascending=False)


def find_optimal_threshold(y_true: pd.Series, y_probs: np.ndarray, min_precision: float = 0.50) -> float:
    """
    Select probability threshold maximizing Recall subject to a minimum Precision floor
    (prevents excessive false positives in retention outreach).
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    # Align lengths (precision_recall_curve returns n+1 precision/recall values)
    precisions, recalls = precisions[:-1], recalls[:-1]

    valid_idx = np.where(precisions >= min_precision)[0]
    if len(valid_idx) == 0:
        return 0.5

    best_idx = valid_idx[np.argmax(recalls[valid_idx])]
    return float(thresholds[best_idx])


def main() -> None:
    data_path = Path("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path.resolve()}")

    # 1. Load, clean, and engineer features
    df = load_and_clean_data(data_path)
    df = engineer_and_select_features(df, drop_low_signal=True)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # 2. Stratified Train / Validation / Test Split (60 / 20 / 20)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )

    # 3. Cross-Validation Model Comparison
    preprocessor = build_preprocessor(X_train)
    cv_summary = evaluate_models_cv(X_train, y_train, preprocessor)
    print("=== 5-Fold Stratified CV Results (Prioritizing Recall) ===")
    print(cv_summary.to_string(index=False))

    # 4. Fit Top Model & Tune Classification Threshold on Validation Set
    best_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train)),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            ),
        ]
    )
    best_pipe.fit(X_train, y_train)

    val_probs = best_pipe.predict_proba(X_val)[:, 1]
    optimal_thresh = find_optimal_threshold(y_val, val_probs, min_precision=0.50)

    # 5. Final Hold-Out Test Evaluation
    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= optimal_thresh).astype(int)

    print(f"\n=== Final Test Evaluation (Threshold = {optimal_thresh:.3f}) ===")
    print(f"Recall:    {recall_score(y_test, test_preds):.4f}")
    print(f"Precision: {precision_score(y_test, test_preds):.4f}")
    print(f"F1 Score:  {f1_score(y_test, test_preds):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, test_probs):.4f}")
    print(f"PR-AUC:    {average_precision_score(y_test, test_probs):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_preds))
    print("\nClassification Report:")
    print(classification_report(y_test, test_preds, target_names=["No Churn", "Churn"]))


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Telco Customer Churn training pipeline.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv"),
        help="Path to the raw Telco Customer Churn CSV file.",
    )
    return parser.parse_args()
