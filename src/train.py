import argparse
import logging
import os
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE_PATH = PROJECT_ROOT / "data" / "reference.parquet"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "Telco-Customer-Churn.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
DEFAULT_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5002")

CATEGORICAL_FEATURES = [
    "Partner",
    "Dependents",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
CONTINUOUS_FEATURES = ["tenure", "MonthlyCharges"]
BINARY_FEATURES = ["SeniorCitizen"]
SELECTED_FEATURES = BINARY_FEATURES + CATEGORICAL_FEATURES + CONTINUOUS_FEATURES
TARGET_COL = "Churn"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and track the Telco Customer Churn pipeline with MLflow."
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--reference-path", type=Path, default=DEFAULT_REFERENCE_PATH)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="telco-churn-prediction",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=DEFAULT_TRACKING_URI,
        help="MLflow tracking server URI or database backend URI.",
    )
    return parser.parse_args()


def load_and_prepare_data(data_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)
    required_cols = set(SELECTED_FEATURES + [TARGET_COL])
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise KeyError(f"Missing required columns: {sorted(missing_cols)}")

    X = df[SELECTED_FEATURES].copy()
    y = df[TARGET_COL].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Target column 'Churn' contains unexpected values.")

    return X, y


def build_pipeline(alpha: float = 1.0, random_state: int = 42) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("continuous", StandardScaler(), CONTINUOUS_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
        ]
    )
    classifier = LogisticRegression(
        alpha=alpha,
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def evaluate_split(
    pipeline: Pipeline, X_split: pd.DataFrame, y_split: pd.Series, prefix: str
) -> dict[str, float]:
    y_pred = pipeline.predict(X_split)
    y_prob = pipeline.predict_proba(X_split)[:, 1]
    metrics = {
        f"{prefix}_recall": float(recall_score(y_split, y_pred)),
        f"{prefix}_roc_auc": float(roc_auc_score(y_split, y_prob)),
    }
    logger.info(
        "%s Set -> Recall: %.4f | ROC-AUC: %.4f",
        prefix.capitalize(),
        metrics[f"{prefix}_recall"],
        metrics[f"{prefix}_roc_auc"],
    )
    return metrics


def main() -> None:
    args = parse_args()

    try:
        X, y = load_and_prepare_data(args.data_path)

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=args.random_state
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=args.random_state
        )

        # Configure MLflow tracking server / backend URI
        logger.info("Connecting to MLflow tracking URI: %s", args.tracking_uri)
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment(args.experiment_name)

        with mlflow.start_run(run_name=f"logreg_alpha_{args.alpha}"):
            # 1. Log hyperparameters and metadata
            mlflow.log_params({
                "model_type": "LogisticRegression",
                "alpha": args.alpha,
                "class_weight": "balanced",
                "random_state": args.random_state,
                "num_features": len(SELECTED_FEATURES),
            })

            # 2. Train pipeline
            logger.info("Fitting pipeline with alpha=%s...", args.alpha)
            pipeline = build_pipeline(alpha=args.alpha, random_state=args.random_state)
            pipeline.fit(X_train, y_train)

            # 3. Evaluate & log metrics
            val_metrics = evaluate_split(pipeline, X_val, y_val, "val")
            test_metrics = evaluate_split(pipeline, X_test, y_test, "test")
            mlflow.log_metrics({**val_metrics, **test_metrics})

            logger.info(
                "Test Classification Report:\n%s",
                classification_report(y_test, pipeline.predict(X_test)),
            )

            # 4. Log model to MLflow & export joblib for FastAPI serving
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="churn_model",
                input_example=X_train.head(2),
            )

            args.model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipeline, args.model_path, compress=3)
            logger.info("Saved joblib model to %s and logged MLflow run.", args.model_path)
            
            # 5. Save reference baseline for Evidently monitoring
            reference_df = X_train.copy()
            reference_df["prediction"] = pipeline.predict(X_train)
            reference_df["churn_probability"] = pipeline.predict_proba(X_train)[:, 1]
            reference_df[TARGET_COL] = y_train.values

            args.reference_path.parent.mkdir(parents=True, exist_ok=True)
            reference_df.to_parquet(args.reference_path, index=False)
            logger.info("Saved reference dataset (%d rows) to %s", len(reference_df), args.reference_path)


    except (FileNotFoundError, KeyError, ValueError) as exc:
        logger.error("Data/Configuration error: %s", exc)
        sys.exit(1)
    except Exception:
        logger.exception("Unexpected failure during model training.")
        sys.exit(1)


if __name__ == "__main__":
    main()
