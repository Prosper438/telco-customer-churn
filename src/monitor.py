import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_PATH = PROJECT_ROOT / "data" / "reference.parquet"
CURRENT_PATH = PROJECT_ROOT / "logs" / "predictions.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"

CATEGORICAL_FEATURES = [
    "SeniorCitizen",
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
NUMERICAL_FEATURES = ["tenure", "MonthlyCharges"]
SELECTED_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def run_drift_report() -> Path:
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Reference dataset not found at {REFERENCE_PATH}")
    if not CURRENT_PATH.exists():
        raise FileNotFoundError(f"Current prediction log not found at {CURRENT_PATH}")

    logger.info("Loading reference data from %s...", REFERENCE_PATH)
    reference_df = pd.read_parquet(REFERENCE_PATH)

    logger.info("Loading current predictions from %s...", CURRENT_PATH)
    current_df = pd.read_csv(CURRENT_PATH)

    # Align strictly to the 16 model features (and matching types)
    ref_features = reference_df[SELECTED_FEATURES].copy()
    cur_features = current_df[SELECTED_FEATURES].copy()

    ref_features["SeniorCitizen"] = ref_features["SeniorCitizen"].astype(int)
    cur_features["SeniorCitizen"] = cur_features["SeniorCitizen"].astype(int)
    for col in NUMERICAL_FEATURES:
        ref_features[col] = ref_features[col].astype(float)
        cur_features[col] = cur_features[col].astype(float)

    data_def = DataDefinition(
        numerical_columns=NUMERICAL_FEATURES,
        categorical_columns=CATEGORICAL_FEATURES,
    )
    ref_dataset = Dataset.from_pandas(ref_features, data_definition=data_def)
    cur_dataset = Dataset.from_pandas(cur_features, data_definition=data_def)

    logger.info(
        "Running Evidently DataDriftPreset (reference=%d rows, current=%d rows)...",
        len(ref_features),
        len(cur_features),
    )

    report = Report([DataDriftPreset()])
    my_eval = report.run(current_data=cur_dataset, reference_data=ref_dataset)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = REPORTS_DIR / f"drift_report_{timestamp}.html"
    my_eval.save_html(str(output_path))

    logger.info("Drift report saved to %s", output_path)
    return output_path


if __name__ == "__main__":
    run_drift_report()
