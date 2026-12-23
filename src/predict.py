import csv
import logging
from flask import Flask, jsonify, request, send_file
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
MODEL_PATH = Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))

DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "predictions.csv"
PREDICTION_LOG_PATH = Path(os.getenv("PREDICTION_LOG_PATH", DEFAULT_LOG_PATH))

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

LOG_COLUMNS = ["timestamp"] + SELECTED_FEATURES + [
    "churn_probability",
    "churn_prediction",
]
_log_lock = threading.Lock()

app = Flask(__name__)

# Load model once at startup
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model artifact not found at {MODEL_PATH}. Run 'python src/train.py' first."
    )

logger.info("Loading churn pipeline from %s...", MODEL_PATH)
pipeline = joblib.load(MODEL_PATH)
logger.info("Model loaded successfully.")


def log_prediction(record: dict, churn_prob: float, churn_pred: bool) -> None:
    """Append a single live prediction record to the CSV log safely."""
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **record,
        "churn_probability": round(churn_prob, 4),
        "churn_prediction": churn_pred,
    }
    with _log_lock:
        PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        write_header = not PREDICTION_LOG_PATH.exists() or PREDICTION_LOG_PATH.stat().st_size == 0
        with PREDICTION_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)


@app.route("/", methods=["GET"])
def index() -> tuple:
    return jsonify(
        {
            "service": "Telco Customer Churn Prediction API",
            "status": "running",
            "endpoints": {
                "health": "GET /health",
                "predict": "POST /predict",
            },
        }
    ), 200


@app.route("/health", methods=["GET"])
def health() -> tuple:
    return jsonify(
        {
            "status": "healthy",
            "model_path": str(MODEL_PATH),
            "prediction_log_path": str(PREDICTION_LOG_PATH),
        }
    ), 200

LOGS_TOKEN = os.getenv("LOGS_TOKEN")

@app.route("/logs", methods=["GET"])
def get_logs():
    token = request.headers.get("X-Logs-Token") or request.args.get("token")
    if not LOGS_TOKEN or token != LOGS_TOKEN:
        return jsonify({"error": "Unauthorized"}), 401
    if not PREDICTION_LOG_PATH.exists():
        return jsonify({"error": "No predictions logged yet"}), 404
    return send_file(PREDICTION_LOG_PATH, as_attachment=True, download_name="predictions.csv")

@app.route("/predict", methods=["POST"])
def predict() -> tuple:
    payload = request.get_json(silent=True)
    if not payload or not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400

    # Check for missing features
    missing = [feat for feat in SELECTED_FEATURES if feat not in payload]
    if missing:
        return jsonify({"error": "Missing required features.", "missing": missing}), 400

    try:
        # Build single-row DataFrame preserving exact feature order & types
        record = {feat: payload[feat] for feat in SELECTED_FEATURES}
        record["SeniorCitizen"] = int(record["SeniorCitizen"])
        for col in CONTINUOUS_FEATURES:
            record[col] = float(record[col])

        df = pd.DataFrame([record], columns=SELECTED_FEATURES)

        churn_prob = float(pipeline.predict_proba(df)[0, 1])
        churn_pred = bool(churn_prob >= 0.5)

        try:
            log_prediction(record, churn_prob, churn_pred)
        except Exception:
            logger.exception("Failed to log prediction to %s.", PREDICTION_LOG_PATH)

        return (
            jsonify(
                {
                    "churn_probability": round(churn_prob, 4),
                    "churn_prediction": churn_pred,
                }
            ),
            200,
        )

    except (ValueError, TypeError) as exc:
        logger.warning("Invalid input data types: %s", exc)
        return jsonify({"error": f"Invalid feature value or type: {exc}"}), 400
    except Exception:
        logger.exception("Unexpected error during prediction.")
        return jsonify({"error": "Internal server error during prediction."}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", 9696))
    app.run(host="0.0.0.0", port=port, debug=False)
