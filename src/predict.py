import logging
import os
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

app = Flask(__name__)

# Load model once at startup
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model artifact not found at {MODEL_PATH}. Run 'python src/train.py' first."
    )

logger.info("Loading churn pipeline from %s...", MODEL_PATH)
pipeline = joblib.load(MODEL_PATH)
logger.info("Model loaded successfully.")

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
    return jsonify({"status": "healthy", "model_path": str(MODEL_PATH)}), 200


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
