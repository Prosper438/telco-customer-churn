import pytest
from src.predict import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def get_valid_payload():
    return {
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "tenure": 3,
        "MonthlyCharges": 95.5,
    }


def test_index(client):
    res = client.get("/")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "running"


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "healthy"


def test_predict_valid_payload(client):
    res = client.post("/predict", json=get_valid_payload())
    assert res.status_code == 200
    data = res.get_json()
    assert "churn_probability" in data
    assert "churn_prediction" in data
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert isinstance(data["churn_prediction"], bool)


def test_predict_missing_feature(client):
    payload = get_valid_payload()
    payload.pop("tenure")
    res = client.post("/predict", json=payload)
    assert res.status_code == 400
    data = res.get_json()
    assert "missing" in data
    assert "tenure" in data["missing"]


def test_predict_invalid_json(client):
    res = client.post("/predict", data="not json", content_type="application/json")
    assert res.status_code == 400


def test_predict_invalid_type(client):
    payload = get_valid_payload()
    payload["MonthlyCharges"] = "invalid_number"
    res = client.post("/predict", json=payload)
    assert res.status_code == 400
