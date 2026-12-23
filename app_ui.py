import os
import requests
import streamlit as st

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📊", layout="centered")

API_URL = os.getenv("CHURN_API_URL", "http://127.0.0.1:9696/predict")


st.title("Telco Customer Churn Predictor")
st.write("Enter customer details below to estimate churn probability via the live ML API.")

with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])

    with col2:
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=0.5)

    submitted = st.form_submit_button("Predict Churn", use_container_width=True)

if submitted:
    payload = {
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
    }

    with st.spinner("Calling prediction API... (may take ~1 min if the free server is waking up)"):
        try:
            response = requests.post(API_URL, json=payload, timeout=90)
            response.raise_for_status()
            result = response.json()
            prob = result["churn_probability"]
            pred = result["churn_prediction"]

            st.subheader(f"Churn Probability: {prob * 100:.1f}%")
            st.progress(min(max(prob, 0.0), 1.0))

            if pred:
                st.error("High Risk: Customer is likely to churn.")
            else:
                st.success("Low Risk: Customer is likely to stay.")
        except requests.exceptions.RequestException as exc:
            st.error(f"Could not reach the API at {API_URL}. Error: {exc}")
