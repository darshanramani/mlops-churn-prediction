
from fastapi.testclient import TestClient
from app.main import app


# Initialize test client
client = TestClient(app)


# Sample customer data
valid_customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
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
    "MonthlyCharges": 95.5,
    "TotalCharges": 191.0
}


# Test 1: Root endpoint
def test_root():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["version"] == "1.0.0"


# Test 2: Health endpoint
def test_health():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


# Test 3: Valid prediction
def test_valid_prediction():

    response = client.post(
        "/predict",
        json=valid_customer
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert 0 <= result["churn_probability"] <= 1

    expected_status = (
        "Churn" if result["prediction"] == 1
        else "Stay"
    )

    assert result["status"] == expected_status


# Test 4: Negative tenure
def test_invalid_tenure():

    customer = valid_customer.copy()
    customer["tenure"] = -5

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# Test 5: Missing required field
def test_missing_field():

    customer = valid_customer.copy()
    del customer["MonthlyCharges"]

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422


# Test 6: Invalid gender
def test_invalid_gender():

    customer = valid_customer.copy()
    customer["gender"] = "Unknown"

    response = client.post(
        "/predict",
        json=customer
    )

    assert response.status_code == 422
