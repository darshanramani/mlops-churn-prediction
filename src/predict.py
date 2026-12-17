
import joblib
from pathlib import Path
from preprocess import load_and_split_data


# Locate saved model
model_path = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "model.joblib"
)

# Load trained pipeline
model = joblib.load(model_path)

# Load sample customer
_, X_test, _, _ = load_and_split_data()

customer = X_test.iloc[[0]]

# Make prediction
prediction = model.predict(customer)[0]

# Calculate churn probability
probability = model.predict_proba(customer)[0][1]

print("Prediction:", int(prediction))
print("Churn probability:", round(probability, 4))

print(
    "Customer will likely churn"
    if prediction == 1
    else "Customer will likely stay"
)
