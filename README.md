# Customer Churn Prediction — End-to-End MLOps

[![CI/CD](https://github.com/darshanramani/mlops-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/darshanramani/mlops-churn-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.14-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED)

An end-to-end machine learning engineering project that predicts customer churn and delivers a trained model through a containerized REST API. The project demonstrates automated training, API integration testing, container verification, image publishing and cloud deployment.

**[Live API](https://mlops-churn-prediction-if0m.onrender.com/) · [Interactive Swagger demo](https://mlops-churn-prediction-if0m.onrender.com/docs) · [CI/CD runs](https://github.com/darshanramani/mlops-churn-prediction/actions)**

> The free cloud instance may take time to wake after inactivity. Use synthetic customer inputs only.

## Architecture

```mermaid
flowchart TD
    A[Developer pushes code] --> B[GitHub Actions]
    D[Telco churn dataset] --> C[Preprocessing and model training]
    B --> C
    C --> E[Serialized sklearn pipeline]
    E --> F[Pytest API integration tests]
    F --> G[Docker build]
    G --> H[Container health check]
    H --> I[GHCR: latest and commit SHA tags]
    I --> J[Render deploy hook]
    J --> K[Render web service]
    L[Client / Swagger UI] <-->|JSON over HTTPS| K
```

Publishing and deployment are restricted to successful main-branch runs, excluding pull requests. The deployment hook is stored in GitHub Actions Secrets.

### Inference flow

```mermaid
flowchart LR
    A[JSON customer data] --> B[Pydantic validation]
    B --> C[Saved preprocessing pipeline]
    C --> D[Logistic Regression]
    D --> E[Class and churn probability]
```

## Technology stack

| Layer | Tools |
| --- | --- |
| Data and ML | Pandas, NumPy, scikit-learn, Logistic Regression |
| Model persistence | Joblib |
| Model serving | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest, HTTPX, Thunder Client |
| Packaging | Docker |
| Automation | GitHub Actions, YAML |
| Registry and hosting | GHCR, Render |

## Model and dataset

The project uses the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The binary target indicates whether a customer churned. The pipeline handles missing values, scales numeric features and one-hot encodes categorical features. Preprocessing is fitted only on training data, using a stratified 80/20 split with a fixed random seed. The trained classifier and preprocessing are serialized together to keep inference consistent with training.

The training script prints accuracy, precision, recall, F1, ROC-AUC, a confusion matrix and a classification report. Run the training command below to obtain actual evaluation results; no unverified scores are reported here.

## Run locally

Prerequisites: Git and Python 3.14. Run from the repository root.

```bash
git clone https://github.com/darshanramani/mlops-churn-prediction.git
cd mlops-churn-prediction
python -m venv venv
```

Activate the environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source venv/bin/activate
```

Ensure `data/churn.csv` exists (obtain the dataset from its source if needed), then run:

```bash
python -m pip install -r requirements.txt
python src/train.py
python -m pytest -v
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs>.

## Run with Docker

Use the prebuilt public image without installing Python or training locally:

```bash
docker pull ghcr.io/darshanramani/mlops-churn-prediction:latest
docker run --rm -p 127.0.0.1:8000:8000 ghcr.io/darshanramani/mlops-churn-prediction:latest
```

Alternatively, train locally first to generate `models/model.joblib`, then build your own image:

```bash
docker build -t churn-api:local .
docker run --rm -p 127.0.0.1:8000:8000 churn-api:local
```

Run one container at a time on port 8000.

## API reference

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Application information |
| GET | `/health` | Health check |
| POST | `/predict` | Predict customer churn |
| GET | `/docs` | Swagger UI |

### Example request

Send JSON to `POST /predict` with `Content-Type: application/json`:

```json
{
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
```

Example response (observed during local API testing; current predictions may differ):

```json
{
  "prediction": 1,
  "churn_probability": 0.7626,
  "status": "Churn"
}
```

`1` indicates churn and `0` indicates stay. Invalid required fields or out-of-range values can return HTTP 422.

## Testing and CI/CD

Six automated API integration tests cover the root endpoint, health check, valid prediction, negative tenure, missing fields and invalid gender. The workflow in `.github/workflows/ci.yml` trains the model, runs tests, builds the inference image, verifies container readiness and publishes commit-tagged images to GHCR. Render is notified through a secret deploy hook after a successful eligible run. Deployment completion is verified through the Render dashboard and live API.

## Repository layout

```text
.github/workflows/ci.yml  # CI/CD workflow
app/                     # API and request schemas
data/                    # Training dataset
src/                     # Preprocessing, training, inference scripts
tests/                   # API integration tests
models/                  # Generated model (after training)
Dockerfile               # Inference container recipe
.dockerignore            # Build context exclusions
requirements.txt         # Python dependencies
```

## Limitations and next steps

- Portfolio demonstration, not a production-ready customer decision system.
- Free hosting may sleep and has limited compute resources.
- Add model quality thresholds, drift monitoring, structured logs and authentication.
- Add automated cloud release verification and stronger release controls.
- Assess model fairness, data provenance and dataset redistribution rights before operational use.

## Author

Darshan Ramani — [GitHub](https://github.com/darshanramani)
