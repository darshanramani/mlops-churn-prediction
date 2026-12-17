import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from preprocess import load_and_split_data, build_preprocessor


def train_model():

    # Load training and testing data
    X_train, X_test, y_train, y_test = load_and_split_data()

    # Create preprocessing pipeline
    preprocessor = build_preprocessor(X_train)

    # Combine preprocessing and ML model
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    # Train model
    model.fit(X_train, y_train)

    # Generate predictions
    y_pred = model.predict(X_test)

    # Generate churn probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Evaluate model
    print("Model Evaluation")
    print("--------------------------")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return model

if __name__ == "__main__":

    model = train_model()

    # Define model path
    model_path = (
        Path(__file__).resolve().parents[1]
        / "models"
        / "model.joblib"
    )

    # Create directory if it doesn't exist
    model_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Save trained pipeline
    joblib.dump(model, model_path)

    print(f"\nModel saved successfully: {model_path}")
