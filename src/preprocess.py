
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def load_and_split_data():

    # Load dataset
    data_path = Path(__file__).resolve().parents[1] / "data/churn.csv"
    df = pd.read_csv(data_path)

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Remove unnecessary column
    df = df.drop(columns=["customerID"])

    # Convert target into binary values
    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    # Separate features and target
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # Split dataset
    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


def build_preprocessor(X):

    # Identify column types
    numerical = X.select_dtypes(include="number").columns
    categorical = X.select_dtypes(exclude="number").columns

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numerical_pipeline, numerical),
        ("cat", categorical_pipeline, categorical)
    ])


if __name__ == "__main__":

    X_train, X_test, y_train, y_test = load_and_split_data()

    preprocessor = build_preprocessor(X_train)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("Training shape:", X_train_processed.shape)
    print("Testing shape:", X_test_processed.shape)
    print("Preprocessing completed successfully!")
