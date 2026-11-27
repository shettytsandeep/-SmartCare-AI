"""
SmartCare AI - Kaggle hospital quality model training.

Keep this file in the backend folder beside HospInfo.csv.
Run from that folder: python train_model.py

This model learns to predict the historical CMS "Hospital overall rating"
(1-5). It does not predict live beds, distance, or SmartCare patient reviews.
Those live factors will be combined separately in the Flask recommendation API.
"""

from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "HospInfo.csv"
MODEL_PATH = BASE_DIR / "hospital_model.pkl"

TARGET = "Hospital overall rating"
FEATURES = [
    "Hospital Type",
    "Hospital Ownership",
    "Emergency Services",
    "Mortality national comparison",
    "Safety of care national comparison",
    "Readmission national comparison",
    "Patient experience national comparison",
    "Effectiveness of care national comparison",
    "Timeliness of care national comparison",
    "Efficient use of medical imaging national comparison",
]


def main():
    if not CSV_PATH.is_file():
        print(f"ERROR: {CSV_PATH.name} was not found in: {BASE_DIR}")
        print("Place HospInfo.csv beside train_model.py, then run again.")
        sys.exit(1)

    print("Reading Kaggle dataset...")
    data = pd.read_csv(CSV_PATH, low_memory=False)

    missing = [name for name in [TARGET, *FEATURES] if name not in data.columns]
    if missing:
        print("ERROR: Expected columns missing from CSV:")
        for name in missing:
            print(f"  - {name}")
        print("Please check that this is the HospInfo.csv dataset.")
        sys.exit(1)

    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET]).copy()
    data = data[data[TARGET].between(1, 5)]
    data[TARGET] = data[TARGET].astype(int)

    if len(data) < 20:
        print(f"ERROR: Only {len(data)} rated rows are available.")
        sys.exit(1)

    x = data[FEATURES].copy()
    y = data[TARGET]
    for column in FEATURES:
        x[column] = x[column].fillna("Unknown").astype(str)

    stratify = y if y.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42, stratify=stratify
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                FEATURES,
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    print(f"Rated hospital rows: {len(data)}")
    print("Training Random Forest model...")
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    print("\nTRAINING COMPLETED")
    print(f"Training rows: {len(x_train)}")
    print(f"Test rows: {len(x_test)}")
    print(f"Test accuracy: {accuracy:.3f} ({accuracy * 100:.1f}%)")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURES,
            "target": TARGET,
            "test_accuracy": float(accuracy),
            "training_rows": int(len(x_train)),
            "testing_rows": int(len(x_test)),
        },
        MODEL_PATH,
    )
    print(f"\nSaved model file: {MODEL_PATH}")
    print(
        "Note: live distance, current availability, SmartCare reviews, "
        "and update freshness are not learned from this Kaggle file."
    )


if __name__ == "__main__":
    main()
