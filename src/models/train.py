import os

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocessing import build_preprocessor


X_TRAIN_PATH = "data/split/X_train.csv"
Y_TRAIN_PATH = "data/split/y_train.csv"

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "logistic_regression_pipeline.joblib")


def main():
    # Load training data
    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze("columns")

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")

    # Build preprocessing + model pipeline
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    # Fit ONLY on training data
    pipeline.fit(X_train, y_train)

    # Save the complete pipeline
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print("Training completed successfully.")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
