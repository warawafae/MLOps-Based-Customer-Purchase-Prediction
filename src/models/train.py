import os
import tempfile

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocessing import build_preprocessor


X_TRAIN_PATH = "data/split/X_train.csv"
Y_TRAIN_PATH = "data/split/y_train.csv"

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "logistic_regression_pipeline.joblib")

EXPERIMENT_NAME = "purchase-intention"

MODEL_PARAMS = {
    "max_iter": 1000,
    "class_weight": "balanced",
    "random_state": 42,
}


def main():
    # Load training data
    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze("columns")

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")

    # Build preprocessing + model pipeline
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(**MODEL_PARAMS)),
    ])

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="logistic_regression"):
        mlflow.log_params(MODEL_PARAMS)
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("n_train_rows", X_train.shape[0])
        mlflow.log_param("n_features", X_train.shape[1])

        # Fit ONLY on training data
        pipeline.fit(X_train, y_train)

        # Save the pipeline in MLflow format, then upload it as plain run
        # artifacts under "model/" (works on hosted servers like DagsHub)
        with tempfile.TemporaryDirectory() as tmp:
            local_model_dir = os.path.join(tmp, "model")
            mlflow.sklearn.save_model(pipeline, local_model_dir)
            mlflow.log_artifacts(local_model_dir, artifact_path="model")

    # Keep saving the joblib file so the DVC stage still works
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print("Training completed successfully.")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
