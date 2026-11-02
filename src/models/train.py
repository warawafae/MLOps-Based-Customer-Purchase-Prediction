import json
import os
import tempfile

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features.preprocessing import build_preprocessor

X_TRAIN_PATH = "data/split/X_train.csv"
Y_TRAIN_PATH = "data/split/y_train.csv"
PARAMS_PATH = "params.yaml"

MODEL_DIR = "models"
RUN_IDS_PATH = os.path.join(MODEL_DIR, "run_ids.json")

EXPERIMENT_NAME = "purchase-intention"

# name in params.yaml -> scikit-learn class
MODEL_CLASSES = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}


def load_train_params():
    with open(PARAMS_PATH) as f:
        return yaml.safe_load(f)["train"]


def train_one(name, model_params, X_train, y_train):
    """Train one model inside its own MLflow run. Returns the MLflow run id."""
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", MODEL_CLASSES[name](**model_params)),
    ])

    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(model_params)
        mlflow.log_param("model_type", name)
        mlflow.log_param("n_train_rows", X_train.shape[0])
        mlflow.log_param("n_features", X_train.shape[1])

        # Fit ONLY on training data
        pipeline.fit(X_train, y_train)

        # Save in MLflow format, then upload as plain artifacts under "model/"
        with tempfile.TemporaryDirectory() as tmp:
            local_model_dir = os.path.join(tmp, "model")
            mlflow.sklearn.save_model(
                pipeline, local_model_dir, serialization_format="cloudpickle"
            )
            mlflow.log_artifacts(local_model_dir, artifact_path="model")

        run_id = run.info.run_id

    # Local copy used by DVC and the API
    model_path = os.path.join(MODEL_DIR, f"{name}_pipeline.joblib")
    joblib.dump(pipeline, model_path)
    print(f"[{name}] trained, saved to {model_path} (run {run_id})")
    return run_id


def main():
    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze("columns")
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    mlflow.set_experiment(EXPERIMENT_NAME)

    run_ids = {}
    for name, model_params in load_train_params().items():
        run_ids[name] = train_one(name, model_params, X_train, y_train)

    # evaluate.py uses this to log metrics on the right run
    with open(RUN_IDS_PATH, "w") as f:
        json.dump(run_ids, f, indent=4)

    print("Training completed successfully.")


if __name__ == "__main__":
    main()
