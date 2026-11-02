import json
import os

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

X_TEST_PATH = "data/split/X_test.csv"
Y_TEST_PATH = "data/split/y_test.csv"

MODEL_DIR = "models"
RUN_IDS_PATH = os.path.join(MODEL_DIR, "run_ids.json")

METRICS_DIR = "reports"
BEST_METRICS_PATH = os.path.join(METRICS_DIR, "metrics.json")
COMPARISON_PATH = os.path.join(METRICS_DIR, "comparison.json")

EXPERIMENT_NAME = "purchase-intention"

# Metric used to pick the best model (F1 suits the imbalanced classes)
SELECTION_METRIC = "f1_score"


def evaluate_model(name, X_test, y_test):
    """Compute all metrics for one saved pipeline."""
    model = joblib.load(os.path.join(MODEL_DIR, f"{name}_pipeline.joblib"))

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]  # probability of Revenue = 1

    cm = confusion_matrix(y_test, y_pred)

    print(f"\n===== {name.upper()} =====")
    print(f"Confusion matrix:\n{cm}")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Purchase", "Purchase"],
            zero_division=0,
        )
    )

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": cm.tolist(),
    }


def log_to_mlflow(name, run_id, metrics, metrics_path):
    """Attach the metrics to the training run of this model."""
    tn, fp, fn, tp = (v for row in metrics["confusion_matrix"] for v in row)
    scalars = {k: v for k, v in metrics.items() if k != "confusion_matrix"}
    scalars.update({"tn": tn, "fp": fp, "fn": fn, "tp": tp})

    try:
        run = mlflow.start_run(run_id=run_id)
    except Exception:
        # Training run not found in this MLflow store (e.g. another machine)
        run = mlflow.start_run(run_name=f"{name}_evaluation")
    with run:
        mlflow.log_metrics(scalars)
        mlflow.log_artifact(metrics_path)


def main():
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze("columns")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    if not os.path.exists(RUN_IDS_PATH):
        raise RuntimeError("models/run_ids.json not found. Run the train step first.")
    with open(RUN_IDS_PATH) as f:
        run_ids = json.load(f)

    os.makedirs(METRICS_DIR, exist_ok=True)
    mlflow.set_experiment(EXPERIMENT_NAME)

    all_metrics = {}
    for name, run_id in run_ids.items():
        metrics = evaluate_model(name, X_test, y_test)
        all_metrics[name] = metrics

        path = os.path.join(METRICS_DIR, f"metrics_{name}.json")
        with open(path, "w") as f:
            json.dump(metrics, f, indent=4)

        log_to_mlflow(name, run_id, metrics, path)

    # Pick the best model and write the comparison
    best = max(all_metrics, key=lambda n: all_metrics[n][SELECTION_METRIC])

    comparison = {
        "selection_metric": SELECTION_METRIC,
        "best_model": best,
        "models": {
            n: {k: v for k, v in m.items() if k != "confusion_matrix"}
            for n, m in all_metrics.items()
        },
    }
    with open(COMPARISON_PATH, "w") as f:
        json.dump(comparison, f, indent=4)

    # metrics.json keeps its original format and now holds the best model
    with open(BEST_METRICS_PATH, "w") as f:
        json.dump(all_metrics[best], f, indent=4)

    print("\n===== COMPARISON =====")
    for n, m in comparison["models"].items():
        print(
            f"{n:20s} f1={m['f1_score']:.4f} recall={m['recall']:.4f} "
            f"precision={m['precision']:.4f} roc_auc={m['roc_auc']:.4f}"
        )
    print(f"\nBest model by {SELECTION_METRIC}: {best}")
    print(f"Saved: {BEST_METRICS_PATH}, {COMPARISON_PATH}, per-model files in {METRICS_DIR}/")


if __name__ == "__main__":
    main()
