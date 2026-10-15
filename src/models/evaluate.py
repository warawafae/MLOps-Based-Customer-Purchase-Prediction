import os
import json

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

MODEL_PATH = "models/logistic_regression_pipeline.joblib"

X_TEST_PATH = "data/split/X_test.csv"
Y_TEST_PATH = "data/split/y_test.csv"

METRICS_DIR = "reports"
METRICS_PATH = os.path.join(METRICS_DIR, "metrics.json")

EXPERIMENT_NAME = "purchase-intention"


def main():
    # 1. Charger le modèle entraîné
    model = joblib.load(MODEL_PATH)

    # 2. Charger les données de test
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze("columns")

    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    # 3. Faire les prédictions
    y_pred = model.predict(X_test)

    # Probabilité de la classe positive (Revenue = 1)
    y_proba = model.predict_proba(X_test)[:, 1]

    # 4. Calculer les métriques
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba)

    cm = confusion_matrix(y_test, y_pred)

    # 5. Afficher les résultats
    print("\n===== MODEL EVALUATION =====")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Purchase", "Purchase"],
            zero_division=0,
        )
    )

    # 6. Sauvegarder les métriques
    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }

    os.makedirs(METRICS_DIR, exist_ok=True)

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"\nMetrics saved to: {METRICS_PATH}")

    # 7. Envoyer les métriques dans le dernier run MLflow (celui de train.py)
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    if not runs:
        raise RuntimeError("No MLflow run found. Run the train step first.")

    tn, fp, fn, tp = cm.ravel()

    with mlflow.start_run(run_id=runs[0].info.run_id):
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })
        mlflow.log_artifact(METRICS_PATH)

    print(f"Metrics logged to MLflow run: {runs[0].info.run_id}")


if __name__ == "__main__":
    main()
