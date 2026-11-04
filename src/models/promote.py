"""Promotion: register the model that passed the quality gate and decide
whether it replaces the current champion in the MLflow Model Registry.

Aliases used on the registered model:
  champion   -> the version in production
  challenger -> a registered version that was not promoted
  previous   -> the former champion (target of a rollback)
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import mlflow
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

PARAMS_PATH = "params.yaml"
GATE_PATH = "reports/gate_decision.json"
COMPARISON_PATH = "reports/comparison.json"
RUN_IDS_PATH = "models/run_ids.json"
DECISION_PATH = "reports/promotion_decision.json"
JOURNAL_PATH = "reports/decision_log.jsonl"

CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous"
METRIC_KEYS = ["f1_score", "recall", "precision", "roc_auc"]


def decide(candidate, champion, p):
    """Promotion rule. Returns (promote, reason). Pure function, easy to test."""
    if champion is None:
        return True, "No champion yet: the first accepted model becomes the baseline."

    gain = candidate["f1_score"] - champion["f1_score"]
    recall_change = candidate["recall"] - champion["recall"]

    if gain < p["min_f1_improvement"]:
        return False, (
            f"F1 gain {gain:+.4f} is below the required margin "
            f"{p['min_f1_improvement']}: the champion is kept."
        )
    if recall_change < -p["max_recall_drop"]:
        return False, (
            f"Recall drops by {-recall_change:.4f}, more than the allowed "
            f"{p['max_recall_drop']}: the champion is kept."
        )
    return True, (
        f"F1 gain {gain:+.4f} meets the margin {p['min_f1_improvement']} and the "
        f"recall change {recall_change:+.4f} is within tolerance."
    )


def get_version_by_alias(client, name, alias):
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def metrics_of(client, model_version):
    """Metrics of a version: from its tags, or from its training run if the tags are missing."""
    if all(k in model_version.tags for k in METRIC_KEYS):
        return {k: float(model_version.tags[k]) for k in METRIC_KEYS}
    run_metrics = client.get_run(model_version.run_id).data.metrics
    missing = [k for k in METRIC_KEYS if k not in run_metrics]
    if missing:
        raise RuntimeError(
            f"Cannot read metrics {missing} for version {model_version.version}: "
            "no tags and the training run does not have them."
        )
    return {k: run_metrics[k] for k in METRIC_KEYS}


def register_candidate(client, name, model_type, run_id, metrics):
    """Register the run's model, reusing the version if it was already registered."""
    for mv in client.search_model_versions(f"name='{name}'"):
        if mv.run_id == run_id:
            return mv
    mv = mlflow.register_model(f"runs:/{run_id}/model", name)
    client.set_model_version_tag(name, mv.version, "model_type", model_type)
    for k in METRIC_KEYS:
        client.set_model_version_tag(name, mv.version, k, str(metrics[k]))
    return client.get_model_version(name, mv.version)


def log_decision(entry):
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
    os.makedirs(os.path.dirname(JOURNAL_PATH), exist_ok=True)
    with open(JOURNAL_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")
    with open(DECISION_PATH, "w") as f:
        json.dump(entry, f, indent=4)
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", help="model to register (default: the gate's choice)")
    args = parser.parse_args()

    with open(PARAMS_PATH) as f:
        params = yaml.safe_load(f)
    name = params["registry"]["model_name"]

    with open(GATE_PATH) as f:
        gate = json.load(f)

    # 1. Only models accepted by the quality gate can be registered
    candidate = args.candidate or gate["candidate"]
    if gate["decision"] == "rejected" or candidate is None:
        entry = log_decision({"action": "refused", "model": None,
                              "reason": "Quality gate rejected all models: nothing is registered."})
        print(entry["reason"])
        sys.exit(1)
    if not gate["models"].get(candidate, {}).get("passed"):
        entry = log_decision({"action": "refused", "model": candidate,
                              "reason": f"{candidate} did not pass the quality gate."})
        print(entry["reason"])
        sys.exit(1)

    with open(COMPARISON_PATH) as f:
        metrics = json.load(f)["models"][candidate]
    with open(RUN_IDS_PATH) as f:
        run_id = json.load(f)[candidate]

    # 2. Register the candidate and mark it as challenger
    client = MlflowClient()
    mv = register_candidate(client, name, candidate, run_id, metrics)
    client.set_registered_model_alias(name, CHALLENGER, mv.version)

    # 3. Compare with the current champion
    champion_mv = get_version_by_alias(client, name, CHAMPION)
    champion_metrics = metrics_of(client, champion_mv) if champion_mv else None

    if champion_mv and champion_mv.version == mv.version:
        entry = log_decision({"action": "no_change", "model": candidate, "version": mv.version,
                              "champion_before": mv.version, "champion_after": mv.version,
                              "reason": "This version is already the champion."})
    else:
        promote, reason = decide(metrics, champion_metrics, params["promotion"])
        before = champion_mv.version if champion_mv else None
        if promote:
            if champion_mv:
                client.set_registered_model_alias(name, PREVIOUS, champion_mv.version)
            client.set_registered_model_alias(name, CHAMPION, mv.version)
            client.delete_registered_model_alias(name, CHALLENGER)
            action, after = ("promoted" if champion_mv else "bootstrap"), mv.version
        else:
            action, after = "not_promoted", before
        entry = log_decision({"action": action, "model": candidate, "version": mv.version,
                              "champion_before": before, "champion_after": after,
                              "candidate_metrics": {k: metrics[k] for k in METRIC_KEYS},
                              "champion_metrics": champion_metrics, "reason": reason})

    print("\n===== PROMOTION =====")
    print(f"Registered model : {name}")
    print(f"Candidate        : {candidate} (version {mv.version})")
    print(f"Action           : {entry['action'].upper()}")
    print(f"Champion         : version {entry.get('champion_before')} -> version {entry.get('champion_after')}")
    print(f"Reason           : {entry['reason']}")


if __name__ == "__main__":
    main()
