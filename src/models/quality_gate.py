"""Model quality gate: decides whether a trained model is good enough to move forward.

Reads reports/comparison.json (written by evaluate.py) and the thresholds in
params.yaml. Exit code 0 = at least one model accepted, 1 = all models rejected.
"""
import json
import os
import sys

import yaml

COMPARISON_PATH = "reports/comparison.json"
DECISION_PATH = "reports/gate_decision.json"
PARAMS_PATH = "params.yaml"

# threshold name in params.yaml -> metric name in comparison.json
THRESHOLDS = {
    "min_recall": "recall",
    "min_precision": "precision",
    "min_f1": "f1_score",
    "min_roc_auc": "roc_auc",
}
SELECTION_METRIC = "f1_score"


def evaluate_gate(models, thresholds):
    """Apply the thresholds to every model and return the decision."""
    results = {}
    for name, metrics in models.items():
        failures = []
        for threshold_name, metric in THRESHOLDS.items():
            value, minimum = metrics[metric], thresholds[threshold_name]
            if value < minimum:
                failures.append(f"{metric} {value:.4f} < {minimum}")
        results[name] = {"passed": not failures, "failures": failures}

    accepted = [n for n, r in results.items() if r["passed"]]
    if accepted:
        candidate = max(accepted, key=lambda n: models[n][SELECTION_METRIC])
        decision = "accepted"
        reason = (
            f"{candidate} meets every threshold and has the best "
            f"{SELECTION_METRIC} ({models[candidate][SELECTION_METRIC]:.4f}) "
            f"among the accepted models."
        )
    else:
        candidate = None
        decision = "rejected"
        reason = "No model meets every threshold: " + "; ".join(
            f"{n}: {', '.join(r['failures'])}" for n, r in results.items()
        )

    return {
        "decision": decision,
        "candidate": candidate,
        "reason": reason,
        "thresholds": thresholds,
        "models": results,
    }


def main():
    with open(PARAMS_PATH) as f:
        thresholds = yaml.safe_load(f)["quality_gate"]
    with open(COMPARISON_PATH) as f:
        models = json.load(f)["models"]

    result = evaluate_gate(models, thresholds)

    os.makedirs(os.path.dirname(DECISION_PATH), exist_ok=True)
    with open(DECISION_PATH, "w") as f:
        json.dump(result, f, indent=4)

    print("\n===== MODEL QUALITY GATE =====")
    print("Thresholds:", ", ".join(f"{k}={v}" for k, v in thresholds.items()))
    for name, r in result["models"].items():
        status = "PASS" if r["passed"] else "FAIL"
        detail = "" if r["passed"] else " -> " + "; ".join(r["failures"])
        print(f"[{status}] {name}{detail}")
    print(f"\nDecision: {result['decision'].upper()}")
    print(result["reason"])

    if result["decision"] == "rejected":
        sys.exit(1)


if __name__ == "__main__":
    main()
