"""Feedback loop: log predictions, receive the real outcomes later, measure real performance.

  collect  : send simulated sessions to the API and store inputs and predictions.
             The outcomes that 'arrive later' are simulated from the test labels
             (in real life they come from the order system).
  evaluate : join predictions with the outcomes known so far, compute the real
             performance and decide what to do.

Exit code 0 = OK or not enough labels, 1 = action required.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.monitoring.probe import send, to_payloads
from src.monitoring.scenarios import SCENARIOS

PARAMS_PATH = "params.yaml"
X_TEST_PATH = "data/split/X_test.csv"
Y_TEST_PATH = "data/split/y_test.csv"
FEEDBACK_DIR = "data/feedback"
REPORT_DIR = "reports/monitoring"

# threshold name in the quality gate -> metric name
GATE_METRICS = {"min_recall": "recall", "min_precision": "precision",
                "min_f1": "f1_score", "min_roc_auc": "roc_auc"}


def file_path(kind, scenario):
    return os.path.join(FEEDBACK_DIR, f"{kind}_{scenario}.csv")


def collect(scenario, params, url):
    mon = params["monitoring"]
    n, seed = mon["feedback"]["n_sessions"], mon["seed"]

    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze("columns")
    batch = SCENARIOS[scenario](X_test, n, seed)
    # same rows, same order as the batch: gives us the true outcome of each session
    idx = X_test.sample(n=min(n, len(X_test)), random_state=seed).index
    truth = y_test.loc[idx].to_numpy()
    ids = [f"{scenario}-{i:04d}" for i in range(len(batch))]

    results = send(to_payloads(batch), url, mon["probe"]["timeout_s"])
    rows = []
    for sid, res in zip(ids, results):
        ok = res["status"] == 200
        rows.append({"session_id": sid, "status": res["status"],
                     "prediction": res["json"]["prediction"] if ok else None,
                     "probability": res["json"].get("probability_purchase") if ok else None})
    predictions = pd.DataFrame(rows)

    # only a share of the outcomes has arrived so far
    rng = np.random.default_rng(seed)
    arrived = rng.random(len(ids)) < mon["feedback"]["outcome_arrival_rate"]
    outcomes = pd.DataFrame({"session_id": np.array(ids)[arrived], "purchased": truth[arrived]})

    sessions = batch.copy()
    sessions.insert(0, "session_id", ids)
    os.makedirs(FEEDBACK_DIR, exist_ok=True)
    sessions.to_csv(file_path("sessions", scenario), index=False)
    predictions.to_csv(file_path("predictions", scenario), index=False)
    outcomes.to_csv(file_path("outcomes", scenario), index=False)
    answered = int(predictions["prediction"].notna().sum())
    print(f"Collected {len(ids)} sessions ({answered} answered by the API), "
          f"{len(outcomes)} outcomes received so far -> {FEEDBACK_DIR}/")


def metric_values(y_true, y_pred, proba):
    values = {"recall": recall_score(y_true, y_pred, zero_division=0),
              "precision": precision_score(y_true, y_pred, zero_division=0),
              "f1_score": f1_score(y_true, y_pred, zero_division=0)}
    if len(np.unique(y_true)) == 2:
        values["roc_auc"] = roc_auc_score(y_true, proba)
    return {k: float(v) for k, v in values.items()}


def real_performance(joined, resamples, seed):
    """Point estimates plus a 95% bootstrap interval: with few labels the estimate is noisy."""
    y = joined["purchased"].to_numpy()
    pred = joined["prediction"].astype(int).to_numpy()
    proba = joined["probability"].to_numpy()
    metrics = metric_values(y, pred, proba)

    rng = np.random.default_rng(seed)
    draws = {k: [] for k in metrics}
    for _ in range(resamples):
        i = rng.integers(0, len(y), len(y))
        for k, v in metric_values(y[i], pred[i], proba[i]).items():
            draws[k].append(v)
    intervals = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
                 for k, v in draws.items() if v}
    return metrics, intervals


def decide(metrics, intervals, n_labeled, thresholds, min_labeled):
    """Returns (status, failures, action).

    A metric only fails when even the upper end of its 95% interval is below the
    threshold: we act when we are confident the real performance is under the bar,
    not because of sampling noise.
    """
    if n_labeled < min_labeled:
        return ("INSUFFICIENT_LABELS", [],
                f"Wait: only {n_labeled} outcomes known (need {min_labeled}). Do not decide yet.")
    failures = []
    for t, m in GATE_METRICS.items():
        if m in metrics and m in intervals and intervals[m][1] < thresholds[t]:
            low, high = intervals[m]
            failures.append(f"{m} {metrics[m]:.3f} (95% interval {low:.2f} to {high:.2f}) < {thresholds[t]}")
    if not failures:
        return "OK", [], "No action: real performance is not shown to be below the quality gate."
    return ("ACTION_REQUIRED", failures,
            "Run the input drift check. If inputs drifted, fix the data pipeline first "
            "(retraining on corrupted inputs does not help). If inputs look normal, retrain "
            "with the newly labeled sessions, or roll back the champion alias to 'previous'.")


def evaluate(scenario, params):
    mon = params["monitoring"]
    predictions = pd.read_csv(file_path("predictions", scenario))
    outcomes = pd.read_csv(file_path("outcomes", scenario))
    joined = predictions.dropna(subset=["prediction"]).merge(outcomes, on="session_id")

    fb = mon["feedback"]
    metrics, intervals = (real_performance(joined, fb["resamples"], mon["seed"])
                          if len(joined) else ({}, {}))
    status, failures, action = decide(metrics, intervals, len(joined), params["quality_gate"],
                                      fb["min_labeled"])
    report = {"scenario": scenario, "sessions": len(predictions), "outcomes_received": len(outcomes),
              "label_coverage": round(len(outcomes) / len(predictions), 3),
              "labeled_and_answered": len(joined), "real_performance": metrics,
              "interval_95": {k: [round(a, 3), round(b, 3)] for k, (a, b) in intervals.items()},
              "thresholds": params["quality_gate"], "failures": failures,
              "status": status, "action": action}

    os.makedirs(REPORT_DIR, exist_ok=True)
    path = os.path.join(REPORT_DIR, f"feedback_{scenario}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\n===== FEEDBACK: scenario '{scenario}' =====")
    print(f"Sessions {report['sessions']}, outcomes received {report['outcomes_received']} "
          f"({report['label_coverage']:.0%}), usable for evaluation {report['labeled_and_answered']}")
    for k, v in metrics.items():
        low, high = intervals[k]
        print(f"  real {k:10s}: {v:.3f}  (95% interval {low:.2f} to {high:.2f})")
    for fail in failures:
        print(f"  [FAIL] {fail}")
    print(f"\nStatus: {status}\nAction: {action}\nReport: {path}")
    if status == "ACTION_REQUIRED":
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["collect", "evaluate"])
    parser.add_argument("--scenario", choices=list(SCENARIOS), default="stable")
    parser.add_argument("--url", default=None)
    args = parser.parse_args()

    with open(PARAMS_PATH) as f:
        params = yaml.safe_load(f)
    if args.command == "collect":
        collect(args.scenario, params, args.url or params["monitoring"]["probe"]["base_url"])
    else:
        evaluate(args.scenario, params)


if __name__ == "__main__":
    main()
