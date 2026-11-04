"""Input drift monitoring: compares a batch of live data with the training data.

Metric: PSI (Population Stability Index), computed per feature.
Common rule of thumb: < 0.1 stable, 0.1 to 0.25 moderate change, > 0.25 major change.

Exit code 0 = OK or WARNING, 1 = CRITICAL.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

from src.monitoring.scenarios import SCENARIOS

PARAMS_PATH = "params.yaml"
REFERENCE_PATH = "data/split/X_train.csv"
SOURCE_PATH = "data/split/X_test.csv"
REPORT_DIR = "reports/monitoring"
EPS = 1e-4  # avoids log(0) when a bin is empty

ACTIONS = {
    "OK": "No action: keep serving the current champion.",
    "WARNING": "Investigate: check the data source and recent traffic. Keep serving, review within the week.",
    "CRITICAL": "Act now: freeze promotions, check the data pipeline, and decide between a fix, retraining or rollback.",
}


def psi(expected_pct, actual_pct):
    e = np.clip(np.asarray(expected_pct, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual_pct, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def categorical_psi(reference, current):
    cats = sorted(set(reference.dropna().astype(str)) | set(current.dropna().astype(str)))
    ref = reference.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
    cur = current.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
    return psi(ref.values, cur.values)


def numeric_psi(reference, current, bins=10):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # almost constant feature: compare values directly
        return categorical_psi(reference, current)
    inner = edges[1:-1]
    n_bins = len(edges) - 1
    ref = np.bincount(np.digitize(reference, inner), minlength=n_bins)
    cur = np.bincount(np.digitize(current, inner), minlength=n_bins)
    return psi(ref / ref.sum(), cur / cur.sum())


def feature_status(value, p):
    if value >= p["psi_critical"]:
        return "critical"
    if value >= p["psi_warning"]:
        return "warning"
    return "ok"


def drift_report(reference, current, numeric_cols, categorical_cols, p):
    """PSI per feature, then an overall status and the action that goes with it."""
    features = {}
    for col in numeric_cols:
        features[col] = numeric_psi(reference[col], current[col])
    for col in categorical_cols:
        features[col] = categorical_psi(reference[col], current[col])

    detail = {c: {"psi": round(v, 4), "status": feature_status(v, p)} for c, v in features.items()}
    n_critical = sum(d["status"] == "critical" for d in detail.values())
    n_warning = sum(d["status"] in ("warning", "critical") for d in detail.values())

    if n_critical >= p["critical_features"]:
        status = "CRITICAL"
    elif n_warning >= 1:
        status = "WARNING"
    else:
        status = "OK"

    return {"status": status, "action": ACTIONS[status],
            "features_critical": n_critical, "features_at_least_warning": n_warning,
            "features": detail}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=list(SCENARIOS), default="stable")
    args = parser.parse_args()

    with open(PARAMS_PATH) as f:
        params = yaml.safe_load(f)
    mon, prep = params["monitoring"], params["preprocessing"]

    reference = pd.read_csv(REFERENCE_PATH)
    batch = SCENARIOS[args.scenario](pd.read_csv(SOURCE_PATH), mon["batch_size"], mon["seed"])

    numeric_cols = prep["log_columns"] + prep["numeric_columns"]
    categorical_cols = prep["categorical_columns"] + prep["binary_columns"]
    report = drift_report(reference, batch, numeric_cols, categorical_cols, mon["drift"])
    report = {"scenario": args.scenario, "batch_size": len(batch),
              "thresholds": mon["drift"], **report}

    os.makedirs(REPORT_DIR, exist_ok=True)
    path = os.path.join(REPORT_DIR, f"drift_{args.scenario}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\n===== INPUT DRIFT: scenario '{args.scenario}' ({len(batch)} sessions) =====")
    worst = sorted(report["features"].items(), key=lambda kv: -kv[1]["psi"])[:6]
    for name, d in worst:
        print(f"[{d['status'].upper():8s}] {name}: PSI = {d['psi']:.3f}")
    print(f"\nStatus: {report['status']}  ({report['features_critical']} critical, "
          f"{report['features_at_least_warning']} at warning or above)")
    print(f"Action: {report['action']}")
    print(f"Report: {path}")

    if report["status"] == "CRITICAL":
        sys.exit(1)


if __name__ == "__main__":
    main()
