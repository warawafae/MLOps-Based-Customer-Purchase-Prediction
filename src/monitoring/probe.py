"""Service and model monitoring: a probe that sends simulated traffic to the API.

It measures what a client sees (errors, latency) and what the model answers
(share of sessions predicted as buyers, average purchase probability).
It never touches the API code: it only calls POST /predict.

Exit code 0 = OK or WARNING, 1 = CRITICAL.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests
import yaml

from src.monitoring.scenarios import SCENARIOS

PARAMS_PATH = "params.yaml"
SOURCE_PATH = "data/split/X_test.csv"
REPORT_DIR = "reports/monitoring"
BASELINE_PATH = os.path.join(REPORT_DIR, "baseline.json")
LEVELS = ["OK", "WARNING", "CRITICAL"]

ACTIONS = {
    ("service", "WARNING"): "Watch: check the API logs and the latency trend. No change needed yet.",
    ("service", "CRITICAL"): "Act now: check the API logs and /health. If a new version was deployed, redeploy the previous image tag.",
    ("model", "WARNING"): "Investigate: run the drift check on recent inputs and compare with the training data.",
    ("model", "CRITICAL"): "Act now: run the drift check. If inputs look normal, roll back the champion alias to 'previous' and restart the service. If inputs drifted, fix the data pipeline or retrain.",
}


def to_payloads(batch):
    """Rows -> JSON bodies for POST /predict (Weekend must be a boolean)."""
    rows = json.loads(batch.to_json(orient="records"))
    for r in rows:
        r["Weekend"] = bool(r["Weekend"])
    return rows


def level_by_thresholds(value, warning, critical):
    if value >= critical:
        return "CRITICAL"
    if value >= warning:
        return "WARNING"
    return "OK"


def service_level(error_rate, p95_ms, p):
    levels = [
        level_by_thresholds(error_rate, p["error_rate_warning"], p["error_rate_critical"]),
        level_by_thresholds(p95_ms, p["p95_latency_ms_warning"], p["p95_latency_ms_critical"]),
    ]
    return max(levels, key=LEVELS.index)


def model_level(buyer_rate, baseline_rate, p):
    """Relative change of the predicted-buyer rate compared with the baseline."""
    if baseline_rate is None or buyer_rate is None:
        return "OK", None
    change = abs(buyer_rate - baseline_rate) / baseline_rate
    return level_by_thresholds(change, p["buyer_rate_change_warning"], p["buyer_rate_change_critical"]), change


def send(payloads, url, timeout):
    results = []
    for body in payloads:
        start = time.perf_counter()
        try:
            r = requests.post(f"{url}/predict", json=body, timeout=timeout)
            results.append({"status": r.status_code, "ms": (time.perf_counter() - start) * 1000,
                            "json": r.json() if r.status_code == 200 else None})
        except requests.RequestException:
            results.append({"status": None, "ms": (time.perf_counter() - start) * 1000, "json": None})
    return results


def summarize(results):
    n = len(results)
    ok = [r for r in results if r["status"] == 200]
    errors = n - len(ok)
    latencies = [r["ms"] for r in results if r["status"] is not None]
    statuses = {}
    for r in results:
        key = "no_response" if r["status"] is None else str(r["status"])
        statuses[key] = statuses.get(key, 0) + 1
    preds = [r["json"]["prediction"] for r in ok]
    probs = [r["json"]["probability_purchase"] for r in ok if "probability_purchase" in r["json"]]
    return {
        "requests": n,
        "error_rate": errors / n if n else 1.0,
        "status_codes": statuses,
        "latency_ms_p50": float(np.percentile(latencies, 50)) if latencies else None,
        "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else None,
        "predicted_buyer_rate": float(np.mean(preds)) if preds else None,
        "mean_purchase_probability": float(np.mean(probs)) if probs else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["stable", "degraded", "broken_client"], default="stable")
    parser.add_argument("--url", default=None)
    parser.add_argument("--save-baseline", action="store_true")
    parser.add_argument("--label", default="", help="suffix for the report file name")
    args = parser.parse_args()

    with open(PARAMS_PATH) as f:
        mon = yaml.safe_load(f)["monitoring"]
    url = args.url or mon["probe"]["base_url"]

    base = "degraded" if args.scenario == "degraded" else "stable"
    batch = SCENARIOS[base](pd.read_csv(SOURCE_PATH), mon["probe"]["n_requests"], mon["seed"])
    payloads = to_payloads(batch)
    if args.scenario == "broken_client":  # a client bug: one field has the wrong name
        for body in payloads:
            body["visitor_type"] = body.pop("VisitorType")

    summary = summarize(send(payloads, url, mon["probe"]["timeout_s"]))

    baseline = None
    if os.path.exists(BASELINE_PATH) and not args.save_baseline:
        with open(BASELINE_PATH) as f:
            baseline = json.load(f)["predicted_buyer_rate"]

    p95 = summary["latency_ms_p95"] if summary["latency_ms_p95"] is not None else float("inf")
    s_level = service_level(summary["error_rate"], p95, mon["service"])
    m_level, change = model_level(summary["predicted_buyer_rate"], baseline, mon["model"])
    overall = max([s_level, m_level], key=LEVELS.index)

    report = {"scenario": args.scenario, "url": url, "summary": summary,
              "baseline_buyer_rate": baseline, "buyer_rate_relative_change": change,
              "service_level": s_level, "model_level": m_level, "status": overall,
              "actions": [ACTIONS[(k, lv)] for k, lv in (("service", s_level), ("model", m_level)) if lv != "OK"]}

    os.makedirs(REPORT_DIR, exist_ok=True)
    if args.save_baseline:
        with open(BASELINE_PATH, "w") as f:
            json.dump({"predicted_buyer_rate": summary["predicted_buyer_rate"],
                       "latency_ms_p95": summary["latency_ms_p95"]}, f, indent=4)
        print(f"Baseline saved to {BASELINE_PATH}")
    path = os.path.join(REPORT_DIR, f"probe_{args.scenario}{args.label}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=4)

    def fmt(v, spec):
        return "n/a" if v is None else format(v, spec)

    print(f"\n===== PROBE: scenario '{args.scenario}' -> {url} =====")
    print(f"Requests            : {summary['requests']}  status codes: {summary['status_codes']}")
    print(f"Error rate          : {summary['error_rate']:.1%}   [{s_level}]")
    print(f"Latency p50 / p95   : {fmt(summary['latency_ms_p50'], '.0f')} ms / {fmt(summary['latency_ms_p95'], '.0f')} ms")
    print(f"Predicted buyers    : {fmt(summary['predicted_buyer_rate'], '.1%')}"
          f"   (baseline {fmt(baseline, '.1%')}, change {fmt(change, '.0%')})   [{m_level}]")
    print(f"Mean purchase proba : {fmt(summary['mean_purchase_probability'], '.3f')}")
    print(f"\nStatus: {overall}")
    for a in report["actions"]:
        print(f"Action: {a}")
    print(f"Report: {path}")

    if overall == "CRITICAL":
        sys.exit(1)


if __name__ == "__main__":
    main()
