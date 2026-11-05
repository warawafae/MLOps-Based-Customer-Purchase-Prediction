import pandas as pd

from src.monitoring.probe import model_level, service_level, summarize, to_payloads

SERVICE = {"error_rate_warning": 0.01, "error_rate_critical": 0.05,
           "p95_latency_ms_warning": 500, "p95_latency_ms_critical": 1500}
MODEL = {"buyer_rate_change_warning": 0.25, "buyer_rate_change_critical": 0.50}


def test_healthy_service_is_ok():
    assert service_level(0.0, 80, SERVICE) == "OK"


def test_some_errors_raise_a_warning():
    assert service_level(0.02, 80, SERVICE) == "WARNING"


def test_many_errors_are_critical():
    assert service_level(0.30, 80, SERVICE) == "CRITICAL"


def test_slow_service_is_critical_even_without_errors():
    assert service_level(0.0, 2000, SERVICE) == "CRITICAL"


def test_buyer_rate_close_to_baseline_is_ok():
    level, change = model_level(0.21, 0.20, MODEL)
    assert level == "OK" and abs(change - 0.05) < 1e-9


def test_buyer_rate_collapse_is_critical():
    level, _ = model_level(0.02, 0.20, MODEL)
    assert level == "CRITICAL"


def test_no_baseline_means_no_model_alert():
    assert model_level(0.02, None, MODEL) == ("OK", None)


def test_summary_counts_errors_and_buyers():
    results = [
        {"status": 200, "ms": 10, "json": {"prediction": 1, "probability_purchase": 0.9}},
        {"status": 200, "ms": 20, "json": {"prediction": 0, "probability_purchase": 0.1}},
        {"status": 422, "ms": 5, "json": None},
        {"status": None, "ms": 5000, "json": None},
    ]
    s = summarize(results)
    assert s["error_rate"] == 0.5
    assert s["predicted_buyer_rate"] == 0.5
    assert s["status_codes"] == {"200": 2, "422": 1, "no_response": 1}


def test_payload_weekend_is_boolean():
    batch = pd.DataFrame({"Weekend": [0, 1], "Administrative": [1, 2]})
    assert [p["Weekend"] for p in to_payloads(batch)] == [False, True]
