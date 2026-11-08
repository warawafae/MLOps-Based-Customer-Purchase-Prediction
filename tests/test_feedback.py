from src.monitoring.feedback import decide, metric_values

GATE = {"min_recall": 0.75, "min_precision": 0.40, "min_f1": 0.60, "min_roc_auc": 0.88}
GOOD = {"recall": 0.80, "precision": 0.55, "f1_score": 0.65, "roc_auc": 0.92}
GOOD_INTERVALS = {k: (v - 0.05, v + 0.05) for k, v in GOOD.items()}


def test_good_real_performance_is_ok():
    status, failures, _ = decide(GOOD, GOOD_INTERVALS, 300, GATE, 100)
    assert status == "OK" and failures == []


def test_clearly_low_recall_requires_action():
    metrics = {**GOOD, "recall": 0.40}
    intervals = {**GOOD_INTERVALS, "recall": (0.30, 0.50)}
    status, failures, action = decide(metrics, intervals, 300, GATE, 100)
    assert status == "ACTION_REQUIRED"
    assert any("recall" in f for f in failures)
    assert "drift" in action


def test_noisy_estimate_below_threshold_is_not_an_alarm():
    # point estimate 0.72 is under 0.75, but the interval still reaches 0.82
    metrics = {**GOOD, "recall": 0.72}
    intervals = {**GOOD_INTERVALS, "recall": (0.60, 0.82)}
    status, failures, _ = decide(metrics, intervals, 300, GATE, 100)
    assert status == "OK" and failures == []


def test_too_few_labels_means_no_decision():
    status, failures, _ = decide({**GOOD, "recall": 0.10}, GOOD_INTERVALS, 50, GATE, 100)
    assert status == "INSUFFICIENT_LABELS" and failures == []


def test_missing_auc_is_not_a_failure():
    metrics = {k: v for k, v in GOOD.items() if k != "roc_auc"}
    intervals = {k: v for k, v in GOOD_INTERVALS.items() if k != "roc_auc"}
    status, _, _ = decide(metrics, intervals, 300, GATE, 100)
    assert status == "OK"


def test_auc_is_skipped_when_only_one_class():
    values = metric_values([0, 0, 0], [0, 1, 0], [0.1, 0.6, 0.2])
    assert "roc_auc" not in values
