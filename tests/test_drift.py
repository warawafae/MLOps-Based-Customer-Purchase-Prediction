import numpy as np
import pandas as pd

from src.monitoring.drift import categorical_psi, drift_report, numeric_psi

RULES = {"psi_warning": 0.10, "psi_critical": 0.25, "critical_features": 2}


def make_reference(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "duration": rng.exponential(100, n),
        "value": np.where(rng.random(n) < 0.8, 0.0, rng.random(n) * 50),
        "visitor": rng.choice(["new", "returning"], n, p=[0.2, 0.8]),
    })


def report(current, reference=None):
    reference = make_reference() if reference is None else reference
    return drift_report(reference, current, ["duration", "value"], ["visitor"], RULES)


def test_identical_distributions_have_near_zero_psi():
    ref = make_reference(seed=0)
    same = make_reference(seed=1)
    assert numeric_psi(ref["duration"], same["duration"]) < 0.05
    assert categorical_psi(ref["visitor"], same["visitor"]) < 0.05


def test_shifted_numeric_feature_has_high_psi():
    ref = make_reference()
    shifted = ref["duration"] * 3
    assert numeric_psi(ref["duration"], shifted) > 0.25


def test_unseen_category_is_detected():
    ref = pd.Series(["a"] * 90 + ["b"] * 10)
    cur = pd.Series(["a"] * 60 + ["b"] * 10 + ["new"] * 30)
    assert categorical_psi(ref, cur) > 0.25


def test_similar_batch_is_ok():
    current = make_reference(n=1000, seed=5)
    assert report(current)["status"] == "OK"


def test_one_drifting_feature_is_a_warning_not_critical():
    current = make_reference(n=1000, seed=5)
    current["duration"] = current["duration"] * 3
    result = report(current)
    assert result["features"]["duration"]["status"] == "critical"
    assert result["status"] == "WARNING"


def test_two_critical_features_make_the_batch_critical():
    current = make_reference(n=1000, seed=5)
    current["duration"] = current["duration"] * 3
    current["value"] = 0.0
    result = report(current)
    assert result["status"] == "CRITICAL"
    assert "freeze promotions" in result["action"]
