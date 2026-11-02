import numpy as np
import pandas as pd

from src.data.validate import ALLOWED_VALUES, EXPECTED_COLUMNS, run_checks

PARAMS = {
    "min_rows": 50,
    "max_missing_ratio": 0.01,
    "max_duplicate_ratio": 0.05,
    "min_positive_rate": 0.05,
    "max_positive_rate": 0.40,
}


def make_valid_df(n=100):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "Administrative": rng.integers(0, 5, n),
        "Administrative_Duration": rng.random(n) * 100,
        "Informational": rng.integers(0, 3, n),
        "Informational_Duration": rng.random(n) * 50,
        "ProductRelated": rng.integers(1, 50, n),
        "ProductRelated_Duration": rng.random(n) * 1000,
        "BounceRates": rng.random(n) * 0.2,
        "ExitRates": rng.random(n) * 0.2,
        "PageValues": rng.random(n) * 30,
        "SpecialDay": rng.choice([0.0, 0.2, 0.6], n),
        "Month": rng.choice(ALLOWED_VALUES["Month"], n),
        "OperatingSystems": rng.integers(1, 4, n),
        "Browser": rng.integers(1, 5, n),
        "Region": rng.integers(1, 6, n),
        "TrafficType": rng.integers(1, 8, n),
        "VisitorType": rng.choice(ALLOWED_VALUES["VisitorType"], n),
        "Weekend": rng.random(n) < 0.3,
        "Revenue": [True] * 20 + [False] * (n - 20),
    })
    return df[EXPECTED_COLUMNS]


def failed_errors(df):
    checks = run_checks(df, PARAMS)
    return {c["name"] for c in checks if c["severity"] == "error" and not c["passed"]}


def test_valid_data_passes():
    assert failed_errors(make_valid_df()) == set()


def test_missing_column_is_rejected():
    df = make_valid_df().drop(columns=["Region"])
    assert "schema_columns" in failed_errors(df)


def test_negative_duration_is_rejected():
    df = make_valid_df()
    df.loc[0, "ProductRelated_Duration"] = -10
    assert "non_negative_values" in failed_errors(df)


def test_rate_above_one_is_rejected():
    df = make_valid_df()
    df.loc[0, "BounceRates"] = 3.5
    assert "rates_between_0_and_1" in failed_errors(df)


def test_unknown_category_is_rejected():
    df = make_valid_df()
    df.loc[0, "VisitorType"] = "Alien"
    assert "allowed_categories" in failed_errors(df)


def test_too_many_missing_values_is_rejected():
    df = make_valid_df()
    df.loc[:5, "PageValues"] = None
    assert "missing_values" in failed_errors(df)


def test_suspicious_target_rate_is_rejected():
    df = make_valid_df()
    df["Revenue"] = True
    assert "target_positive_rate" in failed_errors(df)


def test_duplicates_only_warn():
    df = pd.concat([make_valid_df(), make_valid_df().head(20)], ignore_index=True)
    checks = {c["name"]: c for c in run_checks(df, PARAMS)}
    assert checks["duplicate_rows"]["passed"] is False
    assert checks["duplicate_rows"]["severity"] == "warning"
    assert "duplicate_rows" not in failed_errors(df)
