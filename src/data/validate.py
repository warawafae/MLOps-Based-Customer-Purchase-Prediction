"""Data validation: checks the raw dataset against the data contract.

Exit code 0 = data accepted, 1 = data rejected (the pipeline stops).
"""
import argparse
import json
import os
import sys

import pandas as pd
import yaml

RAW_PATH = "data/raw/online_shoppers.csv"
REPORT_PATH = "reports/data_validation.json"
PARAMS_PATH = "params.yaml"

# ---- Data contract (what the dataset must look like) ----
EXPECTED_COLUMNS = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay", "Month",
    "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType",
    "Weekend", "Revenue",
]
NUMERIC_COLUMNS = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
    "OperatingSystems", "Browser", "Region", "TrafficType",
]
NON_NEGATIVE_COLUMNS = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "PageValues",
]
RATE_COLUMNS = ["BounceRates", "ExitRates", "SpecialDay"]  # must be in [0, 1]
ALLOWED_VALUES = {
    "Month": ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug",
              "Sep", "Oct", "Nov", "Dec"],
    "VisitorType": ["Returning_Visitor", "New_Visitor", "Other"],
}
BOOLEAN_COLUMNS = ["Weekend", "Revenue"]
TARGET = "Revenue"


def run_checks(df, p):
    """Return a list of checks: {name, severity, passed, detail}."""
    checks = []

    def add(name, passed, detail, severity="error"):
        checks.append({"name": name, "severity": severity,
                       "passed": bool(passed), "detail": detail})

    def present(cols):
        return [c for c in cols if c in df.columns]

    # 1. Schema
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    add("schema_columns", not missing and not extra,
        f"missing={missing}, unexpected={extra}")

    # 2. Size
    add("min_rows", len(df) >= p["min_rows"],
        f"{len(df)} rows (minimum {p['min_rows']})")

    # 3. Missing values
    ratios = df.isna().mean()
    worst = float(ratios.max()) if len(df.columns) else 0.0
    add("missing_values", worst <= p["max_missing_ratio"],
        f"worst column has {worst:.2%} missing (maximum {p['max_missing_ratio']:.2%})")

    # 4. Types
    bad_types = [c for c in present(NUMERIC_COLUMNS)
                 if not pd.api.types.is_numeric_dtype(df[c])]
    add("numeric_types", not bad_types, f"non-numeric columns: {bad_types}")

    # 5. Ranges (only on numeric columns)
    numeric_ok = [c for c in present(NON_NEGATIVE_COLUMNS)
                  if pd.api.types.is_numeric_dtype(df[c])]
    negative = [c for c in numeric_ok if (df[c] < 0).any()]
    add("non_negative_values", not negative, f"columns with negative values: {negative}")

    rate_ok = [c for c in present(RATE_COLUMNS)
               if pd.api.types.is_numeric_dtype(df[c])]
    out_of_range = [c for c in rate_ok if ((df[c] < 0) | (df[c] > 1)).any()]
    add("rates_between_0_and_1", not out_of_range,
        f"columns outside [0, 1]: {out_of_range}")

    # 6. Categories
    bad_cats = {}
    for col, allowed in ALLOWED_VALUES.items():
        if col in df.columns:
            unknown = sorted(set(df[col].dropna().astype(str)) - set(allowed))
            if unknown:
                bad_cats[col] = unknown
    add("allowed_categories", not bad_cats, f"unexpected values: {bad_cats}")

    # 7. Boolean columns
    bad_bool = [c for c in present(BOOLEAN_COLUMNS)
                if not df[c].dropna().isin([True, False, 0, 1]).all()]
    add("boolean_columns", not bad_bool, f"columns with non-boolean values: {bad_bool}")

    # 8. Target balance
    if TARGET in df.columns and not bad_bool and not df[TARGET].isna().any():

        rate = float(df[TARGET].astype(int).mean())
        ok = p["min_positive_rate"] <= rate <= p["max_positive_rate"]
        add("target_positive_rate", ok,
            f"{rate:.2%} positive (allowed {p['min_positive_rate']:.0%} to {p['max_positive_rate']:.0%})")
    else:
        add("target_positive_rate", False, "target column missing, invalid or has missing values")


    # 9. Duplicates (warning only)
    dup = float(df.duplicated().mean())
    add("duplicate_rows", dup <= p["max_duplicate_ratio"],
        f"{dup:.2%} duplicate rows (maximum {p['max_duplicate_ratio']:.0%})",
        severity="warning")

    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=RAW_PATH)
    parser.add_argument("--report", default=REPORT_PATH)
    args = parser.parse_args()

    with open(PARAMS_PATH) as f:
        p = yaml.safe_load(f)["validation"]

    if not os.path.exists(args.input):
        sys.exit(f"Data validation FAILED: file not found: {args.input}")

    df = pd.read_csv(args.input)
    checks = run_checks(df, p)
    failed = [c for c in checks if c["severity"] == "error" and not c["passed"]]
    status = "failed" if failed else "passed"

    report = {"input": args.input, "n_rows": len(df), "status": status, "checks": checks}
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\n===== DATA VALIDATION: {args.input} =====")
    for c in checks:
        mark = "OK  " if c["passed"] else ("WARN" if c["severity"] == "warning" else "FAIL")
        print(f"[{mark}] {c['name']}: {c['detail']}")
    print(f"\nStatus: {status.upper()} (report: {args.report})")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
