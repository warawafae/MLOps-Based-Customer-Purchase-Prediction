import numpy as np
import pandas as pd

from src.features.preprocessing import build_preprocessor

PARAMS = {
    "log_columns": ["duration"],
    "numeric_columns": ["rate"],
    "categorical_columns": ["month"],
    "binary_columns": ["weekend"],
}


def make_df():
    return pd.DataFrame({
        "duration": [0, 10, 100, 1000] * 5,
        "rate": [0.0, 0.1, 0.2, 0.05, 0.15] * 4,
        "month": ["Feb", "Mar"] * 10,
        "weekend": [0, 1] * 10,
    })


def test_output_has_no_missing_values():
    out = build_preprocessor(PARAMS).fit_transform(make_df())
    assert out.shape[0] == 20
    assert not np.isnan(out).any()


def test_expected_number_of_columns():
    # 1 log + 1 numeric + 2 months (Feb, Mar) + 1 binary
    out = build_preprocessor(PARAMS).fit_transform(make_df())
    assert out.shape[1] == 5


def test_scaled_columns_are_centered():
    out = build_preprocessor(PARAMS).fit_transform(make_df())
    assert abs(out[:, 0].mean()) < 1e-9
    assert abs(out[:, 1].mean()) < 1e-9


def test_single_row_has_same_width_as_training():
    pre = build_preprocessor(PARAMS).fit(make_df())
    row = make_df().head(1)
    assert pre.transform(row).shape == (1, 5)


def test_unseen_category_does_not_crash():
    pre = build_preprocessor(PARAMS).fit(make_df())
    row = make_df().head(1)
    row["month"] = "Jan"
    out = pre.transform(row)
    assert out.shape == (1, 5)
    assert out[0, 2:4].sum() == 0
