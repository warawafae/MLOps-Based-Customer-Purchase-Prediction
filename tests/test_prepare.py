import pandas as pd

from src.data.prepare import clean_data


def make_df():
    return pd.DataFrame({
        "PageValues": [0.0, 5.0, 5.0],
        "Weekend": [True, False, False],
        "Revenue": [False, True, True],
    })


def test_removes_duplicate_rows():
    out = clean_data(make_df())
    assert len(out) == 2


def test_booleans_become_integers():
    out = clean_data(make_df())
    assert out["Weekend"].dtype.kind == "i"
    assert out["Revenue"].dtype.kind == "i"
    assert set(out["Revenue"]) <= {0, 1}


def test_columns_are_kept():
    out = clean_data(make_df())
    assert list(out.columns) == ["PageValues", "Weekend", "Revenue"]
