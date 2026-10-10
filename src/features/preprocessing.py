import numpy as np
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def load_params(path="params.yaml"):
    """Read the preprocessing section of params.yaml."""
    with open(path) as f:
        return yaml.safe_load(f)["preprocessing"]


def build_preprocessor(params=None):
    """Return an unfitted ColumnTransformer built from params.yaml."""
    if params is None:
        params = load_params()

    # skewed columns: log1p first, then scale
    log_pipe = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])

    return ColumnTransformer([
        ("log", log_pipe, params["log_columns"]),
        ("num", StandardScaler(), params["numeric_columns"]),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=0.01, sparse_output=False),
         params["categorical_columns"]),
        ("bin", "passthrough", params["binary_columns"]),
    ])
