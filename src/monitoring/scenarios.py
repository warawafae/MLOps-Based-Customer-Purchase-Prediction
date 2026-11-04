"""Simulated traffic: a stable batch and a degraded batch, built from the test set."""
import numpy as np


def make_stable(X_test, n, seed):
    """Same population as the training data: nothing should be flagged."""
    return X_test.sample(n=min(n, len(X_test)), random_state=seed).reset_index(drop=True)


def make_degraded(X_test, n, seed):
    """A realistic failure: a broken analytics tag plus a campaign that changes the audience.

    - PageValues is always 0 (the tracking tag stopped working)
    - 75% of visitors are new (a marketing campaign brings a different audience)
    - sessions are 2.5x longer on product pages
    """
    rng = np.random.default_rng(seed)
    df = make_stable(X_test, n, seed).copy()
    df["PageValues"] = 0.0
    df["VisitorType"] = rng.choice(["New_Visitor", "Returning_Visitor"], size=len(df), p=[0.75, 0.25])
    df["ProductRelated_Duration"] = df["ProductRelated_Duration"] * 2.5
    return df


SCENARIOS = {"stable": make_stable, "degraded": make_degraded}
