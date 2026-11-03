from src.models.quality_gate import evaluate_gate

THRESHOLDS = {"min_recall": 0.75, "min_precision": 0.40, "min_f1": 0.60, "min_roc_auc": 0.88}


def make_models():
    return {
        "logistic_regression": {"recall": 0.81, "precision": 0.55, "f1_score": 0.657, "roc_auc": 0.926},
        "random_forest": {"recall": 0.84, "precision": 0.55, "f1_score": 0.666, "roc_auc": 0.929},
    }


def test_best_f1_model_is_chosen_when_both_pass():
    result = evaluate_gate(make_models(), THRESHOLDS)
    assert result["decision"] == "accepted"
    assert result["candidate"] == "random_forest"


def test_model_below_threshold_is_not_chosen():
    models = make_models()
    models["random_forest"]["recall"] = 0.60
    result = evaluate_gate(models, THRESHOLDS)
    assert result["candidate"] == "logistic_regression"
    assert result["models"]["random_forest"]["passed"] is False


def test_all_models_failing_means_rejection():
    thresholds = {**THRESHOLDS, "min_recall": 0.95}
    result = evaluate_gate(make_models(), thresholds)
    assert result["decision"] == "rejected"
    assert result["candidate"] is None
    assert "recall" in result["reason"]


def test_value_equal_to_threshold_passes():
    models = make_models()
    models["logistic_regression"]["recall"] = 0.75
    result = evaluate_gate(models, THRESHOLDS)
    assert result["models"]["logistic_regression"]["passed"] is True

