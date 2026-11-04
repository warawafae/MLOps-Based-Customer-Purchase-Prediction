from src.models.promote import decide

RULES = {"min_f1_improvement": 0.01, "max_recall_drop": 0.02}
CHAMPION = {"f1_score": 0.657, "recall": 0.811}


def test_first_model_becomes_baseline():
    promote, reason = decide({"f1_score": 0.6, "recall": 0.7}, None, RULES)
    assert promote is True
    assert "baseline" in reason


def test_small_gain_is_not_promoted():
    promote, reason = decide({"f1_score": 0.666, "recall": 0.838}, CHAMPION, RULES)
    assert promote is False
    assert "margin" in reason


def test_clear_gain_is_promoted():
    promote, _ = decide({"f1_score": 0.690, "recall": 0.820}, CHAMPION, RULES)
    assert promote is True


def test_recall_drop_blocks_promotion():
    promote, reason = decide({"f1_score": 0.700, "recall": 0.760}, CHAMPION, RULES)
    assert promote is False
    assert "Recall" in reason


def test_gain_exactly_at_margin_is_promoted():
    promote, _ = decide({"f1_score": 0.667, "recall": 0.811}, CHAMPION, RULES)
    assert promote is True
