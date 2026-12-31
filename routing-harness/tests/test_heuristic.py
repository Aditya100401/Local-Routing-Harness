import pytest

from app.classifiers.base import ClassificationContext
from app.classifiers.heuristic_backend import HeuristicClassifier
from app.classifiers.registry import get_classifier
from app.config import ClassifierConfig

CTX = ClassificationContext()
FENCE = "```x```"


def run(prompt, **kw):
    return HeuristicClassifier(**kw).classify(prompt, CTX)


def test_empty_prompt_is_confident_small():
    d = run("")
    assert (d.tier, d.confidence, d.raw["score"]) == ("small", 1.0, 0)


@pytest.mark.parametrize(
    ("prompt", "tier", "confidence"),
    [
        ("hello there", "small", 1.0),
        ("please analyze this", "small", 0.7),  # one keyword: 0.3
        ("analyze and compare", "large", 0.6),  # two keywords: 0.6
        (FENCE, "large", 0.5),  # fence alone sits on the boundary
        (f"{FENCE} analyze", "large", 0.8),
        ("word " * 41, "small", 0.7),  # long alone: 0.3
        ("analyze " + "word " * 41, "large", 0.6),  # long + keyword
    ],
)
def test_scoring_boundaries(prompt, tier, confidence):
    d = run(prompt)
    assert d.tier == tier
    assert d.confidence == pytest.approx(confidence)


def test_keyword_contribution_is_capped_at_two():
    two = run("analyze compare")
    many = run("analyze compare design debug refactor implement prove")
    assert many.raw["score"] == two.raw["score"]
    assert many.raw["keywords"] == 7


def test_length_boundary_uses_max_tokens_for_small():
    assert run("a b c", max_tokens_for_small=3).raw["long"] is False
    assert run("a b c d", max_tokens_for_small=3).raw["long"] is True


def test_score_never_exceeds_one():
    d = run(f"{FENCE} analyze compare " + "w " * 100)
    assert d.raw["score"] == 1.0
    assert d.confidence == 1.0


def test_keywords_are_case_insensitive_whole_words():
    assert run("ANALYZE").raw["keywords"] == 1
    assert run("redesigned").raw["keywords"] == 0


def test_reports_latency_and_name():
    d = run("hi")
    assert d.latency_ms >= 0
    assert d.backend_name == "heuristic"


def test_registry_passes_options_through():
    cfg = ClassifierConfig(backend="heuristic", options={"heuristic": {"max_tokens_for_small": 7}})
    assert get_classifier(cfg).max_tokens_for_small == 7


def test_registry_ignores_other_backends_options():
    cfg = ClassifierConfig(backend="heuristic", options={"other": {"max_tokens_for_small": 7}})
    assert get_classifier(cfg).max_tokens_for_small == 40


def test_unknown_backend_error_lists_available():
    with pytest.raises(ValueError, match="heuristic"):
        get_classifier(ClassifierConfig(backend="nope"))
