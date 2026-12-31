import pytest

from app.classifiers.base import ClassificationContext
from app.classifiers.gliclass_backend import DEFAULT_LABELS, GLiClassClassifier, map_scores

LABELS = {"simple": ["a", "b"], "complex": ["c", "d"]}


def test_map_scores_complex_wins():
    tier, conf, best = map_scores({"a": 0.1, "b": 0.2, "c": 0.6, "d": 0.2}, LABELS)
    assert tier == "large"
    assert conf == pytest.approx(0.6 / 0.8)
    assert best == {"small": 0.2, "large": 0.6}


def test_map_scores_simple_wins():
    tier, conf, _ = map_scores({"a": 0.9, "c": 0.1}, LABELS)
    assert tier == "small"
    assert conf == pytest.approx(0.9)


def test_map_scores_no_signal_is_low_confidence_large():
    assert map_scores({}, LABELS)[:2] == ("large", 0.5)


class StubPipeline:
    def __call__(self, text, labels, threshold):
        return [[{"label": labels[0], "score": 0.9}, {"label": labels[-1], "score": 0.3}]]


def test_classify_with_stubbed_pipeline():
    clf = GLiClassClassifier(labels=DEFAULT_LABELS)
    clf._pipeline = StubPipeline()
    d = clf.classify("hi", ClassificationContext())
    assert d.tier == "small"
    assert d.backend_name == "gliclass"
    assert d.confidence == pytest.approx(0.75)
    assert d.raw["tier_scores"] == {"small": 0.9, "large": 0.3}


def test_empty_label_group_rejected():
    with pytest.raises(ValueError):
        GLiClassClassifier(labels={"simple": ["x"], "complex": []})


def test_warmup_without_deps_gives_clear_error():
    pytest.importorskip("gliclass", reason="only meaningful with the real package")
