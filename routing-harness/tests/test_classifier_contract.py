import re
from pathlib import Path

import pytest

from app.classifiers.base import ClassificationContext, RouteDecision
from app.classifiers.registry import BACKENDS, get_classifier
from app.config import ClassifierConfig

PROMPTS = [
    "format this as JSON: a=1, b=2",
    "what's the capital of France?",
    "Compare the trade-offs of these two architectures and design a migration plan.\n"
    "```python\nprint('hi')\n```",
    "",
]


@pytest.mark.parametrize("backend", sorted(BACKENDS))
@pytest.mark.parametrize("prompt", PROMPTS)
def test_backend_honors_contract(backend: str, prompt: str):
    clf = get_classifier(ClassifierConfig(backend=backend, options={}))
    try:
        clf.warmup()
    except RuntimeError as exc:  # optional-dependency backends (e.g. gliclass) may be uninstalled
        pytest.skip(str(exc))
    decision = clf.classify(prompt, ClassificationContext())
    assert isinstance(decision, RouteDecision)
    assert decision.tier in ("small", "large")
    assert 0 <= decision.confidence <= 1
    assert decision.backend_name == clf.name


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="Unknown classifier backend"):
        get_classifier(ClassifierConfig(backend="nope", options={}))


def test_heuristic_separates_simple_and_complex():
    clf = get_classifier(ClassifierConfig(backend="heuristic", options={}))
    simple = clf.classify(PROMPTS[1], ClassificationContext())
    complex_ = clf.classify(PROMPTS[2], ClassificationContext())
    assert simple.tier == "small"
    assert complex_.tier == "large"


def test_app_code_never_imports_a_backend_module():
    root = Path(__file__).parent.parent / "app"
    offenders = []
    for path in root.rglob("*.py"):
        if path.parent.name == "classifiers" and path.name.endswith("_backend.py"):
            continue
        if re.search(r"^\s*(from|import)\s+\S*_backend", path.read_text(), re.MULTILINE):
            offenders.append(str(path))
    assert not offenders
