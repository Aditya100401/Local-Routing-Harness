import pytest

from app.classifiers.base import ClassificationContext, Classifier, RouteDecision
from app.config import ClassifierConfig, Config, ModelConfig, RoutingConfig
from app.models.registry import Upstream


@pytest.fixture
def cfg() -> Config:
    return Config(
        models={
            "small": ModelConfig(id="small-model", base_url="http://small.test/v1", label="S"),
            "large": ModelConfig(id="large-model", base_url="http://large.test/v1", label="L"),
        },
        routing=RoutingConfig(low_confidence_action="large", low_confidence_threshold=0.6),
        classifier=ClassifierConfig(backend="heuristic", options={}),
    )


@pytest.fixture
def upstream() -> Upstream:
    return Upstream(
        tier="small", model_id="small-model", base_url="http://small.test/v1", label="S",
        api_key=None,
    )  # fmt: skip


class SpyClassifier(Classifier):
    """Returns a fixed decision and records every prompt it is asked to classify."""

    def __init__(self, tier="small", confidence=0.9) -> None:
        self.tier = tier
        self.confidence = confidence
        self.prompts: list[str] = []

    @property
    def name(self) -> str:
        return "spy"

    def classify(self, prompt: str, ctx: ClassificationContext) -> RouteDecision:
        self.prompts.append(prompt)
        return RouteDecision(tier=self.tier, confidence=self.confidence, backend_name="spy")


@pytest.fixture
def spy() -> SpyClassifier:
    return SpyClassifier()
