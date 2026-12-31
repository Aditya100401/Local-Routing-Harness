import time
from typing import Any

from app.classifiers.base import ClassificationContext, Classifier, RouteDecision, Tier

try:  # optional extra: `uv sync --extra gliclass`
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline
    from transformers import AutoTokenizer
except ImportError:
    GLiClassModel = ZeroShotClassificationPipeline = AutoTokenizer = None

DEFAULT_LABELS: dict[str, list[str]] = {
    "simple": ["simple question", "formatting", "short factual lookup", "casual chat"],
    "complex": ["multi-step reasoning", "coding task", "research or analysis", "math proof"],
}


def map_scores(
    scores: dict[str, float], labels: dict[str, list[str]]
) -> tuple[Tier, float, dict[str, float]]:
    """Map per-label scores to (tier, confidence, per-tier max score); absent labels count as 0."""
    best = {
        tier: max((scores.get(label, 0.0) for label in labels[key]), default=0.0)
        for tier, key in (("small", "simple"), ("large", "complex"))
    }
    total = best["small"] + best["large"]
    if total <= 0:
        return "large", 0.5, best  # no signal: ambiguous, take the safe tier
    tier: Tier = "large" if best["large"] >= best["small"] else "small"
    return tier, max(best.values()) / total, best


class GLiClassClassifier(Classifier):
    def __init__(
        self,
        model_id: str = "knowledgator/gliclass-base-v1.0",
        device: str = "cpu",
        labels: dict[str, list[str]] | None = None,
        classification_type: str = "multi-label",
        **_: Any,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.labels = labels or DEFAULT_LABELS
        for key in ("simple", "complex"):
            if not self.labels.get(key):
                raise ValueError(f"classifier.gliclass.labels.{key} must be a non-empty list")
        self.classification_type = classification_type
        self._pipeline: Any = None

    @property
    def name(self) -> str:
        return "gliclass"

    def warmup(self) -> None:
        if GLiClassModel is None:
            raise RuntimeError(
                "gliclass backend needs optional deps: run `uv sync --extra gliclass`"
            )
        model = GLiClassModel.from_pretrained(self.model_id)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._pipeline = ZeroShotClassificationPipeline(
            model, tokenizer, classification_type=self.classification_type, device=self.device
        )

    def classify(self, prompt: str, ctx: ClassificationContext) -> RouteDecision:
        if self._pipeline is None:
            self.warmup()
        start = time.perf_counter()
        all_labels = [*self.labels["simple"], *self.labels["complex"]]
        # threshold=0 so every label is returned (TODO: confirm against the installed version)
        results = self._pipeline(prompt, all_labels, threshold=0.0)[0]
        scores = {r["label"]: float(r["score"]) for r in results}
        tier, confidence, best = map_scores(scores, self.labels)
        return RouteDecision(
            tier=tier,
            confidence=min(max(confidence, 0.0), 1.0),
            reasoning=f"gliclass simple={best['small']:.2f} complex={best['large']:.2f}",
            raw={"label_scores": scores, "tier_scores": best},
            latency_ms=(time.perf_counter() - start) * 1000,
            backend_name=self.name,
        )
