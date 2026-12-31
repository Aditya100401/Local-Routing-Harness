import re
import time
from typing import Any

from app.classifiers.base import ClassificationContext, Classifier, RouteDecision

COMPLEX_KEYWORDS = re.compile(
    r"\b(analy[sz]e|compare|research|design|architecture|debug|refactor|implement|"
    r"algorithm|prove|derive|step[- ]by[- ]step|trade-?offs?|explain why)\b",
    re.IGNORECASE,
)


class HeuristicClassifier(Classifier):
    def __init__(self, max_tokens_for_small: int = 40, **_: Any) -> None:
        self.max_tokens_for_small = max_tokens_for_small

    @property
    def name(self) -> str:
        return "heuristic"

    def classify(self, prompt: str, ctx: ClassificationContext) -> RouteDecision:
        start = time.perf_counter()
        tokens = len(prompt.split())
        signals = {
            "code_fence": "```" in prompt,
            "keywords": len(COMPLEX_KEYWORDS.findall(prompt)),
            "long": tokens > self.max_tokens_for_small,
        }
        score = (
            0.5 * signals["code_fence"] + 0.3 * min(signals["keywords"], 2) + 0.3 * signals["long"]
        )
        score = min(score, 1.0)
        tier = "large" if score >= 0.5 else "small"
        confidence = 0.5 + abs(score - 0.5)
        return RouteDecision(
            tier=tier,
            confidence=min(confidence, 1.0),
            reasoning=f"heuristic signals: {signals}",
            raw={"score": score, "tokens": tokens, **signals},
            latency_ms=(time.perf_counter() - start) * 1000,
            backend_name=self.name,
        )
