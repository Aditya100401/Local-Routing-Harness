from typing import Any

from app.classifiers.base import ClassificationContext, Classifier, RouteDecision
from app.config import RoutingConfig, Tier


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def latest_user_prompt(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return _text(msg.get("content"))
    return ""


def decide(
    classifier: Classifier, policy: RoutingConfig, messages: list[dict[str, Any]]
) -> tuple[Tier, RouteDecision]:
    decision = classifier.classify(latest_user_prompt(messages), ClassificationContext())
    tier: Tier = decision.tier
    if decision.confidence < policy.low_confidence_threshold:
        tier = policy.low_confidence_action
    return tier, decision
