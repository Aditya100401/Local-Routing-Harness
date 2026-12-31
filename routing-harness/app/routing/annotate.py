from typing import Any

from app.classifiers.base import RouteDecision
from app.config import Tier


def badge(tier: Tier, model_id: str, decision: RouteDecision) -> str:
    return f"*↳ routed to {tier} — {model_id} (confidence {decision.confidence:.2f})*\n\n"


def prefix_completion(payload: Any, text: str) -> None:
    try:
        msg = payload["choices"][0]["message"]
        if isinstance(msg.get("content"), str):
            msg["content"] = text + msg["content"]
    except (KeyError, IndexError, TypeError):
        pass
