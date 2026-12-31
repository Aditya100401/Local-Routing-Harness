from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

Tier = Literal["small", "large"]


class ChatMessage(BaseModel):
    role: str
    content: Any = ""


class ClassificationContext(BaseModel):
    conversation_history: list[ChatMessage] | None = None
    attachment_summaries: list[str] | None = None


class RouteDecision(BaseModel):
    tier: Tier
    confidence: float = Field(ge=0, le=1)
    reasoning: str | None = None
    raw: dict[str, Any] | None = None
    latency_ms: float = 0.0
    backend_name: str


class Classifier(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def classify(self, prompt: str, ctx: ClassificationContext) -> RouteDecision: ...

    def warmup(self) -> None:
        return None
