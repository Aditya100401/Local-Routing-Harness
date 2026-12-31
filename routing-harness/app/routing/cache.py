import hashlib
import json
from collections import OrderedDict
from typing import Any

from app.classifiers.base import RouteDecision
from app.config import Tier


def turn_key(messages: list[dict[str, Any]]) -> str:
    """Hash of the conversation through the latest user message, so tool-loop steps share a key."""
    end = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    blob = json.dumps(messages[: end + 1], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class RouteCache:
    def __init__(self, maxsize: int = 256) -> None:
        self.maxsize = maxsize
        self._data: OrderedDict[str, tuple[Tier, RouteDecision]] = OrderedDict()

    def get(self, key: str) -> tuple[Tier, RouteDecision] | None:
        if key in self._data:
            self._data.move_to_end(key)
            return self._data[key]
        return None

    def put(self, key: str, value: tuple[Tier, RouteDecision]) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)
