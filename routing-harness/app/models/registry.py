import os
from dataclasses import dataclass

from app.config import Config, Tier


@dataclass(frozen=True)
class Upstream:
    tier: Tier
    model_id: str
    base_url: str
    label: str
    api_key: str | None


def resolve_upstream(cfg: Config, tier: Tier) -> Upstream:
    m = cfg.models[tier]
    api_key = os.environ.get(m.api_key_env) if m.api_key_env else None
    return Upstream(
        tier=tier, model_id=m.id, base_url=m.base_url.rstrip("/"), label=m.label, api_key=api_key
    )
