from app.config import Tier

AUTO_MODEL = "auto-router"
FORCE_MODELS: dict[str, Tier] = {"force-small": "small", "force-large": "large"}
MODEL_IDS = [AUTO_MODEL, *FORCE_MODELS]


def forced_tier(model: object) -> Tier | None:
    return FORCE_MODELS.get(model) if isinstance(model, str) else None
