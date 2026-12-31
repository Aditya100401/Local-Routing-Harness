from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

Tier = Literal["small", "large"]


class ModelConfig(BaseModel):
    id: str
    base_url: str
    label: str
    api_key_env: str | None = None


class RoutingConfig(BaseModel):
    low_confidence_action: Tier = "large"
    low_confidence_threshold: float = Field(default=0.6, ge=0, le=1)
    annotate: bool = True


class ServerConfig(BaseModel):
    api_key_env: str | None = None  # env var holding the bearer token; unset -> auth off


class LoggingConfig(BaseModel):
    decisions_path: str | None = None


class ClassifierConfig(BaseModel):
    backend: str
    options: dict[str, dict[str, Any]] = Field(default_factory=dict)


class Config(BaseModel):
    models: dict[Tier, ModelConfig]
    routing: RoutingConfig = RoutingConfig()
    server: ServerConfig = ServerConfig()
    logging: LoggingConfig = LoggingConfig()
    classifier: ClassifierConfig


def load_config(path: str | Path = "config.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    cls = dict(raw["classifier"])
    backend = cls.pop("backend")
    return Config(
        models=raw["models"],
        routing=raw.get("routing", {}),
        server=raw.get("server", {}),
        logging=raw.get("logging", {}),
        classifier=ClassifierConfig(backend=backend, options=cls),
    )
