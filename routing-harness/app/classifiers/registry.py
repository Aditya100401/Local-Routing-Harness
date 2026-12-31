import importlib

from app.classifiers.base import Classifier
from app.config import ClassifierConfig

# backend name -> "module:Class"; imported lazily so heavy deps load only when selected
BACKENDS: dict[str, str] = {
    "heuristic": "app.classifiers.heuristic_backend:HeuristicClassifier",
    "gliclass": "app.classifiers.gliclass_backend:GLiClassClassifier",
}


def get_classifier(cfg: ClassifierConfig) -> Classifier:
    try:
        target = BACKENDS[cfg.backend]
    except KeyError:
        raise ValueError(
            f"Unknown classifier backend {cfg.backend!r}; available: {sorted(BACKENDS)}"
        ) from None
    module_name, class_name = target.split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(**cfg.options.get(cfg.backend, {}))
