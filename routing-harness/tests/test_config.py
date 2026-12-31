import pytest
import yaml
from pydantic import ValidationError

from app.config import load_config

MODELS = {
    "small": {"id": "s", "base_url": "http://s/v1", "label": "S"},
    "large": {"id": "l", "base_url": "http://l/v1", "label": "L"},
}


def write(tmp_path, **sections):
    data = {"models": MODELS, "classifier": {"backend": "heuristic"}, **sections}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_minimal_config_uses_defaults(tmp_path):
    cfg = load_config(write(tmp_path))
    assert cfg.routing.low_confidence_action == "large"
    assert cfg.routing.low_confidence_threshold == 0.6
    assert cfg.routing.annotate is True
    assert cfg.server.api_key_env is None
    assert cfg.logging.decisions_path is None
    assert cfg.models["small"].api_key_env is None


def test_full_config(tmp_path):
    path = write(
        tmp_path,
        routing={"low_confidence_action": "small", "low_confidence_threshold": 0.8,
                 "annotate": False},
        server={"api_key_env": "MY_KEY"},
        logging={"decisions_path": "d.jsonl"},
        classifier={"backend": "heuristic", "heuristic": {"max_tokens_for_small": 5}},
    )  # fmt: skip
    cfg = load_config(path)
    assert cfg.routing.low_confidence_action == "small"
    assert cfg.routing.low_confidence_threshold == 0.8
    assert cfg.routing.annotate is False
    assert cfg.server.api_key_env == "MY_KEY"
    assert cfg.logging.decisions_path == "d.jsonl"
    assert cfg.classifier.backend == "heuristic"
    assert cfg.classifier.options == {"heuristic": {"max_tokens_for_small": 5}}


def test_unknown_tier_rejected(tmp_path):
    path = write(tmp_path, models={**MODELS, "medium": MODELS["small"]})
    with pytest.raises(ValidationError):
        load_config(path)


def test_bad_low_confidence_action_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, routing={"low_confidence_action": "medium"}))


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_threshold_out_of_range_rejected(tmp_path, value):
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, routing={"low_confidence_threshold": value}))


def test_missing_classifier_section_raises(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"models": MODELS}))
    with pytest.raises(KeyError):
        load_config(path)
