import hashlib
import json

from app.logging_store import log_decision

KW = dict(
    requested_model="auto-router", tier="small", upstream_model="m", backend="heuristic",
    confidence=0.9, latency_ms=1.5, overridden=False,
)  # fmt: skip


def test_writes_one_json_line_per_decision(tmp_path):
    path = tmp_path / "d.jsonl"
    log_decision(str(path), prompt="one", **KW)
    log_decision(str(path), prompt="two", **KW)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["tier"] == "small"
    assert rows[0]["requested_model"] == "auto-router"
    assert rows[0]["overridden"] is False
    assert "ts" in rows[0]


def test_no_raw_prompt_but_hash_and_length(tmp_path):
    path = tmp_path / "d.jsonl"
    prompt = "my secret prompt text"
    log_decision(str(path), prompt=prompt, **KW)
    text = path.read_text()
    assert prompt not in text
    row = json.loads(text)
    assert row["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()[:16]
    assert row["prompt_len"] == len(prompt)


def test_none_or_empty_path_is_noop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log_decision(None, prompt="x", **KW)
    log_decision("", prompt="x", **KW)
    assert list(tmp_path.iterdir()) == []
