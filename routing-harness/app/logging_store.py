import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path

_lock = threading.Lock()


def log_decision(
    path: str | None,
    *,
    requested_model: str,
    tier: str,
    upstream_model: str,
    backend: str,
    confidence: float,
    latency_ms: float,
    overridden: bool,
    prompt: str,
) -> None:
    if not path:
        return
    record = {
        "ts": datetime.now(UTC).isoformat(),
        "requested_model": requested_model,
        "tier": tier,
        "upstream_model": upstream_model,
        "backend": backend,
        "confidence": confidence,
        "latency_ms": latency_ms,
        "overridden": overridden,
        # hash + length only: logs must not hold private prompt text
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
        "prompt_len": len(prompt),
    }
    with _lock, Path(path).open("a") as f:
        f.write(json.dumps(record) + "\n")
