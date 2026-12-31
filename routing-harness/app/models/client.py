from typing import Any

import httpx

from app.models.registry import Upstream

# Reads are unbounded: llama-swap may need 5-30+ s to cold-start a model before the first byte.
TIMEOUT = httpx.Timeout(connect=10.0, read=None, write=30.0, pool=None)


class UpstreamError(Exception):
    def __init__(self, status_code: int, message: str, type_: str, code: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.type = type_
        self.code = code

    def body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.type, "code": self.code}}


def _headers(up: Upstream) -> dict[str, str]:
    return {"Authorization": f"Bearer {up.api_key}"} if up.api_key else {}


def _who(up: Upstream) -> str:
    return f"{up.tier} model '{up.model_id}'"


def _transport_error(up: Upstream, exc: httpx.HTTPError) -> UpstreamError:
    return UpstreamError(
        503,
        f"{_who(up)} is unreachable or failed to load: {type(exc).__name__}: {exc}",
        "service_unavailable",
        "model_unavailable",
    )


def _status_error(up: Upstream, status: int, detail: str) -> UpstreamError:
    detail = detail.strip()[:300]
    if status >= 500:
        return UpstreamError(
            503,
            f"{_who(up)} failed to load or respond (upstream HTTP {status}): {detail}",
            "service_unavailable",
            "model_unavailable",
        )
    return UpstreamError(
        status,
        f"{_who(up)} rejected the request (upstream HTTP {status}): {detail}",
        "invalid_request_error",
        "upstream_rejected",
    )


async def forward_json(client: httpx.AsyncClient, up: Upstream, body: dict[str, Any]) -> Any:
    try:
        resp = await client.post(
            f"{up.base_url}/chat/completions", json=body, headers=_headers(up), timeout=TIMEOUT
        )
    except httpx.HTTPError as exc:
        raise _transport_error(up, exc) from exc
    if resp.status_code >= 400:
        raise _status_error(up, resp.status_code, resp.text)
    try:
        return resp.json()
    except ValueError as exc:
        raise UpstreamError(
            502, f"{_who(up)} returned invalid JSON", "api_error", "bad_upstream_response"
        ) from exc


async def open_stream(
    client: httpx.AsyncClient, up: Upstream, body: dict[str, Any]
) -> httpx.Response:
    """Connect and check status before the caller starts its own response; caller must aclose()."""
    req = client.build_request(
        "POST", f"{up.base_url}/chat/completions", json=body, headers=_headers(up), timeout=TIMEOUT
    )
    try:
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as exc:
        raise _transport_error(up, exc) from exc
    if resp.status_code >= 400:
        try:
            detail = (await resp.aread()).decode(errors="replace")
        finally:
            await resp.aclose()
        raise _status_error(up, resp.status_code, detail)
    return resp
