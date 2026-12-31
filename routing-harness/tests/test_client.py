import httpx
import pytest
import respx

from app.models.client import UpstreamError, forward_json, open_stream
from app.models.registry import Upstream

URL = "http://small.test/v1/chat/completions"
BODY = {"model": "small-model", "messages": []}


@pytest.fixture
async def http():
    async with httpx.AsyncClient() as client:
        yield client


async def failure(call) -> UpstreamError:
    with pytest.raises(UpstreamError) as info:
        await call
    return info.value


@pytest.mark.parametrize("call", [forward_json, open_stream])
@pytest.mark.parametrize("exc", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")])
@respx.mock
async def test_transport_errors_become_503(http, upstream, call, exc):
    respx.post(URL).mock(side_effect=exc)
    err = await failure(call(http, upstream, BODY))
    assert (err.status_code, err.type, err.code) == (
        503, "service_unavailable", "model_unavailable",
    )  # fmt: skip
    assert "small model 'small-model'" in err.message
    assert type(exc).__name__ in err.message


@pytest.mark.parametrize("call", [forward_json, open_stream])
@respx.mock
async def test_upstream_500_becomes_503(http, upstream, call):
    respx.post(URL).mock(return_value=httpx.Response(500, text="model crashed"))
    err = await failure(call(http, upstream, BODY))
    assert (err.status_code, err.type, err.code) == (
        503, "service_unavailable", "model_unavailable",
    )  # fmt: skip
    assert "small model 'small-model'" in err.message
    assert "HTTP 500" in err.message
    assert "model crashed" in err.message


@pytest.mark.parametrize("call", [forward_json, open_stream])
@pytest.mark.parametrize("status", [400, 404, 429])
@respx.mock
async def test_upstream_4xx_keeps_status(http, upstream, call, status):
    respx.post(URL).mock(return_value=httpx.Response(status, text="nope"))
    err = await failure(call(http, upstream, BODY))
    assert (err.status_code, err.type, err.code) == (
        status, "invalid_request_error", "upstream_rejected",
    )  # fmt: skip
    assert "small model 'small-model'" in err.message


@pytest.mark.parametrize("call", [forward_json, open_stream])
@respx.mock
async def test_upstream_error_text_truncated_to_300(http, upstream, call):
    respx.post(URL).mock(return_value=httpx.Response(500, text="x" * 1000))
    err = await failure(call(http, upstream, BODY))
    assert "x" * 300 in err.message
    assert "x" * 301 not in err.message


@respx.mock
async def test_invalid_json_body_is_502(http, upstream):
    respx.post(URL).mock(return_value=httpx.Response(200, text="<html>"))
    err = await failure(forward_json(http, upstream, BODY))
    assert (err.status_code, err.type, err.code) == (502, "api_error", "bad_upstream_response")
    assert "small model 'small-model'" in err.message


@respx.mock
async def test_forward_json_success_and_auth_header(http):
    up = Upstream("small", "small-model", "http://small.test/v1", "S", api_key="sekret")
    route = respx.post(URL).mock(return_value=httpx.Response(200, json={"ok": 1}))
    assert await forward_json(http, up, BODY) == {"ok": 1}
    assert route.calls[0].request.headers["authorization"] == "Bearer sekret"


@respx.mock
async def test_no_auth_header_without_api_key(http, upstream):
    route = respx.post(URL).mock(return_value=httpx.Response(200, json={}))
    await forward_json(http, upstream, BODY)
    assert "authorization" not in route.calls[0].request.headers


async def test_open_stream_error_closes_response(http, upstream, monkeypatch):
    closed = []
    resp = httpx.Response(500, text="boom")
    original = resp.aclose

    async def tracking_aclose():
        closed.append(True)
        await original()

    async def fake_send(request, **_):
        return resp

    monkeypatch.setattr(resp, "aclose", tracking_aclose)
    monkeypatch.setattr(http, "send", fake_send)
    await failure(open_stream(http, upstream, BODY))
    assert closed


@respx.mock
async def test_open_stream_success_returns_open_response(http, upstream):
    respx.post(URL).mock(return_value=httpx.Response(200, content=b"data: x\n\n"))
    resp = await open_stream(http, upstream, BODY)
    try:
        assert b"".join([c async for c in resp.aiter_raw()]) == b"data: x\n\n"
    finally:
        await resp.aclose()
