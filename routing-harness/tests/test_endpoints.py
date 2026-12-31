import json

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.config import LoggingConfig, RoutingConfig, ServerConfig
from app.main import create_app

SMALL_URL = "http://small.test/v1/chat/completions"
LARGE_URL = "http://large.test/v1/chat/completions"
SIMPLE = {"messages": [{"role": "user", "content": "capital of France?"}]}
COMPLEX = {
    "messages": [
        {"role": "user", "content": "Compare trade-offs and design an architecture:\n```x```"}
    ]
}
REPLY = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
SSE = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {}}}]


def make_client(cfg, spy=None):
    """Context manager yielding a TestClient; optionally swaps in a spy classifier."""
    return _Ctx(cfg, spy)


class _Ctx:
    def __init__(self, cfg, spy):
        self.cfg, self.spy = cfg, spy

    def __enter__(self):
        self.tc = TestClient(create_app(self.cfg), raise_server_exceptions=False)
        self.tc.__enter__()
        if self.spy:
            self.tc.app.state.classifier = self.spy
        return self.tc

    def __exit__(self, *exc):
        return self.tc.__exit__(*exc)


@pytest.fixture
def client(cfg):
    with make_client(cfg) as c:
        yield c


@pytest.fixture
def spy_client(cfg, spy):
    with make_client(cfg, spy) as c:
        yield c


@pytest.fixture
def small():
    return respx.post(SMALL_URL).mock(return_value=httpx.Response(200, json=REPLY))


@pytest.fixture
def large():
    return respx.post(LARGE_URL).mock(return_value=httpx.Response(200, json=REPLY))


def sse_response(content=SSE):
    return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"})


def sent_body(route) -> dict:
    return json.loads(route.calls[0].request.content)


def content_of(resp) -> str:
    return resp.json()["choices"][0]["message"]["content"]


# --- models ---


def test_models_lists_auto_and_force_models(client):
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["auto-router", "force-small", "force-large"]


# --- auth ---


@pytest.fixture
def authed_cfg(cfg, monkeypatch):
    monkeypatch.setenv("HARNESS_TEST_KEY", "sekret")
    return cfg.model_copy(update={"server": ServerConfig(api_key_env="HARNESS_TEST_KEY")})


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Basic sekret"},
        {"Authorization": "sekret"},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "Bearer "},
    ],
)
def test_auth_rejects_bad_credentials(authed_cfg, headers):
    with make_client(authed_cfg) as c:
        for resp in (c.get("/v1/models", headers=headers),
                     c.post("/v1/chat/completions", json=SIMPLE, headers=headers)):  # fmt: skip
            assert resp.status_code == 401
            assert resp.json()["error"]["code"] == "invalid_api_key"


@respx.mock
def test_auth_accepts_correct_token(authed_cfg, small):
    with make_client(authed_cfg) as c:
        headers = {"Authorization": "Bearer sekret"}
        assert c.get("/v1/models", headers=headers).status_code == 200
        assert c.post("/v1/chat/completions", json=SIMPLE, headers=headers).status_code == 200


@respx.mock
def test_auth_scheme_is_case_insensitive(authed_cfg, small):
    with make_client(authed_cfg) as c:
        resp = c.post(
            "/v1/chat/completions", json=SIMPLE, headers={"Authorization": "bearer sekret"}
        )
        assert resp.status_code == 200


@respx.mock
def test_auth_off_when_env_var_unset(cfg, monkeypatch, small):
    monkeypatch.delenv("HARNESS_TEST_KEY", raising=False)
    cfg = cfg.model_copy(update={"server": ServerConfig(api_key_env="HARNESS_TEST_KEY")})
    with make_client(cfg) as c:
        assert c.post("/v1/chat/completions", json=SIMPLE).status_code == 200


@respx.mock
def test_auth_off_by_default(client, small):
    assert client.post("/v1/chat/completions", json=SIMPLE).status_code == 200


# --- request validation ---


def test_malformed_json_is_400(client):
    resp = client.post(
        "/v1/chat/completions", content=b"{nope", headers={"content-type": "application/json"}
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "bad_json"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"messages": None},
        {"messages": "hi"},
        {"messages": {"role": "user"}},
        {"messages": ["hi"]},
        {"messages": [{"role": "user", "content": "x"}, 3]},
        [],
        "text",
    ],
)
def test_invalid_messages_is_400(client, body):
    resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_messages"


# --- routing and responses ---


@respx.mock
def test_simple_prompt_goes_to_small(client, small, large):
    resp = client.post("/v1/chat/completions", json=SIMPLE)
    assert resp.status_code == 200
    assert small.called and not large.called
    assert sent_body(small)["model"] == "small-model"


@respx.mock
def test_complex_prompt_goes_to_large(client, small, large):
    client.post("/v1/chat/completions", json=COMPLEX)
    assert large.called and not small.called
    assert sent_body(large)["model"] == "large-model"


@respx.mock
def test_routed_headers(client, small):
    resp = client.post("/v1/chat/completions", json=SIMPLE)
    assert resp.headers["x-routed-tier"] == "small"
    assert resp.headers["x-routed-model"] == "small-model"
    assert resp.headers["x-routed-backend"] == "heuristic"
    assert resp.headers["x-route-confidence"] == "1.00"


@respx.mock
def test_streaming_success_has_routed_headers(client, small):
    small.mock(return_value=sse_response())
    with client.stream("POST", "/v1/chat/completions", json={**SIMPLE, "stream": True}) as resp:
        assert resp.headers["x-routed-tier"] == "small"
        assert resp.headers["content-type"].startswith("text/event-stream")


@respx.mock
def test_non_streaming_gets_badge_prefix(client, small):
    resp = client.post("/v1/chat/completions", json=SIMPLE)
    text = content_of(resp)
    assert text.startswith("*↳ routed to small — small-model")
    assert text.endswith("ok")


@respx.mock
def test_no_badge_with_tools_non_streaming(client, small):
    resp = client.post("/v1/chat/completions", json={**SIMPLE, "tools": TOOLS})
    assert resp.json() == REPLY


@respx.mock
def test_no_badge_when_annotate_disabled(cfg, small):
    cfg = cfg.model_copy(update={"routing": RoutingConfig(annotate=False)})
    with make_client(cfg) as c:
        assert c.post("/v1/chat/completions", json=SIMPLE).json() == REPLY


# --- streaming ---


@respx.mock
def test_stream_gets_badge_chunk_then_upstream_bytes(client, small):
    small.mock(return_value=sse_response())
    resp = client.post("/v1/chat/completions", json={**SIMPLE, "stream": True})
    assert resp.content.endswith(SSE)
    badge_part = resp.content[: -len(SSE)]
    assert badge_part.startswith(b"data: ") and badge_part.endswith(b"\n\n")
    chunk = json.loads(badge_part[len(b"data: ") :])
    assert chunk["object"] == "chat.completion.chunk"
    assert chunk["model"] == "small-model"
    assert "routed to small" in chunk["choices"][0]["delta"]["content"]


@respx.mock
def test_stream_byte_identical_when_annotate_disabled(cfg, small):
    small.mock(return_value=sse_response())
    cfg = cfg.model_copy(update={"routing": RoutingConfig(annotate=False)})
    with make_client(cfg) as c:
        assert c.post("/v1/chat/completions", json={**SIMPLE, "stream": True}).content == SSE


@respx.mock
def test_stream_byte_identical_with_tools(client, small):
    small.mock(return_value=sse_response())
    resp = client.post("/v1/chat/completions", json={**SIMPLE, "stream": True, "tools": TOOLS})
    assert resp.content == SSE


@respx.mock
def test_stream_byte_identical_for_force_model(client, large):
    large.mock(return_value=sse_response())
    body = {**SIMPLE, "model": "force-large", "stream": True}
    assert client.post("/v1/chat/completions", json=body).content == SSE


@respx.mock
def test_streamed_tool_call_deltas_pass_through_unchanged(client, small):
    delta = (
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function",'
        b'"function":{"name":"f","arguments":"{\\"a\\":"}}]}}]}\n\n'
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
        b'"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}\n\n'
        b"data: [DONE]\n\n"
    )
    small.mock(return_value=sse_response(delta))
    resp = client.post("/v1/chat/completions", json={**SIMPLE, "stream": True, "tools": TOOLS})
    assert resp.content == delta


# --- overrides ---


@pytest.mark.parametrize(
    ("model", "route_name"), [("force-small", "small"), ("force-large", "large")]
)
@respx.mock
def test_force_models_skip_classifier_and_badge(cfg, spy, model, route_name, small, large):
    with make_client(cfg, spy) as c:
        resp = c.post("/v1/chat/completions", json={**COMPLEX, "model": model})
    assert spy.prompts == []
    assert resp.json() == REPLY
    routes = {"small": small, "large": large}
    assert routes[route_name].called
    assert not routes["large" if route_name == "small" else "small"].called
    assert resp.headers["x-routed-backend"] == "override"
    assert resp.headers["x-route-confidence"] == "1.00"


@pytest.mark.parametrize("model", ["auto-router", "gpt-4", None, 7])
@respx.mock
def test_other_model_names_use_classifier(spy_client, spy, small, model):
    body = {**SIMPLE, "model": model}
    assert spy_client.post("/v1/chat/completions", json=body).status_code == 200
    assert spy.prompts == ["capital of France?"]


# --- forwarding fidelity ---


@respx.mock
def test_tools_and_tool_messages_forwarded_unchanged(client, small):
    messages = [
        {"role": "user", "content": "what is the weather"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    ]  # fmt: skip
    choice = {"type": "function", "function": {"name": "f"}}
    body = {"model": "auto-router", "messages": messages, "tools": TOOLS, "tool_choice": choice,
            "temperature": 0.2}  # fmt: skip
    client.post("/v1/chat/completions", json=body)
    assert sent_body(small) == {**body, "model": "small-model"}


@respx.mock
def test_tool_call_response_is_returned_unmodified(client, small):
    payload = {"choices": [{"message": {"role": "assistant", "content": None,
                                        "tool_calls": [{"id": "c1"}]}}]}  # fmt: skip
    small.mock(return_value=httpx.Response(200, json=payload))
    resp = client.post("/v1/chat/completions", json={**SIMPLE, "tools": TOOLS})
    assert resp.json() == payload


# --- tool loop and cache ---


@respx.mock
def test_classifier_called_once_across_tool_loop(spy_client, spy, small):
    messages = [{"role": "user", "content": "what is the weather"}]
    spy_client.post("/v1/chat/completions", json={"messages": messages, "tools": TOOLS})
    for i in range(3):
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}"}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": "r"},
        ]
        resp = spy_client.post("/v1/chat/completions", json={"messages": messages, "tools": TOOLS})
        assert resp.headers["x-routed-tier"] == "small"
    assert len(spy.prompts) == 1
    assert small.call_count == 4


@respx.mock
def test_new_user_turn_reclassifies(spy_client, spy, small):
    spy_client.post("/v1/chat/completions", json=SIMPLE)
    msgs = [*SIMPLE["messages"], {"role": "assistant", "content": "Paris"},
            {"role": "user", "content": "and Spain?"}]  # fmt: skip
    spy_client.post("/v1/chat/completions", json={"messages": msgs})
    assert spy.prompts == ["capital of France?", "and Spain?"]


# --- upstream failures: 503, no fallback ---


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "failure",
    [
        {"side_effect": httpx.ConnectError("refused")},
        {"return_value": httpx.Response(500, text="boom")},
    ],
)
@respx.mock
def test_upstream_failure_is_503_without_fallback(client, small, large, failure, stream):
    small.mock(**failure)
    resp = client.post("/v1/chat/completions", json={**SIMPLE, "stream": stream})
    assert resp.status_code == 503
    err = resp.json()["error"]
    assert (err["type"], err["code"]) == ("service_unavailable", "model_unavailable")
    assert "small model 'small-model'" in err["message"]
    assert not large.called


@pytest.mark.parametrize("stream", [False, True])
@respx.mock
def test_large_failure_does_not_fall_back_to_small(client, small, large, stream):
    large.mock(side_effect=httpx.ConnectError("refused"))
    resp = client.post("/v1/chat/completions", json={**COMPLEX, "stream": stream})
    assert resp.status_code == 503
    assert "large model 'large-model'" in resp.json()["error"]["message"]
    assert not small.called


@respx.mock
def test_upstream_4xx_is_passed_through_as_error(client, small):
    small.mock(return_value=httpx.Response(400, text="bad"))
    resp = client.post("/v1/chat/completions", json=SIMPLE)
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "upstream_rejected"


# --- decision log ---


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@respx.mock
def test_decision_logged_once_per_fresh_decision(cfg, small, tmp_path):
    path = tmp_path / "d.jsonl"
    cfg = cfg.model_copy(update={"logging": LoggingConfig(decisions_path=str(path))})
    with make_client(cfg) as c:
        c.post("/v1/chat/completions", json=SIMPLE)
        assert len(read_log(path)) == 1
        # same turn again (tool-loop step): cache hit, no new row
        c.post("/v1/chat/completions", json=SIMPLE)
        assert len(read_log(path)) == 1
        c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "other"}]})
    rows = read_log(path)
    assert len(rows) == 2
    assert rows[0]["tier"] == "small"
    assert rows[0]["overridden"] is False
    assert "capital of France?" not in path.read_text()


@respx.mock
def test_override_is_logged_every_time(cfg, large, tmp_path):
    path = tmp_path / "d.jsonl"
    cfg = cfg.model_copy(update={"logging": LoggingConfig(decisions_path=str(path))})
    with make_client(cfg) as c:
        for _ in range(2):
            c.post("/v1/chat/completions", json={**SIMPLE, "model": "force-large"})
    rows = read_log(path)
    assert len(rows) == 2
    assert all(r["overridden"] and r["tier"] == "large" for r in rows)


@respx.mock
def test_unwritable_log_path_does_not_fail_request(cfg, small, tmp_path):
    bad = tmp_path / "missing-dir" / "d.jsonl"
    cfg = cfg.model_copy(update={"logging": LoggingConfig(decisions_path=str(bad))})
    with make_client(cfg) as c:
        assert c.post("/v1/chat/completions", json=SIMPLE).status_code == 200
