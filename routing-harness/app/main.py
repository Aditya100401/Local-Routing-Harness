import hmac
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.classifiers.base import RouteDecision
from app.classifiers.registry import get_classifier
from app.config import Config, Tier, load_config
from app.logging_store import log_decision
from app.models.client import UpstreamError, forward_json, open_stream
from app.models.registry import resolve_upstream
from app.routing.annotate import badge, prefix_completion
from app.routing.cache import RouteCache, turn_key
from app.routing.decide import decide, latest_user_prompt
from app.routing.override import AUTO_MODEL, MODEL_IDS, forced_tier

log = logging.getLogger("routing-harness")


def error_response(status: int, message: str, type_: str, code: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": type_, "code": code}}, status_code=status
    )


def _badge_chunk(text: str, model_id: str) -> bytes:
    chunk = {
        "id": f"chatcmpl-route-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}
        ],
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


def create_app(cfg: Config | None = None) -> FastAPI:
    config = cfg or load_config(os.environ.get("HARNESS_CONFIG", "config.yaml"))
    api_key = os.environ.get(config.server.api_key_env) if config.server.api_key_env else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.config = config
        app.state.classifier = get_classifier(config.classifier)
        app.state.classifier.warmup()
        app.state.route_cache = RouteCache()
        app.state.http = httpx.AsyncClient()
        yield
        await app.state.http.aclose()

    async def require_auth(request: Request) -> None:
        if not api_key:
            return
        supplied = request.headers.get("authorization", "")
        scheme, _, token = supplied.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(token.encode(), api_key.encode()):
            raise HTTPException(401, "Invalid or missing API key")

    app = FastAPI(title="routing-harness", lifespan=lifespan, dependencies=[Depends(require_auth)])

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException):
        code = "invalid_api_key" if exc.status_code == 401 else "http_error"
        return error_response(exc.status_code, str(exc.detail), "invalid_request_error", code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return error_response(400, "Invalid request", "invalid_request_error", "bad_request")

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": [{"id": m, "object": "model"} for m in MODEL_IDS]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return error_response(400, "Malformed JSON body", "invalid_request_error", "bad_json")
        messages = body.get("messages") if isinstance(body, dict) else None
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            return error_response(
                400, "'messages' must be a list of message objects", "invalid_request_error",
                "invalid_messages",
            )  # fmt: skip

        requested = body.get("model") if isinstance(body.get("model"), str) else AUTO_MODEL
        forced = forced_tier(requested)
        fresh = True  # False when the decision comes from the per-turn cache (tool-loop steps)
        tier: Tier
        decision: RouteDecision
        if forced:
            tier = forced
            decision = RouteDecision(
                tier=forced, confidence=1.0, reasoning="manual override", backend_name="override"
            )
        else:
            cache: RouteCache = request.app.state.route_cache
            key = turn_key(messages)
            hit = cache.get(key)
            if hit:
                tier, decision = hit
                fresh = False
            else:
                tier, decision = decide(request.app.state.classifier, config.routing, messages)
                cache.put(key, (tier, decision))
        up = resolve_upstream(config, tier)
        if fresh:
            try:
                log_decision(
                    config.logging.decisions_path,
                    requested_model=requested,
                    tier=tier,
                    upstream_model=up.model_id,
                    backend=decision.backend_name,
                    confidence=decision.confidence,
                    latency_ms=decision.latency_ms,
                    overridden=forced is not None,
                    prompt=latest_user_prompt(messages),
                )
            except OSError:  # a bad log path must not fail the chat request
                log.exception("failed to write decision log")
        log.info(
            "routed tier=%s model=%s backend=%s confidence=%.2f",
            tier,
            up.model_id,
            decision.backend_name,
            decision.confidence,
        )
        headers = {
            "X-Routed-Tier": tier,
            "X-Routed-Model": up.model_id,
            "X-Routed-Backend": decision.backend_name,
            "X-Route-Confidence": f"{decision.confidence:.2f}",
        }
        # Badge only for auto-router, and never when `tools` is present: a tool-call reply must
        # stay a pure tool_calls message, and prefixing content could corrupt it.
        text = (
            badge(tier, up.model_id, decision)
            if config.routing.annotate and not forced and not body.get("tools")
            else None
        )

        upstream_body = {**body, "model": up.model_id}
        http: httpx.AsyncClient = request.app.state.http
        try:
            if not body.get("stream"):
                payload: Any = await forward_json(http, up, upstream_body)
                if text:
                    prefix_completion(payload, text)
                return JSONResponse(payload, headers=headers)
            resp = await open_stream(http, up, upstream_body)
        except UpstreamError as exc:
            return JSONResponse(exc.body(), status_code=exc.status_code, headers=headers)

        async def stream():
            try:
                if text:
                    yield _badge_chunk(text, up.model_id)
                async for chunk in resp.aiter_raw():
                    yield chunk
            finally:
                await resp.aclose()

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers=headers,
            background=BackgroundTask(resp.aclose),
        )

    return app
