"""The door for OpenClaw and VS Code on another computer: a small OpenAI-compatible API on its own port (OPENCLAW_PORT).

Port 11434 and llama-server stay on 127.0.0.1. This listener offers only GET /v1/models and POST /v1/chat/completions,
and only to clients that (1) connect from a network in OPENCLAW_ALLOW and (2) send "Authorization: Bearer
<OPENCLAW_API_KEY>". The model id says who is asking: "local-code" is VS Code and needs Code mode, anything else is
OpenClaw and needs OpenClaw mode; otherwise the answer is 503. Requests go to llama-server unchanged apart from the
model name and the thinking switch, so tool calls and streaming work as llama.cpp implements them.

It is off until OPENCLAW_API_KEY is set (./scripts/setup-openclaw.sh does that).
"""
from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import logging
import threading
import time
from typing import Callable, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from llama_chat import AGENT_MODES

logger = logging.getLogger("openvino-server.openclaw")


def parse_networks(text: str) -> list:
    """'192.168.4.0/24, 10.0.0.5' -> networks. This computer is always allowed; empty = this computer only."""
    nets = [ipaddress.ip_network("127.0.0.0/8")]
    for part in text.replace(";", ",").split(","):
        if part.strip():
            nets.append(ipaddress.ip_network(part.strip(), strict=False))
    return nets


def _error(status: int, message: str, code: str) -> JSONResponse:
    """OpenAI's error shape, so clients show the message."""
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": code, "code": code}})


async def _until_disconnect(request: Request, coro):
    """Await coro, but cancel it when the client goes away. A long prompt can take minutes before the first byte;
    cancelling closes the connection to llama-server, which then stops working on it. None = client left."""
    task = asyncio.ensure_future(coro)
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.5)
            if not task.done() and await request.is_disconnected():
                return None
        return task.result()
    finally:
        if not task.done():
            task.cancel()


class _Guard:
    """ASGI middleware: checks the client address, then the API key, before anything else runs."""

    def __init__(self, app, networks, api_key: str):
        self.app, self.networks, self.key = app, networks, api_key.encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await (self.app(scope, receive, send) if scope["type"] == "lifespan" else
                          send({"type": "websocket.close", "code": 1008}))
        host = (scope.get("client") or ("",))[0]
        try:
            allowed = any(ipaddress.ip_address(host) in n for n in self.networks)
        except ValueError:
            allowed = False
        if not allowed:
            logger.warning(f"[openclaw] Refused {host}: not in OPENCLAW_ALLOW")
            return await _error(403, "This address is not allowed (OPENCLAW_ALLOW in .env).", "forbidden")(scope, receive, send)
        given = dict(scope["headers"]).get(b"authorization", b"")
        scheme, _, token = given.partition(b" ")
        if scheme.lower() != b"bearer" or not hmac.compare_digest(token.strip(), self.key):
            logger.warning(f"[openclaw] Refused {host}: wrong or missing API key")
            return await _error(401, "Wrong or missing API key.", "invalid_api_key")(scope, receive, send)
        await self.app(scope, receive, send)


class _Relay(StreamingResponse):
    """A streamed answer that always runs `release`, also when the client leaves before the first chunk."""

    def __init__(self, *args, release, **kwargs):
        super().__init__(*args, **kwargs)
        self.release = release

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await asyncio.shield(self.release())


def create_app(api_key: str, allow: str, base_url: str, unavailable: Callable[[str], Optional[str]],
               thinking: bool, track: Callable[[int], None]) -> FastAPI:
    """unavailable(mode) returns why that mode's client cannot be served now (None = ready). track(+1/-1) counts running requests."""
    if not api_key:
        raise ValueError("an API key is required")
    app = FastAPI(title="K13 OpenClaw gateway", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(_Guard, networks=parse_networks(allow), api_key=api_key)
    client = httpx.AsyncClient(base_url=base_url, trust_env=False,
                               timeout=httpx.Timeout(10, read=1800, write=60, pool=None))

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": m.alias, "object": "model", "owned_by": "k13",
                                            "context_length": m.context} for m in AGENT_MODES.values()]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return _error(400, "The request body must be a JSON object.", "invalid_request_error")
        mode = "code" if body.get("model") == AGENT_MODES["code"].alias else "openclaw"
        why = unavailable(mode)
        if why:
            return _error(503, why, "unavailable")
        body["model"] = AGENT_MODES[mode].alias
        if not thinking:
            kwargs = body.get("chat_template_kwargs")
            body["chat_template_kwargs"] = {**(kwargs if isinstance(kwargs, dict) else {}), "enable_thinking": False}

        track(+1)
        t0, upstream, streaming = time.time(), None, False

        async def release():
            track(-1)
            if upstream is not None:
                await upstream.aclose()   # also stops llama-server if the answer is not finished
            logger.info(f"[openclaw] Request finished after {time.time() - t0:.1f}s")

        async def relay():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            except httpx.HTTPError as e:
                logger.error(f"[openclaw] Stream broke: {type(e).__name__}: {e}")
                yield ("data: " + json.dumps({"error": {"message": "The chat engine stopped while answering.",
                                                        "type": "upstream_error"}}) + "\n\n").encode()

        try:
            req = client.build_request("POST", "/v1/chat/completions", content=json.dumps(body).encode(),
                                       headers={"Content-Type": "application/json"})
            upstream = await _until_disconnect(request, client.send(req, stream=True))
            if upstream is None:
                return Response(status_code=499)   # the client left before the answer started
            kind = upstream.headers.get("content-type", "application/json")
            if kind.startswith("text/event-stream"):
                streaming = True
                return _Relay(relay(), status_code=upstream.status_code, media_type="text/event-stream",
                              headers={"Cache-Control": "no-cache"}, release=release)
            data = await _until_disconnect(request, upstream.aread())
            return Response(data or b"", status_code=upstream.status_code, media_type=kind)
        except httpx.HTTPError as e:
            logger.error(f"[openclaw] llama-server: {type(e).__name__}: {e}")
            return _error(502, f"The chat engine did not answer ({type(e).__name__}).", "upstream_error")
        finally:
            if not streaming:
                await release()

    return app


class Gateway:
    """Runs the app in its own thread, so a problem here (port in use) never stops the main server."""

    def __init__(self, app: FastAPI, host: str, port: int):
        self.host, self.port = host, port
        # proxy_headers off: the client address must be the real one, never X-Forwarded-For
        self.server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning",
                                                    proxy_headers=False, timeout_graceful_shutdown=3))
        self.thread = threading.Thread(target=self._run, daemon=True, name="openclaw-gateway")

    def _run(self):
        try:
            self.server.run()
        except SystemExit:   # uvicorn exits like this when it cannot bind the port
            logger.error(f"[openclaw] Could not listen on {self.host}:{self.port} (already in use?)")

    def start(self):
        self.thread.start()

    def listening(self) -> bool:
        return self.thread.is_alive() and self.server.started

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=5)
