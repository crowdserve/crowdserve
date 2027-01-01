from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from dataclasses import dataclass

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from crowdserve.router.policy import MAX_TREE_CHARS, Choice, Replica, Router

logger = logging.getLogger(__name__)

POLL_INTERVAL_SECONDS = 1.0
HEALTH_INTERVAL_SECONDS = 2.0
CHECK_TIMEOUT_SECONDS = 1.0
CONNECT_TIMEOUT_SECONDS = 2.0
IDLE_CONNECTION_SECONDS = 2.0
MAX_ATTEMPTS = 2
UNAVAILABLE = (502, 503)

HOP_BY_HOP_HEADERS = {
    b"connection",
    b"keep-alive",
    b"proxy-authenticate",
    b"proxy-authorization",
    b"proxy-connection",
    b"te",
    b"trailer",
    b"transfer-encoding",
    b"upgrade",
}


class _ClientGone(Exception):
    pass


@dataclass
class _Upstream:
    response: httpx.Response
    first: bytes
    rest: AsyncIterator[bytes] | None


def match_text(path: str, body: bytes) -> str:
    try:
        fields = json.loads(body)
        if path.endswith("/chat/completions"):
            parts = []
            for message in fields["messages"]:
                role, content = message["role"], message["content"]
                if not isinstance(role, str) or not isinstance(content, str):
                    return ""
                parts.append(f"{role}: {content}\n")
            return "".join(parts)
        prompt = fields["prompt"]
        return prompt if isinstance(prompt, str) else ""
    except (ValueError, KeyError, TypeError, RecursionError):
        return ""


def create_app(
    replica_urls: list[str],
    policy: str = "prefix-aware",
    max_tree_chars: int = MAX_TREE_CHARS,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    health_interval: float = HEALTH_INTERVAL_SECONDS,
) -> FastAPI:
    replicas = [Replica(i, url, max_tree_chars) for i, url in enumerate(replica_urls)]
    router = Router(replicas, policy)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        limits = httpx.Limits(
            max_connections=None,
            max_keepalive_connections=None,
            keepalive_expiry=IDLE_CONNECTION_SECONDS,
        )
        async with httpx.AsyncClient(limits=limits, trust_env=False) as client:
            app.state.client = client
            tasks = [
                asyncio.create_task(task)
                for replica in replicas
                for task in (
                    _watch_health(client, replica, health_interval),
                    _poll_load(client, replica, poll_interval),
                )
            ]
            try:
                yield
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.router = router

    @app.get("/health")
    async def health() -> Response:
        if any(replica.healthy for replica in replicas):
            return JSONResponse({"status": "ok"})
        return _error(503, "no_healthy_replica", "No replica is healthy")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await _forward(request, router, app.state.client)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _forward(request, router, app.state.client)

    return app


async def _watch_health(client: httpx.AsyncClient, replica: Replica, interval: float) -> None:
    while True:
        try:
            response = await client.get(f"{replica.url}/health", timeout=CHECK_TIMEOUT_SECONDS)
            passed = response.status_code == 200
        except httpx.HTTPError:
            passed = False
        if passed:
            replica.check_passed()
        else:
            _check_failed(replica)
        await asyncio.sleep(interval)


async def _poll_load(client: httpx.AsyncClient, replica: Replica, interval: float) -> None:
    while True:
        in_flight = replica.in_flight
        try:
            response = await client.get(f"{replica.url}/stats", timeout=CHECK_TIMEOUT_SECONDS)
            stats = response.json()
            load = int(stats["num_waiting"]) + int(stats["num_running"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass
        else:
            replica.poll_finished(load, in_flight)
        await asyncio.sleep(interval)


def _check_failed(replica: Replica) -> None:
    was_healthy = replica.healthy
    replica.check_failed()
    if was_healthy and not replica.healthy:
        logger.warning("Replica %d (%s) is unhealthy", replica.index, replica.url)


def _error_body(code: str, message: str) -> dict:
    return {"error": {"message": message, "type": "server_error", "code": code}}


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(_error_body(code, message), status_code=status)


async def _forward(request: Request, router: Router, client: httpx.AsyncClient) -> Response:
    body = await request.body()
    text = match_text(request.url.path, body)
    gone = asyncio.create_task(_client_gone(request))
    tried: list[Replica] = []
    refusal: Response | None = None
    streaming = False

    try:
        while len(tried) < MAX_ATTEMPTS:
            choice = router.start(text, exclude=tried)
            if choice is None:
                break
            route = "retry" if tried else choice.route
            tried.append(choice.replica)
            keep_open = False
            try:
                upstream = await _until_gone(_open(client, choice.replica, request, body), gone)
                response = _reply(upstream, choice, route)
                if upstream.response.status_code in UNAVAILABLE:
                    refusal = response
                    if upstream.rest is not None:
                        await _close(upstream.response)
                    continue
                if upstream.rest is None:
                    return response
                keep_open = streaming = True
                response.body_iterator = _stream(router, choice, upstream, gone)
                return response
            except httpx.TransportError as exc:
                logger.warning("Replica %d failed: %r", choice.replica.index, exc)
                _check_failed(choice.replica)
            finally:
                if not keep_open:
                    router.finish(choice)
    except _ClientGone:
        return Response(status_code=499)
    finally:
        if not streaming:
            gone.cancel()

    if refusal is not None:
        return refusal
    if tried:
        return _error(502, "replica_failed", "The replica failed before it answered")
    return _error(503, "no_healthy_replica", "No replica is healthy")


async def _client_gone(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _until_gone(work: Awaitable, gone: asyncio.Task):
    task = asyncio.ensure_future(work)
    try:
        await asyncio.wait({task, gone}, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        raise _ClientGone
    finally:
        if not task.done():
            task.cancel()
            with (
                anyio.CancelScope(shield=True),
                contextlib.suppress(asyncio.CancelledError, Exception),
            ):
                await task


async def _open(
    client: httpx.AsyncClient, replica: Replica, request: Request, body: bytes
) -> _Upstream:
    query = f"?{request.url.query}" if request.url.query else ""
    timeout = httpx.Timeout(None, connect=CONNECT_TIMEOUT_SECONDS)
    response = await client.send(
        httpx.Request(
            request.method,
            f"{replica.url}{request.url.path}{query}",
            headers=_end_to_end(request.headers.raw, skip={b"host"}),
            content=body,
            extensions={"timeout": timeout.as_dict()},
        ),
        stream=True,
    )
    try:
        chunks = response.aiter_raw()
        if response.headers.get("content-type", "").startswith("text/event-stream"):
            return _Upstream(response, await anext(chunks, b""), chunks)
        content = b"".join([chunk async for chunk in chunks])
    except BaseException:
        await _close(response)
        raise
    await _close(response)
    return _Upstream(response, content, None)


async def _close(response: httpx.Response) -> None:
    with anyio.CancelScope(shield=True):
        await response.aclose()


def _end_to_end(
    headers: list[tuple[bytes, bytes]], skip: set[bytes] = frozenset()
) -> list[tuple[bytes, bytes]]:
    named = {
        name.strip().lower()
        for key, value in headers
        if key.lower() == b"connection"
        for name in value.split(b",")
    }
    dropped = HOP_BY_HOP_HEADERS | named | {b"content-length"} | skip
    return [(key, value) for key, value in headers if key.lower() not in dropped]


def _reply(upstream: _Upstream, choice: Choice, route: str) -> Response:
    headers = _end_to_end(upstream.response.headers.raw)
    headers += [
        (b"x-crowdserve-replica", str(choice.replica.index).encode()),
        (b"x-crowdserve-route", route.encode()),
        (b"x-crowdserve-match", f"{choice.matched}/{choice.length}".encode()),
    ]
    status = upstream.response.status_code
    if upstream.rest is None:
        response = Response(upstream.first, status)
        headers.append((b"content-length", str(len(upstream.first)).encode()))
    else:
        response = StreamingResponse(iter(()), status)
    response.raw_headers = headers
    return response


async def _stream(
    router: Router, choice: Choice, upstream: _Upstream, gone: asyncio.Task
) -> AsyncIterator[bytes]:
    try:
        yield upstream.first
        while True:
            try:
                chunk = await _until_gone(anext(upstream.rest, None), gone)
            except httpx.TransportError as exc:
                logger.warning("Replica %d failed: %r", choice.replica.index, exc)
                _check_failed(choice.replica)
                error = _error_body("replica_failed", "The replica failed while it answered")
                yield f"\n\ndata: {json.dumps(error)}\n\n".encode()
                return
            except _ClientGone:
                return
            if chunk is None:
                return
            yield chunk
    finally:
        router.finish(choice)
        gone.cancel()
        await _close(upstream.response)
