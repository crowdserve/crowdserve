from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import math
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from crowdserve.config import EngineConfig
from crowdserve.engine import LLMEngine, RequestOutput
from crowdserve.engine_thread import EngineThread, RequestHandle
from crowdserve.model.hub import find_model
from crowdserve.sampling import SamplingParams, recommended_sampling

logger = logging.getLogger(__name__)

PROG = "python -m crowdserve.server"
SHUTDOWN_TIMEOUT_SECONDS = 5
CPU_REQUESTS = 2
ROLES = ("system", "user", "assistant")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def body(self) -> dict:
        kind = "invalid_request_error" if self.status == 400 else "server_error"
        return {"error": {"message": self.message, "type": kind, "code": self.code}}


@dataclass
class ApiRequest:
    chat: bool
    model: str
    prompt: str
    messages: list[dict]
    params: SamplingParams
    stream: bool
    include_usage: bool


class _Disconnected:
    pass


class _Outbox:
    """Carries results to the event loop, with one wake-up for all that are waiting."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._lock = threading.Lock()
        self._items: list[tuple[asyncio.Queue, RequestOutput | Exception]] = []

    def put(self, results: asyncio.Queue, result: RequestOutput | Exception) -> None:
        with self._lock:
            self._items.append((results, result))
            if len(self._items) > 1:
                return
        self._loop.call_soon_threadsafe(self._deliver)

    def _deliver(self) -> None:
        with self._lock:
            items, self._items = self._items, []
        for results, result in items:
            results.put_nowait(result)


class ServerState:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.tokenizer = None
        self.defaults = SamplingParams()
        self.engine_thread: EngineThread | None = None
        self.outbox: _Outbox | None = None
        self.load_failed = False
        self.on_load_failed: Callable[[], None] = lambda: None
        self._closing = False
        self._lock = threading.Lock()

    def load(self, load_engine: Callable, load_tokenizer: Callable) -> None:
        try:
            tokenizer = load_tokenizer(self.config)
            defaults = recommended_sampling(self.config.model_path)
            engine_thread = EngineThread(load_engine(self.config))
            with self._lock:
                if self._closing:
                    return
                engine_thread.start()
                self.tokenizer = tokenizer
                self.defaults = defaults
                self.engine_thread = engine_thread
        except Exception:
            logger.exception("Loading the engine failed")
            self.load_failed = True
            self.on_load_failed()

    def close(self) -> None:
        with self._lock:
            self._closing = True
        if self.engine_thread is not None:
            self.engine_thread.stop()

    def ready_thread(self) -> EngineThread:
        if self.engine_thread is None:
            raise ApiError(503, "engine_loading", "The engine is still loading")
        if not self.engine_thread.is_running():
            raise ApiError(503, "engine_failed", "The engine has stopped")
        return self.engine_thread


def _load_default_tokenizer(config: EngineConfig):
    from crowdserve.tokenizer import Tokenizer

    return Tokenizer(config.model_path)


def create_app(
    config: EngineConfig,
    load_engine: Callable[[EngineConfig], LLMEngine] = LLMEngine,
    load_tokenizer: Callable = _load_default_tokenizer,
) -> FastAPI:
    state = ServerState(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state.outbox = _Outbox(asyncio.get_running_loop())
        threading.Thread(
            target=state.load,
            args=(load_engine, load_tokenizer),
            name="crowdserve-load",
            daemon=True,
        ).start()
        yield
        await asyncio.to_thread(state.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.server = state

    @app.exception_handler(ApiError)
    async def on_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status)

    @app.exception_handler(Exception)
    async def on_error(request: Request, exc: Exception) -> JSONResponse:
        error = ApiError(500, "internal_error", "Internal server error")
        return JSONResponse(error.body(), status_code=error.status)

    @app.get("/health")
    async def health() -> dict:
        state.ready_thread()
        return {"status": "ok"}

    @app.get("/stats")
    async def stats() -> dict:
        return state.ready_thread().stats()

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await _generate(state, request, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _generate(state, request, chat=True)

    return app


async def _generate(state: ServerState, request: Request, chat: bool) -> Response:
    engine_thread = state.ready_thread()
    api_request = _parse_request(await request.body(), chat, state.config, state.defaults)
    prompt_token_ids = _encode(state, api_request)

    results: asyncio.Queue = asyncio.Queue()
    on_output = partial(state.outbox.put, results)

    try:
        handle = engine_thread.submit(prompt_token_ids, api_request.params, on_output)
    except RuntimeError as exc:
        raise ApiError(503, "engine_failed", "The engine has stopped") from exc

    watcher = asyncio.create_task(_watch_disconnect(request, handle, results))
    streaming = False
    try:
        first = await results.get()
        if isinstance(first, _Disconnected):
            return Response(status_code=499)
        if isinstance(first, ValueError):
            raise ApiError(400, "context_length_exceeded", str(first))
        if isinstance(first, Exception):
            raise ApiError(503, "engine_failed", "The engine has stopped") from first

        reply = _Reply(api_request, first.request_id)
        if api_request.stream:
            streaming = True
            return StreamingResponse(
                _stream(reply, first, results, handle, watcher),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        return await _collect(reply, first, results)
    finally:
        if not streaming:
            watcher.cancel()
            handle.abort()


async def _watch_disconnect(
    request: Request, handle: RequestHandle, results: asyncio.Queue
) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
    handle.abort()
    results.put_nowait(_Disconnected())


async def _collect(reply: _Reply, first: RequestOutput, results: asyncio.Queue) -> Response:
    text = ""
    result = first
    while True:
        text += result.new_text
        if result.finished:
            return JSONResponse(reply.full(text, result))
        result = await results.get()
        if isinstance(result, _Disconnected):
            return Response(status_code=499)
        if isinstance(result, Exception):
            raise ApiError(503, "engine_failed", "The engine has stopped") from result


async def _stream(
    reply: _Reply,
    first: RequestOutput,
    results: asyncio.Queue,
    handle: RequestHandle,
    watcher: asyncio.Task,
) -> AsyncIterator[str]:
    try:
        if reply.request.chat:
            yield _event(reply.chunk({"role": "assistant", "content": ""}, None))
        waiting = [first]
        while True:
            outputs = [result for result in waiting if isinstance(result, RequestOutput)]
            text = "".join(output.new_text for output in outputs)
            if text:
                yield _event(reply.text_chunk(text))
            if outputs and outputs[-1].finished:
                break
            if any(isinstance(result, Exception) for result in waiting):
                yield _event(ApiError(503, "engine_failed", "The engine has stopped").body())
                return
            waiting = [await results.get()]
            while not results.empty():
                waiting.append(results.get_nowait())
            if any(isinstance(result, _Disconnected) for result in waiting):
                return
        yield _event(reply.final_chunk(outputs[-1].finish_reason))
        if reply.request.include_usage:
            yield _event(reply.usage_chunk(outputs[-1]))
        yield "data: [DONE]\n\n"
    finally:
        watcher.cancel()
        handle.abort()


def _event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class _Reply:
    def __init__(self, request: ApiRequest, request_id: int) -> None:
        self.request = request
        self._id = f"{'chatcmpl' if request.chat else 'cmpl'}-{request_id}"
        self._created = int(time.time())

    def _envelope(self, kind: str, choices: list[dict]) -> dict:
        return {
            "id": self._id,
            "object": kind,
            "created": self._created,
            "model": self.request.model,
            "choices": choices,
        }

    def full(self, text: str, last: RequestOutput) -> dict:
        choice: dict = {"index": 0}
        if self.request.chat:
            choice["message"] = {"role": "assistant", "content": text}
        else:
            choice["text"] = text
        choice |= {"logprobs": None, "finish_reason": last.finish_reason}
        kind = "chat.completion" if self.request.chat else "text_completion"
        return self._envelope(kind, [choice]) | {"usage": _usage(last)}

    def _stream_envelope(self, choices: list[dict]) -> dict:
        kind = "chat.completion.chunk" if self.request.chat else "text_completion"
        payload = self._envelope(kind, choices)
        if self.request.include_usage:
            payload["usage"] = None
        return payload

    def chunk(self, content: dict | str, finish_reason: str | None) -> dict:
        key = "delta" if self.request.chat else "text"
        choice = {"index": 0, key: content, "logprobs": None, "finish_reason": finish_reason}
        return self._stream_envelope([choice])

    def text_chunk(self, text: str) -> dict:
        return self.chunk({"content": text} if self.request.chat else text, None)

    def final_chunk(self, finish_reason: str | None) -> dict:
        return self.chunk({} if self.request.chat else "", finish_reason)

    def usage_chunk(self, last: RequestOutput) -> dict:
        return self._stream_envelope([]) | {"usage": _usage(last)}


def _usage(last: RequestOutput) -> dict:
    return {
        "prompt_tokens": last.prompt_tokens,
        "completion_tokens": last.completion_tokens,
        "total_tokens": last.prompt_tokens + last.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": last.cached_tokens},
    }


def _encode(state: ServerState, request: ApiRequest) -> list[int]:
    if request.chat:
        prompt_token_ids = state.tokenizer.apply_chat(request.messages)
    else:
        prompt_token_ids = state.tokenizer.encode(request.prompt)

    if not prompt_token_ids:
        raise _invalid("The prompt has no tokens")
    limit = state.config.max_model_len
    if len(prompt_token_ids) >= limit:
        raise ApiError(
            400,
            "context_length_exceeded",
            f"The prompt has {len(prompt_token_ids)} tokens; the limit is {limit - 1}",
        )
    return prompt_token_ids


def _invalid(message: str) -> ApiError:
    return ApiError(400, "invalid_value", message)


def _unsupported(message: str) -> ApiError:
    return ApiError(400, "unsupported_parameter", message)


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


def _parse_request(
    raw: bytes, chat: bool, config: EngineConfig, defaults: SamplingParams
) -> ApiRequest:
    try:
        body = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ApiError(400, "invalid_json", "The request body is not valid JSON") from exc
    if not isinstance(body, dict):
        raise ApiError(400, "invalid_json", "The request body must be a JSON object")

    body = {key: value for key, value in body.items() if value is not None}

    if body.get("n", 1) != 1 or isinstance(body.get("n"), bool):
        raise _unsupported("n must be 1")
    if body.get("logprobs", False) is not False:
        raise _unsupported("logprobs is not supported")
    if body.get("tools", []) != []:
        raise _unsupported("tools is not supported")

    stream_options = body.get("stream_options", {})
    if not isinstance(stream_options, dict):
        raise _invalid("stream_options must be an object")
    stream_options = {key: value for key, value in stream_options.items() if value is not None}

    max_tokens = _integer(body, "max_tokens", defaults.max_tokens, minimum=1)
    if chat:
        max_tokens = _integer(body, "max_completion_tokens", max_tokens, minimum=1)

    return ApiRequest(
        chat=chat,
        model=_string(body.get("model", config.model_id), "model"),
        prompt="" if chat else _prompt(body),
        messages=_messages(body) if chat else [],
        params=SamplingParams(
            temperature=_number(body, "temperature", defaults.temperature, 0.0, math.inf),
            top_p=_top_p(body, defaults.top_p),
            top_k=_integer(body, "top_k", defaults.top_k, minimum=-1),
            max_tokens=max_tokens,
            stop=_stop(body),
            seed=_seed(body),
            ignore_eos=_boolean(body, "ignore_eos"),
        ),
        stream=_boolean(body, "stream"),
        include_usage=_boolean(stream_options, "include_usage"),
    )


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise _invalid(f"{name} must be a non-empty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _invalid(f"{name} is not valid Unicode text") from exc
    return value


def _boolean(body: dict, name: str) -> bool:
    value = body.get(name, False)
    if not isinstance(value, bool):
        raise _invalid(f"{name} must be a boolean")
    return value


def _integer(body: dict, name: str, default: int, minimum: int) -> int:
    value = body.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise _invalid(f"{name} must be an integer >= {minimum}")
    return value


def _number(body: dict, name: str, default: float, low: float, high: float) -> float:
    value = body.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _invalid(f"{name} must be a number")
    try:
        value = float(value)
    except OverflowError:
        value = math.inf
    if not math.isfinite(value) or not low <= value <= high:
        raise _invalid(f"{name} is out of range")
    return value


def _top_p(body: dict, default: float) -> float:
    value = _number(body, "top_p", default, 0.0, 1.0)
    if value == 0:
        raise _invalid("top_p is out of range")
    return value


def _seed(body: dict) -> int | None:
    if "seed" not in body:
        return None
    value = _integer(body, "seed", 0, minimum=-(2**63))
    if value >= 2**63:
        raise _invalid("seed must fit in a signed 64-bit integer")
    return value


def _stop(body: dict) -> list[str]:
    value = body.get("stop", [])
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or len(values) > 4:
        raise _invalid("stop must be a string or a list of at most 4 strings")
    return [_string(item, "stop") for item in values]


def _prompt(body: dict) -> str:
    if "prompt" not in body:
        raise ApiError(400, "missing_field", "prompt is required")
    if isinstance(body["prompt"], list):
        raise _unsupported("prompt must be a single string")
    return _string(body["prompt"], "prompt")


def _messages(body: dict) -> list[dict]:
    if "messages" not in body:
        raise ApiError(400, "missing_field", "messages is required")
    messages = body["messages"]
    if not isinstance(messages, list) or not messages:
        raise _invalid("messages must be a non-empty list")

    parsed = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            raise _invalid(f"Each message needs a role: {', '.join(ROLES)}")
        content = message.get("content")
        if content != "":
            content = _string(content, "content")
        parsed.append({"role": message["role"], "content": content})
    return parsed


def parse_args(argv: list[str] | None = None, prog: str = PROG) -> tuple[EngineConfig, str, int]:
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument(
        "--model",
        default=EngineConfig.model_id,
        help="a folder, or a name on the Hugging Face hub (default: %(default)s)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--num-blocks", type=int)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=4096)
    parser.add_argument("--no-prefix-caching", action="store_true")
    parser.add_argument("--reply-caching", action="store_true")
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument("--shared-replies", action="store_true")
    args = parser.parse_args(argv)
    if args.device == "cpu" and args.num_blocks is None:
        args.num_blocks = CPU_REQUESTS * math.ceil(args.max_model_len / EngineConfig.block_size)

    try:
        config = EngineConfig(
            model_path=args.model,
            device=args.device,
            gpu_memory_fraction=args.gpu_memory_fraction,
            max_model_len=args.max_model_len,
            num_blocks=args.num_blocks,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            enable_prefix_caching=not args.no_prefix_caching,
            enable_reply_caching=args.reply_caching,
            enable_cuda_graphs=not args.no_cuda_graphs,
            enable_shared_replies=args.shared_replies,
        )
    except ValueError as exc:
        parser.error(str(exc))
    return config, args.host, args.port


def main(argv: list[str] | None = None, prog: str = PROG) -> int:
    config, host, port = parse_args(argv, prog)
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        if config.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("no CUDA GPU was found; --device cpu runs without one, but slowly")
        folder, name = find_model(config.model_path)
    except ValueError as exc:
        print(f"{prog}: error: {exc}", file=sys.stderr)
        return 2
    config = replace(config, model_path=folder, model_id=name)

    app = create_app(config)
    server = uvicorn.Server(
        uvicorn.Config(
            app, host=host, port=port, timeout_graceful_shutdown=SHUTDOWN_TIMEOUT_SECONDS
        )
    )

    def stop_server() -> None:
        server.should_exit = True

    app.state.server.on_load_failed = stop_server
    with contextlib.suppress(KeyboardInterrupt):
        server.run()
    return 1 if app.state.server.load_failed else 0


if __name__ == "__main__":
    sys.exit(main())
