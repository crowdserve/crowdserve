from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass

from crowdserve.engine import LLMEngine, RequestOutput
from crowdserve.sampling import SamplingParams

logger = logging.getLogger(__name__)

OutputCallback = Callable[[RequestOutput | Exception], None]


class RequestHandle:
    def __init__(self, commands: queue.Queue) -> None:
        self._commands = commands
        self._request_id: int | None = None

    def abort(self) -> None:
        self._commands.put(_Abort(self))


@dataclass
class _Submit:
    handle: RequestHandle
    prompt_token_ids: list[int]
    params: SamplingParams
    on_output: OutputCallback


@dataclass
class _Abort:
    handle: RequestHandle


class _Stop:
    pass


class EngineThread:
    def __init__(self, engine: LLMEngine) -> None:
        self._engine = engine
        self._commands: queue.Queue = queue.Queue()
        self._callbacks: dict[int, OutputCallback] = {}
        self._stats: dict = {}
        self._lock = threading.Lock()
        self._accepting = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("Engine thread was already started")
            self._stats = self._engine.stats()
            self._thread = threading.Thread(target=self._run, name="crowdserve-engine", daemon=True)
            self._accepting = True
            self._thread.start()

    def submit(
        self, prompt_token_ids: list[int], params: SamplingParams, on_output: OutputCallback
    ) -> RequestHandle:
        handle = RequestHandle(self._commands)
        with self._lock:
            if not self._accepting:
                raise RuntimeError("Engine thread is not running")
            self._commands.put(_Submit(handle, list(prompt_token_ids), params, on_output))
        return handle

    def is_running(self) -> bool:
        return self._accepting

    def stats(self) -> dict:
        return dict(self._stats)

    def stop(self) -> None:
        with self._lock:
            if self._accepting:
                self._accepting = False
                self._commands.put(_Stop())
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def _run(self) -> None:
        error: Exception = RuntimeError("Engine thread stopped")
        try:
            while self._drain_commands():
                if self._engine.has_unfinished_requests():
                    self._deliver(self._engine.step())
                self._stats = self._engine.stats()
            for request_id in self._callbacks:
                self._engine.abort(request_id)
            self._stats = self._engine.stats()
        except Exception as exc:
            logger.exception("Engine thread failed")
            error = exc
        self._shut_down(error)

    def _drain_commands(self) -> bool:
        block = not self._engine.has_unfinished_requests()
        while True:
            try:
                command = self._commands.get(block=block)
            except queue.Empty:
                return True
            block = False
            if isinstance(command, _Stop):
                return False
            if isinstance(command, _Abort):
                self._abort(command.handle)
            else:
                self._add(command)

    def _add(self, command: _Submit) -> None:
        try:
            request_id = self._engine.add_request(command.prompt_token_ids, command.params)
        except (ValueError, TypeError, RuntimeError) as exc:
            self._call(command.on_output, exc)
            return
        command.handle._request_id = request_id
        self._callbacks[request_id] = command.on_output

    def _abort(self, handle: RequestHandle) -> None:
        if self._callbacks.pop(handle._request_id, None) is not None:
            self._engine.abort(handle._request_id)

    def _deliver(self, outputs: list[RequestOutput]) -> None:
        for output in outputs:
            on_output = self._callbacks.get(output.request_id)
            if on_output is None:
                continue
            if output.finished:
                del self._callbacks[output.request_id]
            if not self._call(on_output, output) and not output.finished:
                del self._callbacks[output.request_id]
                self._engine.abort(output.request_id)

    def _call(self, on_output: OutputCallback, result: RequestOutput | Exception) -> bool:
        try:
            on_output(result)
        except Exception:
            logger.exception("Request callback failed")
            return False
        return True

    def _shut_down(self, error: Exception) -> None:
        with self._lock:
            self._accepting = False
        callbacks = list(self._callbacks.values())
        self._callbacks.clear()
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                break
            if isinstance(command, _Submit):
                callbacks.append(command.on_output)
        for on_output in callbacks:
            self._call(on_output, error)
