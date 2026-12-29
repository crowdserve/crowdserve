"""The Python engine loop over the C++ Runtime (SPEC section 9, M7, D-037).

`LLMEngine.step()` runs one scheduler step: `Runtime.schedule()`, the M4 paged forward,
sampling and stop checks in Python, then `Runtime.update()`. Requests join and
leave at every step, and preempted requests resume by recompute (M8, D-039).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol

import torch

from servellm import _runtime
from servellm.config import EngineConfig
from servellm.decode_graphs import DecodeGraphs, only_decodes
from servellm.kernels.paged_attention import triton_available
from servellm.model.loader import load_model
from servellm.runtime import (
    BLOCK_SIZE,
    SchedulerOutput,
    allocate_kv_cache,
    compute_num_blocks,
    to_model_inputs,
)
from servellm.sampling import SamplingParams, sample_batch

if TYPE_CHECKING:
    from servellm.model.llama import LlamaModel

logger = logging.getLogger(__name__)


class TokenizerLike(Protocol):
    """What the engine needs from a tokenizer (servellm.tokenizer.Tokenizer, or a test stand-in)."""

    stop_token_ids: set[int]

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...


@dataclass
class RequestOutput:
    """What one step produced for one request (SPEC section 9)."""

    request_id: int
    new_token_ids: list[int]
    new_text: str
    finished: bool
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int


@dataclass
class _RequestState:
    prompt_token_ids: list[int]
    params: SamplingParams
    max_tokens: int
    generator: torch.Generator
    output_token_ids: list[int] = field(default_factory=list)
    text: str = ""
    emitted_text: str = ""
    cached_tokens: int | None = None


class LLMEngine:
    """One engine: model, paged KV cache and C++ Runtime, driven one step at a time."""

    def __init__(
        self,
        config: EngineConfig,
        *,
        model: LlamaModel | None = None,
        tokenizer: TokenizerLike | None = None,
    ) -> None:
        self.config = config
        self.model = model if model is not None else load_model(config)
        self.model.eval()

        if tokenizer is None:
            from servellm.tokenizer import Tokenizer

            tokenizer = Tokenizer(config.model_path)
        self.tokenizer = tokenizer

        parameter = next(self.model.parameters())
        self.device = parameter.device
        if self.device.type == "cuda" and not triton_available():
            logger.warning("Triton is not installed: decoding uses the slower reference attention")
        self.num_blocks = compute_num_blocks(self.model, config)
        self.kv_cache = allocate_kv_cache(
            _kv_layout(self.model), self.num_blocks + 1, BLOCK_SIZE, self.device, parameter.dtype
        )

        namespace_hash = _runtime.PrefixCache.namespace_hash(
            config.model_id, config.revision, config.dtype, config.block_size
        )
        self.runtime = _runtime.Runtime(
            num_blocks=self.num_blocks,
            block_size=config.block_size,
            max_model_len=config.max_model_len,
            max_num_batched_tokens=config.max_num_batched_tokens,
            max_num_seqs=config.max_num_seqs,
            namespace_hash=namespace_hash,
            enable_prefix_caching=config.enable_prefix_caching,
            enable_reply_caching=config.enable_reply_caching,
        )

        self._requests: dict[int, _RequestState] = {}
        self._next_request_id = 0
        self.decode_graphs = self._record_decode_graphs()

    def _record_decode_graphs(self) -> DecodeGraphs | None:
        wanted = self.config.enable_cuda_graphs
        if not wanted or self.device.type != "cuda" or not triton_available():
            return None
        graphs = DecodeGraphs(self.model, self.kv_cache, self.config)
        logger.info(
            "Recorded %d decode graphs in %.1f s, using %.0f MB",
            len(graphs.sizes),
            graphs.recording_seconds,
            graphs.memory_bytes / 1e6,
        )
        return graphs

    def add_request(self, prompt_token_ids: list[int], params: SamplingParams) -> int:
        """Queue a request; returns its id (increasing from 0)."""
        if params.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        _validate_sampling(params)
        if len(prompt_token_ids) >= self.config.max_model_len:
            raise ValueError("Prompt leaves no room for output within max_model_len")

        max_tokens = min(params.max_tokens, self.config.max_model_len - len(prompt_token_ids))

        generator = torch.Generator(device=self.device)
        if params.seed is None:
            generator.seed()
        else:
            generator.manual_seed(params.seed)

        request_id = self._next_request_id
        self.runtime.add_request(request_id, list(prompt_token_ids), max_tokens)
        self._next_request_id += 1
        self._requests[request_id] = _RequestState(
            list(prompt_token_ids), params, max_tokens, generator
        )
        return request_id

    def _forward(self, scheduled: SchedulerOutput) -> torch.Tensor:
        if self.decode_graphs is not None and only_decodes(scheduled):
            size = self.decode_graphs.load(scheduled)
            return self.decode_graphs.replay(size)[: len(scheduled.request_ids)]

        input_ids, positions, metadata = to_model_inputs(scheduled, self.device, BLOCK_SIZE)
        with torch.no_grad():
            return self.model(input_ids, positions, kv_cache=self.kv_cache, attn_metadata=metadata)

    def step(self) -> list[RequestOutput]:
        """Run one scheduler step and return one output per scheduled request."""
        scheduled = self.runtime.schedule()
        request_ids = [int(r) for r in scheduled.request_ids]
        if not request_ids:
            return []

        logits = self._forward(scheduled)

        states = [self._requests[request_id] for request_id in request_ids]
        sampled = sample_batch(
            logits, [state.params for state in states], [state.generator for state in states]
        )
        finished: list[int] = []
        outputs: list[RequestOutput] = []

        for row, (request_id, state, token_id) in enumerate(
            zip(request_ids, states, sampled, strict=True)
        ):
            if state.cached_tokens is None:
                state.cached_tokens = int(scheduled.num_cached_tokens[row])
            finish_reason = self._advance(state, token_id)
            hidden = self._is_stop_token(state, token_id)
            if finish_reason is not None:
                finished.append(request_id)

            ready = state.text
            if finish_reason is None:
                ready = ready.rstrip("\ufffd")
                ready = ready[: len(ready) - _stop_holdback(ready, state.params.stop)]
            new_text = ready[len(state.emitted_text) :]
            if new_text:
                state.emitted_text = ready
            outputs.append(
                RequestOutput(
                    request_id=request_id,
                    new_token_ids=[] if hidden else [token_id],
                    new_text=new_text,
                    finished=finish_reason is not None,
                    finish_reason=finish_reason,
                    prompt_tokens=len(state.prompt_token_ids),
                    completion_tokens=len(state.output_token_ids),
                    cached_tokens=state.cached_tokens,
                )
            )

        self.runtime.update(sampled, finished)

        for request_id in finished:
            del self._requests[request_id]

        return outputs

    def _is_stop_token(self, state: _RequestState, token_id: int) -> bool:
        return not state.params.ignore_eos and token_id in self.tokenizer.stop_token_ids

    def _advance(self, state: _RequestState, token_id: int) -> str | None:
        """Apply one sampled token; return the finish reason, or None if the request goes on."""
        if self._is_stop_token(state, token_id):
            return "stop"

        state.output_token_ids.append(token_id)
        text = self.tokenizer.decode(state.output_token_ids)

        if state.params.stop:
            cut = min((text.find(s) for s in state.params.stop if s in text), default=-1)
            if cut != -1:
                state.text = text[:cut]
                return "stop"

        state.text = text
        if len(state.output_token_ids) >= state.max_tokens:
            return "length"
        return None

    def abort(self, request_id: int) -> None:
        self.runtime.abort(request_id)
        self._requests.pop(request_id, None)

    def stats(self) -> dict:
        return self.runtime.stats()

    def has_unfinished_requests(self) -> bool:
        return bool(self._requests)


def generate(engine: LLMEngine, prompts: list[str], params: SamplingParams) -> list[str]:
    """Synchronous helper for tests and examples (SPEC section 9): texts in prompt order."""
    request_ids = [
        engine.add_request(engine.tokenizer.encode(prompt), params) for prompt in prompts
    ]
    texts = {request_id: "" for request_id in request_ids}
    pending = set(request_ids)
    while pending:
        outputs = engine.step()
        if not outputs:
            raise RuntimeError("Engine has unfinished requests but scheduled nothing")
        for output in outputs:
            if output.request_id in texts:
                texts[output.request_id] += output.new_text
                if output.finished:
                    pending.discard(output.request_id)
    return [texts[request_id] for request_id in request_ids]


def _validate_sampling(params: SamplingParams) -> None:
    if not math.isfinite(params.temperature) or params.temperature < 0:
        raise ValueError("temperature must be a finite number >= 0")
    if not 0 < params.top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if params.top_k < -1:
        raise ValueError("top_k must be >= -1")
    if len(params.stop) > 4 or "" in params.stop:
        raise ValueError("stop must hold at most 4 non-empty strings")
    if params.seed is not None and not -(2**63) <= params.seed < 2**63:
        raise ValueError("seed must fit in a signed 64-bit integer")


def _stop_holdback(text: str, stop: list[str]) -> int:
    """Length of the longest tail of `text` that is a proper prefix of some stop string."""
    longest = 0
    for stop_string in stop:
        for length in range(min(len(stop_string) - 1, len(text)), longest, -1):
            if text.endswith(stop_string[:length]):
                longest = length
                break
    return longest


def _kv_layout(model: LlamaModel) -> SimpleNamespace:
    """The sizes allocate_kv_cache needs, read from the loaded model."""
    attention = model.model.layers[0].self_attn
    return SimpleNamespace(
        num_hidden_layers=len(model.model.layers),
        num_key_value_heads=attention.num_kv_heads,
        head_dim=attention.head_dim,
    )
