"""The Python engine loop over the C++ Runtime (SPEC section 9, M7, D-037).

`LLMEngine.step()` runs one scheduler step: `Runtime.schedule()`, the M4 paged forward,
sampling and stop checks in Python, then `Runtime.update()`. Requests join and
leave at every step, and preempted requests resume by recompute (M8, D-039).
Equal greedy requests share one computation, which is one request for the Runtime (M17, D-066).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol

import torch

from crowdserve import _runtime
from crowdserve.config import EngineConfig
from crowdserve.decode_graphs import DecodeGraphs, only_decodes
from crowdserve.kernels.paged_attention import triton_available
from crowdserve.model.loader import load_model
from crowdserve.runtime import (
    BLOCK_SIZE,
    SchedulerOutput,
    allocate_kv_cache,
    compute_num_blocks,
    to_model_inputs,
)
from crowdserve.sampling import SamplingParams, is_greedy, sample_batch

if TYPE_CHECKING:
    from crowdserve.model.llama import LlamaModel

logger = logging.getLogger(__name__)


class TokenizerLike(Protocol):
    """What the engine needs from a tokenizer (crowdserve.tokenizer.Tokenizer, or a test stand-in)."""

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
class _Member:
    """One request and how much of its computation it has received."""

    request_id: int
    params: SamplingParams
    max_tokens: int
    cached_tokens: int | None = None
    num_tokens: int = 0
    emitted_text: str = ""


@dataclass
class _Computation:
    """One request of the Runtime. Equal greedy requests are members of the same one."""

    id: int
    prompt_token_ids: list[int]
    share_key: tuple[int, ...] | None
    params: SamplingParams
    generator: torch.Generator
    members: list[_Member]
    token_ids: list[int] = field(default_factory=list)
    text: str = ""
    delivered_tokens: int = 0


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
            from crowdserve.tokenizer import Tokenizer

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

        self._computations: dict[int, _Computation] = {}
        self._computation_of: dict[int, _Computation] = {}
        self._newest_shared: dict[tuple[int, ...], _Computation] = {}
        self._next_request_id = 0
        self._shared_requests = 0
        self._shared_tokens = 0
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

        request_id = self._next_request_id
        member = _Member(request_id, params, max_tokens)
        share_key = (
            tuple(prompt_token_ids)
            if self.config.enable_shared_replies and is_greedy(params)
            else None
        )
        computation = self._join(share_key, member)
        if computation is None:
            computation = self._start(prompt_token_ids, share_key, member)

        self._computation_of[request_id] = computation
        self._next_request_id += 1
        return request_id

    def _join(self, share_key: tuple[int, ...] | None, member: _Member) -> _Computation | None:
        """Make the request a member of a computation in progress that gives the same tokens."""
        computation = self._newest_shared.get(share_key)
        if computation is None or (member.params.stop and computation.token_ids):
            return None
        if not self.runtime.raise_max_new_tokens(computation.id, member.max_tokens):
            return None

        member.cached_tokens = len(computation.prompt_token_ids)
        computation.members.append(member)
        self._shared_requests += 1
        return computation

    def _start(
        self, prompt_token_ids: list[int], share_key: tuple[int, ...] | None, member: _Member
    ) -> _Computation:
        generator = torch.Generator(device=self.device)
        if member.params.seed is None:
            generator.seed()
        else:
            generator.manual_seed(member.params.seed)

        self.runtime.add_request(member.request_id, list(prompt_token_ids), member.max_tokens)
        computation = _Computation(
            id=member.request_id,
            prompt_token_ids=list(prompt_token_ids),
            share_key=share_key,
            params=member.params,
            generator=generator,
            members=[member],
        )
        self._computations[computation.id] = computation
        if share_key is not None:
            self._newest_shared[share_key] = computation
        return computation

    def _forget(self, computation: _Computation) -> None:
        del self._computations[computation.id]
        if self._newest_shared.get(computation.share_key) is computation:
            del self._newest_shared[computation.share_key]

    def _forward(self, scheduled: SchedulerOutput) -> torch.Tensor:
        if self.decode_graphs is not None and only_decodes(scheduled):
            size = self.decode_graphs.load(scheduled)
            return self.decode_graphs.replay(size)[: len(scheduled.request_ids)]

        input_ids, positions, metadata = to_model_inputs(scheduled, self.device, BLOCK_SIZE)
        with torch.no_grad():
            return self.model(input_ids, positions, kv_cache=self.kv_cache, attn_metadata=metadata)

    def step(self) -> list[RequestOutput]:
        """Run one scheduler step and return one output per member of each scheduled computation."""
        scheduled = self.runtime.schedule()
        computation_ids = [int(r) for r in scheduled.request_ids]
        if not computation_ids:
            return []

        logits = self._forward(scheduled)

        computations = [self._computations[computation_id] for computation_id in computation_ids]
        sampled = sample_batch(
            logits,
            [computation.params for computation in computations],
            [computation.generator for computation in computations],
        )
        outputs: list[RequestOutput] = []
        for row, (computation, token_id) in enumerate(zip(computations, sampled, strict=True)):
            first = computation.members[0]
            if first.cached_tokens is None:
                first.cached_tokens = int(scheduled.num_cached_tokens[row])
            outputs += self._advance(computation, token_id)

        finished = [computation for computation in computations if not computation.members]
        self.runtime.update(sampled, [computation.id for computation in finished])
        for computation in finished:
            self._forget(computation)

        return outputs

    def _advance(self, computation: _Computation, token_id: int) -> list[RequestOutput]:
        """Add one sampled token, and give every member what it has not received yet."""
        earlier_text = computation.text
        computation.token_ids.append(token_id)
        if token_id not in self.tokenizer.stop_token_ids or any(
            member.params.ignore_eos for member in computation.members
        ):
            computation.text = self.tokenizer.decode(computation.token_ids)

        outputs = [
            self._deliver(computation, member, earlier_text) for member in computation.members
        ]
        for output in outputs:
            if output.finished:
                del self._computation_of[output.request_id]
        computation.members = [
            member
            for member, output in zip(computation.members, outputs, strict=True)
            if not output.finished
        ]
        return outputs

    def _deliver(
        self, computation: _Computation, member: _Member, earlier_text: str
    ) -> RequestOutput:
        start = member.num_tokens
        end, finish_reason = self._end_of_reply(computation, member)

        if end == len(computation.token_ids):
            text = computation.text
        elif end == len(computation.token_ids) - 1:
            text = earlier_text
        else:
            text = self.tokenizer.decode(computation.token_ids[:end])

        if end > start and member.params.stop:
            cut = min((text.find(s) for s in member.params.stop if s in text), default=-1)
            if cut != -1:
                text, finish_reason = text[:cut], "stop"

        if finish_reason is None:
            text = text.rstrip("\ufffd")
            text = text[: len(text) - _stop_holdback(text, member.params.stop)]
        new_text = text[len(member.emitted_text) :]
        if new_text:
            member.emitted_text = text

        member.num_tokens = end
        first_seen = max(0, end - computation.delivered_tokens)
        self._shared_tokens += end - start - first_seen
        computation.delivered_tokens += first_seen

        return RequestOutput(
            request_id=member.request_id,
            new_token_ids=computation.token_ids[start:end],
            new_text=new_text,
            finished=finish_reason is not None,
            finish_reason=finish_reason,
            prompt_tokens=len(computation.prompt_token_ids),
            completion_tokens=end,
            cached_tokens=member.cached_tokens,
        )

    def _end_of_reply(self, computation: _Computation, member: _Member) -> tuple[int, str | None]:
        """How many tokens of the computation belong to this member, and why it ends there."""
        available = min(len(computation.token_ids), member.max_tokens)
        if not member.params.ignore_eos:
            for position in range(member.num_tokens, available):
                if computation.token_ids[position] in self.tokenizer.stop_token_ids:
                    return position, "stop"
        return available, "length" if available == member.max_tokens else None

    def abort(self, request_id: int) -> None:
        computation = self._computation_of.pop(request_id, None)
        if computation is None:
            return
        computation.members = [m for m in computation.members if m.request_id != request_id]
        if not computation.members:
            self.runtime.abort(computation.id)
            self._forget(computation)

    def stats(self) -> dict:
        return self.runtime.stats() | {
            "shared_requests": self._shared_requests,
            "shared_tokens": self._shared_tokens,
        }

    def has_unfinished_requests(self) -> bool:
        return bool(self._computation_of)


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
