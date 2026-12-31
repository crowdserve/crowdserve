"""Batch construction and paged KV cache allocation (M4a, D-036; SPEC sections 3 and 6)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

if TYPE_CHECKING:
    from crowdserve.config import EngineConfig
    from crowdserve.model.llama import LlamaModel

BLOCK_SIZE = 16
MAX_GROUP_KEYS = 32_768
MAX_GROUP_PAIRS = 4_194_304


class BlockTableSource(Protocol):
    """What build_batch needs from a KVCacheManager (C++ or the Python reference)."""

    def block_table(self, request_id: int) -> list[int]: ...


@dataclass
class ScheduledRequest:
    request_id: int
    token_ids: list[int]
    num_computed_tokens: int
    is_prefill: bool


@dataclass
class SchedulerOutput:
    request_ids: np.ndarray
    is_prefill: np.ndarray
    input_token_ids: np.ndarray
    query_start_loc: np.ndarray
    positions: np.ndarray
    num_cached_tokens: np.ndarray
    context_lens: np.ndarray
    block_tables: np.ndarray
    slot_mapping: np.ndarray


@dataclass
class PromptGroup:
    """Prompts of similar length that share one attention call, padded to the same size.

    queries: int64 [rows, longest query], the token in each place; padding repeats the last token.
    blocks: int64 [rows, most blocks], the physical blocks; padding repeats the first block.
    mask: bool [rows, 1, longest query, most blocks * block_size], True where a token sees a key.
    tokens, places: int64 [N], the group's real tokens, and where they are in the flattened queries.

    Tokens are counted from the first token after the decode rows.
    """

    queries: torch.Tensor
    blocks: torch.Tensor
    mask: torch.Tensor
    tokens: torch.Tensor
    places: torch.Tensor


@dataclass
class AttentionMetadata:
    query_start_loc: torch.Tensor
    context_lens: torch.Tensor
    block_tables: torch.Tensor
    slot_mapping: torch.Tensor
    block_size: int
    num_decode_requests: int = 0
    prompt_groups: list[PromptGroup] = field(default_factory=list)


def build_batch(
    kv_cache_manager: BlockTableSource,
    requests: list[ScheduledRequest],
) -> SchedulerOutput:
    """Build a flattened batch from scheduled requests."""

    block_size = BLOCK_SIZE
    int32_max = np.iinfo(np.int32).max
    uint64_max = np.iinfo(np.uint64).max

    if not isinstance(requests, list) or not requests:
        raise ValueError("requests must be a non-empty list")

    seen_request_ids = set()

    for request in requests:
        if not isinstance(request, ScheduledRequest):
            raise TypeError("Every request must be a ScheduledRequest")

        request_id = request.request_id

        if (
            isinstance(request_id, (bool, np.bool_))
            or not isinstance(request_id, (int, np.integer))
            or not 0 <= request_id <= uint64_max
        ):
            raise ValueError(f"Invalid request ID: {request_id}")

        if request_id in seen_request_ids:
            raise ValueError(f"Duplicate request ID: {request_id}")

        seen_request_ids.add(request_id)

        if not isinstance(request.is_prefill, (bool, np.bool_)):
            raise TypeError(f"Request {request_id}: is_prefill must be a boolean")

        if (
            isinstance(request.num_computed_tokens, (bool, np.bool_))
            or not isinstance(request.num_computed_tokens, (int, np.integer))
            or not 0 <= request.num_computed_tokens <= int32_max
        ):
            raise ValueError(f"Request {request_id}: invalid num_computed_tokens")

        if not isinstance(request.token_ids, list) or not request.token_ids:
            raise ValueError(f"Request {request_id}: token_ids must be a non-empty list")

        for token_id in request.token_ids:
            if (
                isinstance(token_id, (bool, np.bool_))
                or not isinstance(token_id, (int, np.integer))
                or not 0 <= token_id <= int32_max
            ):
                raise ValueError(f"Request {request_id}: invalid token ID {token_id}")

        last_position = int(request.num_computed_tokens) + len(request.token_ids) - 1

        if last_position > int32_max:
            raise ValueError(f"Request {request_id}: position exceeds int32 range")

    ordered_requests = [request for request in requests if not request.is_prefill] + [
        request for request in requests if request.is_prefill
    ]

    request_ids = []
    is_prefill = []
    input_token_ids = []
    query_start_loc = [0]
    positions = []
    num_cached_tokens = []
    context_lens = []
    block_tables = []
    slot_mapping = []

    for request in ordered_requests:
        request_id = int(request.request_id)
        token_count = len(request.token_ids)
        start_position = int(request.num_computed_tokens)

        request_ids.append(request_id)
        is_prefill.append(bool(request.is_prefill))

        input_token_ids.extend(int(token_id) for token_id in request.token_ids)

        request_positions = list(range(start_position, start_position + token_count))
        positions.extend(request_positions)

        query_start_loc.append(query_start_loc[-1] + token_count)

        if query_start_loc[-1] > int32_max:
            raise ValueError("Total batch token count exceeds int32 range")

        context_lens.append(request_positions[-1] + 1)
        num_cached_tokens.append(0)

        table = list(kv_cache_manager.block_table(request_id))

        for block_id in table:
            if (
                isinstance(block_id, (bool, np.bool_))
                or not isinstance(block_id, (int, np.integer))
                or not 0 <= block_id <= int32_max
            ):
                raise ValueError(
                    f"Request {request_id}: invalid physical block ID "
                    f"{block_id} for int32 block table"
                )

        block_tables.append([int(block_id) for block_id in table])

        for position in request_positions:
            logical_block = position // block_size

            if logical_block >= len(table):
                raise ValueError(
                    f"Request {request_id} has no allocated block for position {position}"
                )

            physical_block = int(table[logical_block])
            block_offset = position % block_size

            slot_mapping.append(physical_block * block_size + block_offset)

    max_blocks = max(len(table) for table in block_tables)

    padded_block_tables = [table + [-1] * (max_blocks - len(table)) for table in block_tables]

    return SchedulerOutput(
        request_ids=np.asarray(request_ids, dtype=np.uint64),
        is_prefill=np.asarray(is_prefill, dtype=np.bool_),
        input_token_ids=np.asarray(input_token_ids, dtype=np.int32),
        query_start_loc=np.asarray(query_start_loc, dtype=np.int32),
        positions=np.asarray(positions, dtype=np.int32),
        num_cached_tokens=np.asarray(num_cached_tokens, dtype=np.int32),
        context_lens=np.asarray(context_lens, dtype=np.int32),
        block_tables=np.asarray(padded_block_tables, dtype=np.int32),
        slot_mapping=np.asarray(slot_mapping, dtype=np.int64),
    )


def split_into_groups(query_lens: list[int], key_lens: list[int]) -> list[list[int]]:
    """Rows for each attention call: similar lengths together, within the two size limits."""
    groups: list[list[int]] = []
    most_keys = 0
    for row in sorted(range(len(query_lens)), key=lambda row: (query_lens[row], key_lens[row])):
        most_keys = max(most_keys, key_lens[row])
        keys = (len(groups[-1]) + 1) * most_keys if groups else 0
        if groups and keys <= MAX_GROUP_KEYS and keys * query_lens[row] <= MAX_GROUP_PAIRS:
            groups[-1].append(row)
        else:
            groups.append([row])
            most_keys = key_lens[row]
    return groups


def group_prompts(
    scheduler_output: SchedulerOutput,
    num_decode_requests: int,
    device: str | torch.device,
    block_size: int,
) -> list[PromptGroup]:
    """Pad the rows after the decode rows into groups, once per step for all layers."""
    first = num_decode_requests
    starts = scheduler_output.query_start_loc[first:-1].astype(np.int64) - first
    query_lens = np.diff(scheduler_output.query_start_loc)[first:].astype(np.int64)
    context_lens = scheduler_output.context_lens[first:].astype(np.int64)
    block_tables = scheduler_output.block_tables[first:].astype(np.int64)
    num_blocks = -(-context_lens // block_size)

    groups = []
    for rows in split_into_groups(query_lens.tolist(), (num_blocks * block_size).tolist()):
        places = np.arange(query_lens[rows].max())
        real = places < query_lens[rows, None]
        queries = starts[rows, None] + np.minimum(places, query_lens[rows, None] - 1)

        columns = np.arange(num_blocks[rows].max())
        tables = block_tables[rows][:, columns]
        blocks = np.where(columns < num_blocks[rows, None], tables, tables[:, :1])

        last_seen = (context_lens - query_lens)[rows, None] + places
        keys = torch.arange(len(columns) * block_size, device=device)

        groups.append(
            PromptGroup(
                queries=torch.from_numpy(queries).to(device),
                blocks=torch.from_numpy(blocks).to(device),
                mask=keys <= torch.from_numpy(last_seen).to(device)[:, None, :, None],
                tokens=torch.from_numpy(queries[real]).to(device),
                places=torch.from_numpy(np.flatnonzero(real)).to(device),
            )
        )
    return groups


def to_model_inputs(
    scheduler_output: SchedulerOutput,
    device: str | torch.device,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, AttentionMetadata]:
    """Convert scheduler output into tensors ready for model execution."""

    input_ids = torch.from_numpy(scheduler_output.input_token_ids).to(
        device=device, dtype=torch.int64
    )

    positions = torch.from_numpy(scheduler_output.positions).to(device=device, dtype=torch.int64)

    not_decode = np.diff(scheduler_output.query_start_loc) != 1
    num_decode_requests = int(not_decode.argmax()) if not_decode.any() else len(not_decode)

    metadata = AttentionMetadata(
        query_start_loc=torch.from_numpy(scheduler_output.query_start_loc).to(device),
        context_lens=torch.from_numpy(scheduler_output.context_lens).to(device),
        block_tables=torch.from_numpy(scheduler_output.block_tables).to(device),
        slot_mapping=torch.from_numpy(scheduler_output.slot_mapping).to(device),
        block_size=block_size,
        num_decode_requests=num_decode_requests,
        prompt_groups=group_prompts(scheduler_output, num_decode_requests, device, block_size),
    )

    return input_ids, positions, metadata


def allocate_kv_cache(
    model_config: object,
    num_blocks: int,
    block_size: int,
    device: str | torch.device,
    dtype: torch.dtype,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Allocate zero-filled paged K/V caches, one pair per transformer layer."""

    num_layers = model_config.num_hidden_layers
    num_kv_heads = model_config.num_key_value_heads
    head_dim = model_config.head_dim

    cache_shape = (
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
    )

    kv_cache = []

    for _ in range(num_layers):
        key_cache = torch.zeros(
            cache_shape,
            dtype=dtype,
            device=device,
        )

        value_cache = torch.zeros(
            cache_shape,
            dtype=dtype,
            device=device,
        )

        kv_cache.append((key_cache, value_cache))

    return kv_cache


def compute_num_blocks(model: LlamaModel, config: EngineConfig) -> int:
    """Compute the number of paged KV blocks available for the model."""

    if config.num_blocks is not None:
        return config.num_blocks

    device = torch.device(config.device)

    layers = model.model.layers
    num_layers = len(layers)

    attention = layers[0].self_attn
    num_kv_heads = attention.num_kv_heads
    head_dim = attention.head_dim

    bytes_per_element = next(model.parameters()).element_size()

    bytes_per_block = (
        2 * num_layers * config.block_size * num_kv_heads * head_dim * bytes_per_element
    )

    num_tokens = config.max_num_batched_tokens

    input_ids = torch.zeros(
        num_tokens,
        dtype=torch.int64,
        device=device,
    )

    positions = torch.arange(
        num_tokens,
        dtype=torch.int64,
        device=device,
    )

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        model(
            input_ids,
            positions,
            kv_cache=None,
            attn_metadata=None,
        )

    torch.cuda.synchronize(device)

    peak_memory = torch.cuda.max_memory_allocated(device)

    total_memory = torch.cuda.get_device_properties(device).total_memory

    available_memory = config.gpu_memory_fraction * total_memory - peak_memory

    num_blocks = math.floor(available_memory / bytes_per_block)

    required_blocks = math.ceil(config.max_model_len / config.block_size)

    if num_blocks < required_blocks:
        raise RuntimeError(
            f"Insufficient GPU memory for one request: "
            f"need {required_blocks} KV blocks, "
            f"but only {num_blocks} are available."
        )

    return num_blocks
