"""Recorded decode steps, one CUDA graph per batch size (M15, D-062)."""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from typing import TYPE_CHECKING

import numpy as np
import torch

from crowdserve.config import EngineConfig
from crowdserve.runtime import BLOCK_SIZE, AttentionMetadata, SchedulerOutput

if TYPE_CHECKING:
    from crowdserve.model.llama import KVCache, LlamaModel


def graph_sizes(max_num_seqs: int) -> list[int]:
    """The batch sizes that get a graph, in increasing order."""
    sizes = {1, 2, 4, 8, *range(16, max_num_seqs, 8), max_num_seqs}
    return sorted(size for size in sizes if size <= max_num_seqs)


def only_decodes(scheduled: SchedulerOutput) -> bool:
    """True if every scheduled request computes exactly one token."""
    return len(scheduled.input_token_ids) == len(scheduled.request_ids)


class DecodeGraphs:
    """The graphs, the fixed buffers they read and write, and their memory pool.

    A step is `load` followed by `replay`. The last block of the KV cache belongs to the padding
    rows. The graphs contain addresses inside the KV cache, so this object keeps it alive: drop
    both together.
    """

    def __init__(self, model: LlamaModel, kv_cache: KVCache, config: EngineConfig) -> None:
        began, used = time.perf_counter(), _used_memory()
        rows = config.max_num_seqs
        weight = model.lm_head.weight

        def buffer(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=weight.device)

        self.sizes = graph_sizes(rows)
        self._model = model
        self._kv_cache = kv_cache
        self._padding_block = kv_cache[0][0].shape[0] - 1
        self._table_width = math.ceil(config.max_model_len / BLOCK_SIZE)

        self._input_ids = buffer(rows, dtype=torch.int64)
        self._positions = buffer(rows, dtype=torch.int64)
        self._context_lens = buffer(rows, dtype=torch.int32)
        self._slot_mapping = buffer(rows, dtype=torch.int64)
        self._block_tables = buffer(rows, self._table_width, dtype=torch.int32)
        self._query_start_loc = torch.arange(rows + 1, dtype=torch.int32, device=weight.device)
        self._logits = buffer(rows, weight.shape[0], dtype=weight.dtype)

        nothing = np.empty(0, dtype=np.int64)
        self._copy(rows, nothing, nothing, nothing, nothing, np.empty((0, 0), dtype=np.int32))
        self._pool = None
        self._graphs = {size: self._record(size) for size in reversed(self.sizes)}
        self.recording_seconds = time.perf_counter() - began
        self.memory_bytes = _used_memory() - used

    def load(self, scheduled: SchedulerOutput) -> int:
        """Copy a decode step into the buffers; returns the batch size of the graph to replay."""
        size = self.sizes[bisect_left(self.sizes, len(scheduled.request_ids))]
        self._copy(
            size,
            scheduled.input_token_ids,
            scheduled.positions,
            scheduled.context_lens,
            scheduled.slot_mapping,
            scheduled.block_tables,
        )
        return size

    def replay(self, size: int) -> torch.Tensor:
        """Start the graph of this size. The logits, [size, vocab], are valid until the next one."""
        self._graphs[size].replay()
        return self._logits[:size]

    def _copy(
        self,
        size: int,
        input_ids: np.ndarray,
        positions: np.ndarray,
        context_lens: np.ndarray,
        slot_mapping: np.ndarray,
        block_tables: np.ndarray,
    ) -> None:
        rows, columns = block_tables.shape
        for target, values, padding in (
            (self._input_ids, input_ids, 0),
            (self._positions, positions, 0),
            (self._context_lens, context_lens, 1),
            (self._slot_mapping, slot_mapping, self._padding_block * BLOCK_SIZE),
        ):
            padded = np.full(size, padding, dtype=np.int64)
            padded[:rows] = values
            target[:size].copy_(torch.from_numpy(padded).to(target.dtype))

        tables = np.full((size, self._table_width), -1, dtype=np.int32)
        tables[:rows, :columns] = block_tables
        tables[rows:, 0] = self._padding_block
        self._block_tables[:size].copy_(torch.from_numpy(tables))

    def _run_model(self, size: int) -> None:
        metadata = AttentionMetadata(
            query_start_loc=self._query_start_loc[: size + 1],
            context_lens=self._context_lens[:size],
            block_tables=self._block_tables[:size],
            slot_mapping=self._slot_mapping[:size],
            block_size=BLOCK_SIZE,
            num_decode_requests=size,
        )
        with torch.no_grad():
            logits = self._model(
                self._input_ids[:size],
                self._positions[:size],
                kv_cache=self._kv_cache,
                attn_metadata=metadata,
            )
            self._logits[:size].copy_(logits)

    def _record(self, size: int) -> torch.cuda.CUDAGraph:
        self._run_model(size)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            self._run_model(size)
        self._pool = graph.pool()
        return graph


def _used_memory() -> int:
    if not torch.cuda.is_available():
        return 0
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    return total - free
