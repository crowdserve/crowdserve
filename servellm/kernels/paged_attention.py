"""Triton paged-attention kernel for single-token decode, and the choice of kernel per row."""

from __future__ import annotations

from dataclasses import replace

import torch

from servellm.kernels.reference import paged_attention
from servellm.runtime import AttentionMetadata

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _paged_attention_decode_kernel(
        Q,
        K_CACHE,
        V_CACHE,
        BLOCK_TABLES,
        CONTEXT_LENS,
        QUERY_START_LOC,
        OUTPUT,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_kd,
        stride_vb,
        stride_vs,
        stride_vh,
        stride_vd,
        stride_bt,
        stride_ot,
        stride_oh,
        stride_od,
        HEAD_DIM: tl.constexpr,
        SCALE: tl.constexpr,
        NUM_KV_GROUPS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        request_idx = tl.program_id(0)
        head_idx = tl.program_id(1)

        context_len = tl.load(CONTEXT_LENS + request_idx)
        query_idx = tl.load(QUERY_START_LOC + request_idx)

        kv_head_idx = head_idx // NUM_KV_GROUPS

        d = tl.arange(0, BLOCK_D)

        q = tl.load(
            Q + query_idx * stride_qt + head_idx * stride_qh + d * stride_qd,
            mask=d < HEAD_DIM,
            other=0.0,
        )

        m_i = float("-inf")
        l_i = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for start in range(0, context_len, BLOCK_N):
            positions = start + tl.arange(0, BLOCK_N)
            valid = positions < context_len

            logical_blocks = positions // BLOCK_SIZE
            block_offsets = positions % BLOCK_SIZE

            physical_blocks = tl.load(
                BLOCK_TABLES + request_idx * stride_bt + logical_blocks,
                mask=valid,
                other=0,
            )

            k_ptrs = (
                K_CACHE
                + physical_blocks[:, None] * stride_kb
                + block_offsets[:, None] * stride_ks
                + kv_head_idx * stride_kh
                + d[None, :] * stride_kd
            )

            v_ptrs = (
                V_CACHE
                + physical_blocks[:, None] * stride_vb
                + block_offsets[:, None] * stride_vs
                + kv_head_idx * stride_vh
                + d[None, :] * stride_vd
            )

            k = tl.load(
                k_ptrs,
                mask=valid[:, None] & (d[None, :] < HEAD_DIM),
                other=0.0,
            ).to(tl.float32)

            v = tl.load(
                v_ptrs,
                mask=valid[:, None] & (d[None, :] < HEAD_DIM),
                other=0.0,
            ).to(tl.float32)

            scores = tl.sum(k * q[None, :], axis=1) * SCALE
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, block_max)

            alpha = tl.exp(m_i - m_new)
            probabilities = tl.exp(scores - m_new)

            l_i = l_i * alpha + tl.sum(probabilities, axis=0)

            acc = acc * alpha + tl.sum(
                probabilities[:, None] * v,
                axis=0,
            )

            m_i = m_new

        output = acc / l_i

        tl.store(
            OUTPUT + query_idx * stride_ot + head_idx * stride_oh + d * stride_od,
            output,
            mask=d < HEAD_DIM,
        )


def triton_available() -> bool:
    return triton is not None


def step_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata: AttentionMetadata,
    scale: float,
) -> torch.Tensor:
    """Attention for one step: the kernel for the leading decode rows, the reference for the rest."""
    n = metadata.num_decode_requests

    if n == 0 or not _can_use_kernel(q):
        return paged_attention(q, key_cache, value_cache, metadata, scale)

    decode = replace(
        metadata,
        query_start_loc=metadata.query_start_loc[: n + 1],
        context_lens=metadata.context_lens[:n],
        block_tables=metadata.block_tables[:n],
        slot_mapping=metadata.slot_mapping[:n],
    )
    output = triton_paged_attention_decode(q[:n], key_cache, value_cache, decode, scale)

    if n == metadata.context_lens.numel():
        return output

    prefill = replace(
        metadata,
        query_start_loc=metadata.query_start_loc[n:] - n,
        context_lens=metadata.context_lens[n:],
        block_tables=metadata.block_tables[n:],
        slot_mapping=metadata.slot_mapping[n:],
        num_decode_requests=0,
    )
    return torch.cat([output, paged_attention(q[n:], key_cache, value_cache, prefill, scale)])


def _can_use_kernel(q: torch.Tensor) -> bool:
    return q.is_cuda and triton_available()


def triton_paged_attention_decode(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata: AttentionMetadata,
    scale: float,
) -> torch.Tensor:
    """Paged attention for one query token per request.

    Checks shapes and devices only. The values in the metadata come from the scheduler, and
    checking them here would make the CPU wait for the GPU in every layer (D-044).
    """
    if not triton_available():
        raise RuntimeError("Triton is not installed")

    tensors = (
        q,
        key_cache,
        value_cache,
        metadata.query_start_loc,
        metadata.context_lens,
        metadata.block_tables,
    )
    if not q.is_cuda or any(tensor.device != q.device for tensor in tensors):
        raise ValueError("All tensors must be on the same CUDA device")

    return _launch_decode(q, key_cache, value_cache, metadata, scale)


def _launch_decode(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata: AttentionMetadata,
    scale: float,
) -> torch.Tensor:
    num_tokens, num_heads, head_dim = q.shape
    _, block_size, num_kv_heads, cache_head_dim = key_cache.shape
    num_requests = metadata.context_lens.numel()

    if key_cache.shape != value_cache.shape or head_dim != cache_head_dim:
        raise ValueError("Query, key cache and value cache shapes do not match")
    if num_heads % num_kv_heads != 0:
        raise ValueError("Query heads must be divisible by KV heads")
    if metadata.block_size != block_size:
        raise ValueError("Metadata block size does not match the KV cache")
    if num_tokens != num_requests or metadata.query_start_loc.numel() != num_requests + 1:
        raise ValueError("Decode needs exactly one query token per request")

    output = torch.empty_like(q)

    _paged_attention_decode_kernel[(num_requests, num_heads)](
        q,
        key_cache,
        value_cache,
        metadata.block_tables,
        metadata.context_lens,
        metadata.query_start_loc,
        output,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        key_cache.stride(3),
        value_cache.stride(0),
        value_cache.stride(1),
        value_cache.stride(2),
        value_cache.stride(3),
        metadata.block_tables.stride(0),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        head_dim,
        scale,
        num_heads // num_kv_heads,
        block_size,
        64,
        triton.next_power_of_2(head_dim),
        num_warps=4,
    )

    return output
