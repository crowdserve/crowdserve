"""Triton paged-attention kernel for single-token decode."""

import torch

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
            OUTPUT + query_idx * stride_qt + head_idx * stride_qh + d * stride_qd,
            output,
            mask=d < HEAD_DIM,
        )


def triton_paged_attention_decode(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata,
    scale: float,
) -> torch.Tensor:
    """Compute paged attention for batches containing only decode requests."""

    if triton is None:
        raise RuntimeError(
            "Triton is required for paged-attention decode. "
            "Install it in a CUDA-compatible environment."
        )

    if not q.is_cuda:
        raise ValueError("Triton paged attention requires CUDA tensors.")

    if not (
        key_cache.is_cuda
        and value_cache.is_cuda
        and metadata.query_start_loc.is_cuda
        and metadata.context_lens.is_cuda
        and metadata.block_tables.is_cuda
    ):
        raise ValueError("All attention tensors and metadata must be on CUDA.")

    if q.ndim != 3 or key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("Invalid query or KV-cache dimensions.")

    if key_cache.shape != value_cache.shape:
        raise ValueError("Key and value caches must have identical shapes.")

    num_tokens, num_heads, head_dim = q.shape
    num_blocks, block_size, num_kv_heads, cache_head_dim = key_cache.shape
    num_requests = metadata.context_lens.numel()

    if head_dim != cache_head_dim:
        raise ValueError("Query and KV-cache head dimensions must match.")

    if num_heads % num_kv_heads != 0:
        raise ValueError("Query heads must be divisible by KV heads.")

    if metadata.block_size != block_size:
        raise ValueError("Metadata block size does not match KV-cache block size.")

    if metadata.query_start_loc.numel() != num_requests + 1:
        raise ValueError("Invalid query_start_loc dimensions.")

    if metadata.query_start_loc.device != q.device:
        raise ValueError("Attention metadata must be on the query device.")

    if metadata.context_lens.device != q.device:
        raise ValueError("Attention metadata must be on the query device.")

    if metadata.block_tables.device != q.device:
        raise ValueError("Attention metadata must be on the query device.")

    if not torch.all(metadata.query_start_loc[1:] - metadata.query_start_loc[:-1] == 1).item():
        raise ValueError("Triton decode attention only supports one query token per request.")

    if num_requests == 0:
        return torch.empty_like(q)

    if num_tokens != num_requests:
        raise ValueError("Decode batches must contain one token per request.")

    if torch.any(metadata.context_lens <= 0).item():
        raise ValueError("Context lengths must be positive.")

    output = torch.empty_like(q)

    block_n = 64
    block_d = triton.next_power_of_2(head_dim)

    grid = (num_requests, num_heads)
    if key_cache.device != q.device or value_cache.device != q.device:
        raise ValueError("Query and KV caches must be on the same device.")

    if metadata.block_tables.ndim != 2:
        raise ValueError("block_tables must be a 2D tensor.")

    if metadata.query_start_loc[0].item() != 0:
        raise ValueError("The first query boundary must be zero.")

    if metadata.query_start_loc[-1].item() != num_tokens:
        raise ValueError("The last query boundary must equal the token count.")

    required_blocks = (metadata.context_lens + block_size - 1) // block_size

    if required_blocks.max().item() > metadata.block_tables.shape[1]:
        raise ValueError("Block table does not contain enough entries.")

    table_positions = torch.arange(
        metadata.block_tables.shape[1],
        device=q.device,
    )

    valid_entries = table_positions.unsqueeze(0) < required_blocks.unsqueeze(1)

    invalid_blocks = valid_entries & (
        (metadata.block_tables < 0) | (metadata.block_tables >= num_blocks)
    )

    if torch.any(invalid_blocks).item():
        raise ValueError("A required physical block ID is invalid.")

    _paged_attention_decode_kernel[grid](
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
        head_dim,
        scale,
        num_heads // num_kv_heads,
        block_size,
        block_n,
        block_d,
        num_warps=4,
    )

    return output
