import torch

from servellm.kernels.reference import paged_attention, write_kv
from servellm.runtime import AttentionMetadata


def test_write_kv_maps_tokens_to_physical_slots():
    num_blocks = 3
    block_size = 4
    num_kv_heads = 2
    head_dim = 3

    key_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim)
    value_cache = torch.zeros_like(key_cache)

    k = torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)
    v = k + 100

    slot_mapping = torch.tensor([9, 1, 6], dtype=torch.int64)

    write_kv(key_cache, value_cache, k, v, slot_mapping)

    flat_key_cache = key_cache.view(-1, num_kv_heads, head_dim)
    flat_value_cache = value_cache.view(-1, num_kv_heads, head_dim)

    for token_idx, slot in enumerate(slot_mapping):
        assert torch.equal(flat_key_cache[slot], k[token_idx])
        assert torch.equal(flat_value_cache[slot], v[token_idx])


def test_write_kv_leaves_unmapped_slots_unchanged():
    key_cache = torch.zeros(2, 4, 2, 3)
    value_cache = torch.zeros_like(key_cache)

    k = torch.ones(2, 2, 3)
    v = torch.full((2, 2, 3), 2.0)

    slot_mapping = torch.tensor([1, 6], dtype=torch.int64)

    write_kv(key_cache, value_cache, k, v, slot_mapping)

    flat_key_cache = key_cache.view(-1, 2, 3)
    flat_value_cache = value_cache.view(-1, 2, 3)

    written_slots = {1, 6}

    for slot in range(8):
        if slot not in written_slots:
            assert torch.count_nonzero(flat_key_cache[slot]) == 0
            assert torch.count_nonzero(flat_value_cache[slot]) == 0


def test_paged_attention_matches_contiguous_attention():
    torch.manual_seed(42)

    block_size = 4
    context_len = 6
    query_len = 3
    num_heads = 4
    num_kv_heads = 2
    head_dim = 3

    # Physical blocks 2 and 0 store logical blocks 0 and 1.
    key_cache = torch.randn(4, block_size, num_kv_heads, head_dim)
    value_cache = torch.randn_like(key_cache)

    q = torch.randn(query_len, num_heads, head_dim)

    block_tables = torch.tensor([[2, 0, -1]], dtype=torch.int32)

    metadata = AttentionMetadata(
        query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
        context_lens=torch.tensor([context_len], dtype=torch.int32),
        block_tables=block_tables,
        slot_mapping=torch.empty(0, dtype=torch.int64),
        block_size=block_size,
    )

    # Reference logical KV sequence, reconstructed from physical blocks.
    contiguous_k = key_cache[torch.tensor([2, 0])].reshape(-1, num_kv_heads, head_dim)[:context_len]
    contiguous_v = value_cache[torch.tensor([2, 0])].reshape(-1, num_kv_heads, head_dim)[
        :context_len
    ]

    contiguous_k = contiguous_k.repeat_interleave(2, dim=1)
    contiguous_v = contiguous_v.repeat_interleave(2, dim=1)

    mask = torch.tril(
        torch.ones(query_len, context_len, dtype=torch.bool),
        diagonal=context_len - query_len,
    )

    expected = (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            contiguous_k.transpose(0, 1).unsqueeze(0),
            contiguous_v.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=False,
            scale=head_dim**-0.5,
        )
        .squeeze(0)
        .transpose(0, 1)
    )

    actual = paged_attention(
        q,
        key_cache,
        value_cache,
        metadata,
        scale=head_dim**-0.5,
    )

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_paged_attention_handles_mixed_prefill_and_decode():
    torch.manual_seed(123)

    block_size = 4
    num_heads = 4
    num_kv_heads = 2
    head_dim = 8

    key_cache = torch.randn(6, block_size, num_kv_heads, head_dim)
    value_cache = torch.randn_like(key_cache)

    # Request 0: prefill, 3 query tokens, 6-token context.
    # Request 1: decode, 1 query token, 5-token context.
    q = torch.randn(4, num_heads, head_dim)

    metadata = AttentionMetadata(
        query_start_loc=torch.tensor([0, 3, 4], dtype=torch.int32),
        context_lens=torch.tensor([6, 5], dtype=torch.int32),
        block_tables=torch.tensor(
            [
                [4, 1],
                [3, 0],
            ],
            dtype=torch.int32,
        ),
        slot_mapping=torch.empty(0, dtype=torch.int64),
        block_size=block_size,
    )

    actual = paged_attention(
        q,
        key_cache,
        value_cache,
        metadata,
        scale=head_dim**-0.5,
    )

    expected_outputs = []

    for request_idx, (start, end) in enumerate([(0, 3), (3, 4)]):
        context_len = metadata.context_lens[request_idx].item()
        query_len = end - start

        physical_blocks = metadata.block_tables[request_idx]

        k = key_cache[physical_blocks].reshape(-1, num_kv_heads, head_dim)[:context_len]

        v = value_cache[physical_blocks].reshape(-1, num_kv_heads, head_dim)[:context_len]

        k = k.repeat_interleave(2, dim=1)
        v = v.repeat_interleave(2, dim=1)

        mask = torch.tril(
            torch.ones(query_len, context_len, dtype=torch.bool),
            diagonal=context_len - query_len,
        )

        expected = torch.nn.functional.scaled_dot_product_attention(
            q[start:end].transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=False,
            scale=head_dim**-0.5,
        )

        expected_outputs.append(expected.squeeze(0).transpose(0, 1))

    expected = torch.cat(expected_outputs, dim=0)

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-5,
    )


def test_paged_attention_never_reads_padded_blocks():
    torch.manual_seed(456)

    block_size = 4
    context_len = 5
    query_len = 2
    num_heads = 4
    num_kv_heads = 2
    head_dim = 8

    key_cache = torch.randn(4, block_size, num_kv_heads, head_dim)
    value_cache = torch.randn_like(key_cache)

    # The final physical block is deliberately poisoned.
    key_cache[-1].fill_(float("nan"))
    value_cache[-1].fill_(float("nan"))

    q = torch.randn(query_len, num_heads, head_dim)

    metadata = AttentionMetadata(
        query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
        context_lens=torch.tensor([context_len], dtype=torch.int32),
        block_tables=torch.tensor([[1, 2, -1]], dtype=torch.int32),
        slot_mapping=torch.empty(0, dtype=torch.int64),
        block_size=block_size,
    )

    actual = paged_attention(
        q,
        key_cache,
        value_cache,
        metadata,
        scale=head_dim**-0.5,
    )

    assert torch.isfinite(actual).all()

    # Build the expected result using only the two valid physical blocks.
    k = key_cache[[1, 2]].reshape(-1, num_kv_heads, head_dim)[:context_len]
    v = value_cache[[1, 2]].reshape(-1, num_kv_heads, head_dim)[:context_len]

    k = k.repeat_interleave(2, dim=1)
    v = v.repeat_interleave(2, dim=1)

    mask = torch.tril(
        torch.ones(query_len, context_len, dtype=torch.bool),
        diagonal=context_len - query_len,
    )

    expected = (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=False,
            scale=head_dim**-0.5,
        )
        .squeeze(0)
        .transpose(0, 1)
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-5,
        rtol=1e-5,
    )


def test_paged_pipeline_matches_contiguous_attention_with_real_manager():
    """KVCacheManager -> build_batch -> write_kv -> paged_attention equals plain attention.

    Independent of paged_attention's own gather: the expected output uses the original
    unpaged K/V. Real C++ manager, block size 16, shuffled block ids, partly computed
    requests and lengths across block boundaries, over seeds 0 to 9 (SPEC section 12).
    """
    import random

    import torch.nn.functional as F

    from servellm import _runtime as rt
    from servellm.runtime import BLOCK_SIZE, ScheduledRequest, build_batch, to_model_inputs

    num_blocks, num_heads, num_kv_heads, head_dim = 64, 4, 2, 8
    groups = num_heads // num_kv_heads
    scale = head_dim**-0.5

    for seed in range(10):
        rng = random.Random(seed)
        gen = torch.Generator().manual_seed(seed)

        pool = rt.BlockPool(num_blocks)
        allocator = rt.BlockAllocator(pool)
        namespace = rt.PrefixCache.namespace_hash("test", "main", "float32", BLOCK_SIZE)
        manager = rt.KVCacheManager(
            pool, allocator, rt.PrefixCache(pool, namespace), rt.CacheEvictor(), BLOCK_SIZE
        )
        # Take some blocks first so request block ids are not 0, 1, 2, ...
        allocator.allocate(rng.randint(1, 9))

        key_cache = torch.zeros(num_blocks, BLOCK_SIZE, num_kv_heads, head_dim)
        value_cache = torch.zeros_like(key_cache)

        lengths = [rng.randint(1, 50) for _ in range(4)]
        keys, values, requests = {}, {}, []
        for request_id, length in enumerate(lengths):
            assert manager.allocate_for_prefill(request_id, list(range(length)), [])
            keys[request_id] = torch.randn(length, num_kv_heads, head_dim, generator=gen)
            values[request_id] = torch.randn(length, num_kv_heads, head_dim, generator=gen)

            # Positions 0 .. done-1 were computed in an earlier step; the rest run now.
            query_len = rng.randint(1, length)
            done = length - query_len
            if done:
                earlier = build_batch(manager, [ScheduledRequest(request_id, [0] * done, 0, True)])
                _, _, metadata = to_model_inputs(earlier, "cpu", BLOCK_SIZE)
                write_kv(
                    key_cache,
                    value_cache,
                    keys[request_id][:done],
                    values[request_id][:done],
                    metadata.slot_mapping,
                )
            requests.append(
                ScheduledRequest(request_id, [0] * query_len, done, query_len > 1 or done == 0)
            )

        # Blocks no request owns are poisoned, so any stray read shows up as NaN.
        owned = {b for r in range(len(lengths)) for b in manager.block_table(r)}
        for block in range(num_blocks):
            if block not in owned:
                key_cache[block].fill_(float("nan"))
                value_cache[block].fill_(float("nan"))

        batch = build_batch(manager, requests)
        input_ids, _, metadata = to_model_inputs(batch, "cpu", BLOCK_SIZE)
        order = [int(r) for r in batch.request_ids]
        starts = [int(batch.positions[batch.query_start_loc[i]]) for i in range(len(order))]
        write_kv(
            key_cache,
            value_cache,
            torch.cat([keys[r][s:] for r, s in zip(order, starts, strict=True)]),
            torch.cat([values[r][s:] for r, s in zip(order, starts, strict=True)]),
            metadata.slot_mapping,
        )

        q = torch.randn(len(input_ids), num_heads, head_dim, generator=gen)
        out = paged_attention(q, key_cache, value_cache, metadata, scale)

        for i, request_id in enumerate(order):
            begin, end = int(batch.query_start_loc[i]), int(batch.query_start_loc[i + 1])
            length, query_len = lengths[request_id], end - begin
            k = keys[request_id].repeat_interleave(groups, dim=1).transpose(0, 1)[None]
            v = values[request_id].repeat_interleave(groups, dim=1).transpose(0, 1)[None]
            mask = torch.ones(query_len, length, dtype=torch.bool).tril(length - query_len)
            expected = F.scaled_dot_product_attention(
                q[begin:end].transpose(0, 1)[None], k, v, attn_mask=mask, scale=scale
            )[0].transpose(0, 1)

            assert torch.isfinite(out[begin:end]).all()
            torch.testing.assert_close(out[begin:end], expected, atol=1e-5, rtol=1e-5)
