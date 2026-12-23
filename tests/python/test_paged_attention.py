import pytest
import torch

from servellm.kernels.paged_attention import triton_paged_attention_decode
from servellm.kernels.reference import paged_attention
from servellm.runtime import AttentionMetadata

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def make_test_case(
    context_lens,
    num_heads=8,
    num_kv_heads=2,
    head_dim=64,
    block_size=16,
    scale=None,
    seed=0,
):
    torch.manual_seed(seed)

    device = torch.device("cuda")
    batch_size = len(context_lens)

    if scale is None:
        scale = head_dim**-0.5

    required_blocks = [(length + block_size - 1) // block_size for length in context_lens]

    total_blocks = sum(required_blocks)
    num_blocks = total_blocks + 1
    max_blocks = max(required_blocks)

    q = torch.randn(
        batch_size,
        num_heads,
        head_dim,
        device=device,
        dtype=torch.float32,
    )

    key_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        device=device,
        dtype=torch.float32,
    )

    value_cache = torch.randn_like(key_cache)

    # Block zero is a sentinel. It must never be accessed.
    key_cache[0] = float("nan")
    value_cache[0] = float("nan")

    block_tables = torch.full(
        (batch_size, max_blocks + 2),
        -1,
        dtype=torch.long,
        device=device,
    )

    physical_blocks = (
        torch.randperm(
            total_blocks,
            device=device,
        )
        + 1
    )

    offset = 0

    for request_idx, num_needed in enumerate(required_blocks):
        request_blocks = physical_blocks[offset : offset + num_needed]

        block_tables[request_idx, :num_needed] = request_blocks

        offset += num_needed

    context_lens_tensor = torch.tensor(
        context_lens,
        dtype=torch.long,
        device=device,
    )

    query_start_loc = torch.arange(
        batch_size + 1,
        dtype=torch.long,
        device=device,
    )

    slot_mapping = torch.full(
        (batch_size,),
        -1,
        dtype=torch.long,
        device=device,
    )

    metadata = AttentionMetadata(
        query_start_loc=query_start_loc,
        context_lens=context_lens_tensor,
        block_tables=block_tables,
        slot_mapping=slot_mapping,
        block_size=block_size,
    )

    return q, key_cache, value_cache, metadata, scale


@pytest.mark.parametrize(
    "context_lens",
    [
        [1, 15, 16, 17],
        [31, 32, 33, 65],
    ],
)
@pytest.mark.parametrize("num_kv_heads", [8, 4, 2, 1])
def test_triton_matches_reference(context_lens, num_kv_heads):
    q, key_cache, value_cache, metadata, scale = make_test_case(
        context_lens=context_lens,
        num_heads=8,
        num_kv_heads=num_kv_heads,
        seed=42,
    )

    expected = paged_attention(
        q,
        key_cache,
        value_cache,
        metadata,
        scale,
    )

    actual = triton_paged_attention_decode(
        q,
        key_cache,
        value_cache,
        metadata,
        scale,
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=2e-4,
        rtol=2e-4,
    )


def test_triton_supports_custom_attention_scale():
    q, key_cache, value_cache, metadata, scale = make_test_case(
        context_lens=[17, 33, 65],
        scale=0.17,
        seed=123,
    )

    expected = paged_attention(
        q,
        key_cache,
        value_cache,
        metadata,
        scale,
    )

    actual = triton_paged_attention_decode(
        q,
        key_cache,
        value_cache,
        metadata,
        scale,
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=2e-4,
        rtol=2e-4,
    )


@pytest.mark.parametrize("seed", range(10))
def test_triton_randomized_context_lengths(seed):
    generator = torch.Generator().manual_seed(seed)

    batch_size = 8

    context_lens = torch.randint(
        1,
        130,
        (batch_size,),
        generator=generator,
    ).tolist()

    q, key_cache, value_cache, metadata, scale = make_test_case(
        context_lens=context_lens,
        num_heads=8,
        num_kv_heads=2,
        seed=seed,
    )

    expected = paged_attention(
        q,
        key_cache,
        value_cache,
        metadata,
        scale,
    )

    actual = triton_paged_attention_decode(
        q,
        key_cache,
        value_cache,
        metadata,
        scale,
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=2e-4,
        rtol=2e-4,
    )


def test_triton_never_reads_padded_blocks():
    q, key_cache, value_cache, metadata, scale = make_test_case(
        context_lens=[1, 17, 33],
        seed=456,
    )

    # All padded entries are -1. Block zero contains NaNs.
    # Reading the sentinel block would therefore contaminate the output.

    actual = triton_paged_attention_decode(
        q,
        key_cache,
        value_cache,
        metadata,
        scale,
    )

    assert torch.isfinite(actual).all()

    expected = paged_attention(
        q,
        key_cache,
        value_cache,
        metadata,
        scale,
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=2e-4,
        rtol=2e-4,
    )
