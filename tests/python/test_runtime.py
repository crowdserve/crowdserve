from types import SimpleNamespace

import numpy as np
import pytest
import torch

from crowdserve.runtime import (
    ScheduledRequest,
    allocate_kv_cache,
    build_batch,
    compute_num_blocks,
    to_model_inputs,
)


class FakeKVCacheManager:
    def __init__(self, block_tables):
        self.block_tables = block_tables
        self.calls = []

    def block_table(self, request_id):
        self.calls.append(request_id)
        return self.block_tables[request_id]


def test_build_batch_decode_before_prefill():
    manager = FakeKVCacheManager(
        {
            1: [10],
            2: [20],
            3: [30],
        }
    )

    requests = [
        ScheduledRequest(1, [101, 102], 0, True),
        ScheduledRequest(2, [201], 3, False),
        ScheduledRequest(3, [301, 302], 0, True),
    ]

    output = build_batch(manager, requests)

    np.testing.assert_array_equal(output.request_ids, [2, 1, 3])
    np.testing.assert_array_equal(output.is_prefill, [False, True, True])
    np.testing.assert_array_equal(
        output.input_token_ids,
        [201, 101, 102, 301, 302],
    )
    np.testing.assert_array_equal(output.query_start_loc, [0, 1, 3, 5])
    np.testing.assert_array_equal(output.positions, [3, 0, 1, 0, 1])
    np.testing.assert_array_equal(output.context_lens, [4, 2, 2])
    np.testing.assert_array_equal(output.num_cached_tokens, [0, 0, 0])


def test_build_batch_maps_positions_to_physical_slots():
    manager = FakeKVCacheManager(
        {
            1: [7, 3],
        }
    )

    requests = [
        ScheduledRequest(1, [11, 12, 13], 15, True),
    ]

    output = build_batch(manager, requests)

    np.testing.assert_array_equal(output.positions, [15, 16, 17])
    np.testing.assert_array_equal(output.slot_mapping, [127, 48, 49])


def test_build_batch_pads_block_tables_with_minus_one():
    manager = FakeKVCacheManager(
        {
            1: [10, 11],
            2: [20],
        }
    )

    requests = [
        ScheduledRequest(1, [101], 0, False),
        ScheduledRequest(2, [201], 0, False),
    ]

    output = build_batch(manager, requests)

    np.testing.assert_array_equal(
        output.block_tables,
        [
            [10, 11],
            [20, -1],
        ],
    )


def test_build_batch_does_not_mutate_manager():
    manager = FakeKVCacheManager(
        {
            1: [10],
        }
    )

    original_tables = {
        request_id: list(table) for request_id, table in manager.block_tables.items()
    }

    requests = [
        ScheduledRequest(1, [101], 0, True),
    ]

    build_batch(manager, requests)

    assert manager.block_tables == original_tables
    assert manager.calls == [1]


def test_build_batch_rejects_empty_requests():
    manager = FakeKVCacheManager({})

    with pytest.raises(ValueError):
        build_batch(manager, [])


def test_build_batch_rejects_duplicate_request_ids():
    manager = FakeKVCacheManager({1: [10]})

    requests = [
        ScheduledRequest(1, [101], 0, True),
        ScheduledRequest(1, [102], 0, False),
    ]

    with pytest.raises(ValueError):
        build_batch(manager, requests)

    assert manager.calls == []


def test_build_batch_rejects_positions_without_allocated_blocks():
    manager = FakeKVCacheManager(
        {
            1: [7],
        }
    )

    requests = [
        ScheduledRequest(1, [101], 16, True),
    ]

    with pytest.raises(ValueError, match="no allocated block"):
        build_batch(manager, requests)


def test_build_batch_rejects_empty_block_table():
    manager = FakeKVCacheManager(
        {
            1: [],
        }
    )

    requests = [
        ScheduledRequest(1, [101], 0, True),
    ]

    with pytest.raises(ValueError, match="no allocated block"):
        build_batch(manager, requests)


@pytest.mark.parametrize(
    "token_id",
    [
        -1,
        2**31,
        True,
        1.5,
    ],
)
def test_build_batch_rejects_invalid_token_ids(token_id):
    manager = FakeKVCacheManager({1: [10]})

    requests = [
        ScheduledRequest(1, [token_id], 0, True),
    ]

    with pytest.raises(ValueError, match="invalid token ID"):
        build_batch(manager, requests)


@pytest.mark.parametrize(
    "num_computed_tokens",
    [
        -1,
        2**31,
        True,
        1.5,
    ],
)
def test_build_batch_rejects_invalid_computed_token_counts(
    num_computed_tokens,
):
    manager = FakeKVCacheManager({1: [10]})

    requests = [
        ScheduledRequest(1, [101], num_computed_tokens, True),
    ]

    with pytest.raises(ValueError, match="invalid num_computed_tokens"):
        build_batch(manager, requests)


def test_build_batch_returns_expected_dtypes():
    manager = FakeKVCacheManager(
        {
            1: [10],
        }
    )

    requests = [
        ScheduledRequest(1, [101, 102], 0, True),
    ]

    output = build_batch(manager, requests)

    assert output.request_ids.dtype == np.uint64
    assert output.is_prefill.dtype == np.bool_
    assert output.input_token_ids.dtype == np.int32
    assert output.query_start_loc.dtype == np.int32
    assert output.positions.dtype == np.int32
    assert output.num_cached_tokens.dtype == np.int32
    assert output.context_lens.dtype == np.int32
    assert output.block_tables.dtype == np.int32
    assert output.slot_mapping.dtype == np.int64


def test_build_batch_handles_different_request_lengths():
    manager = FakeKVCacheManager(
        {
            1: [10, 11],
            2: [20],
            3: [30, 31, 32],
        }
    )

    requests = [
        ScheduledRequest(1, [101, 102, 103], 0, False),
        ScheduledRequest(2, [201], 0, False),
        ScheduledRequest(3, [301, 302], 0, True),
    ]

    output = build_batch(manager, requests)

    np.testing.assert_array_equal(output.request_ids, [1, 2, 3])
    np.testing.assert_array_equal(output.query_start_loc, [0, 3, 4, 6])
    np.testing.assert_array_equal(
        output.input_token_ids,
        [101, 102, 103, 201, 301, 302],
    )
    np.testing.assert_array_equal(
        output.block_tables,
        [
            [10, 11, -1],
            [20, -1, -1],
            [30, 31, 32],
        ],
    )


def test_to_model_inputs_converts_scheduler_output():
    manager = FakeKVCacheManager(
        {
            1: [10],
            2: [20],
        }
    )

    requests = [
        ScheduledRequest(1, [101, 102], 0, True),
        ScheduledRequest(2, [201], 0, False),
    ]

    scheduler_output = build_batch(manager, requests)

    input_ids, positions, metadata = to_model_inputs(
        scheduler_output,
        device="cpu",
        block_size=16,
    )

    assert isinstance(input_ids, torch.Tensor)
    assert isinstance(positions, torch.Tensor)

    assert input_ids.dtype == torch.int64
    assert positions.dtype == torch.int64

    np.testing.assert_array_equal(
        input_ids.numpy(),
        [201, 101, 102],
    )
    np.testing.assert_array_equal(
        positions.numpy(),
        [0, 0, 1],
    )

    assert metadata.query_start_loc.dtype == torch.int32
    assert metadata.context_lens.dtype == torch.int32
    assert metadata.block_tables.dtype == torch.int32
    assert metadata.slot_mapping.dtype == torch.int64

    assert metadata.block_size == 16

    assert all(
        tensor.device.type == "cpu"
        for tensor in [
            metadata.query_start_loc,
            metadata.context_lens,
            metadata.block_tables,
            metadata.slot_mapping,
        ]
    )


def test_allocate_kv_cache_shapes_and_dtypes():
    model_config = SimpleNamespace(
        num_hidden_layers=2,
        num_key_value_heads=4,
        head_dim=32,
    )

    kv_cache = allocate_kv_cache(
        model_config=model_config,
        num_blocks=8,
        block_size=16,
        device="cpu",
        dtype=torch.float32,
    )

    assert len(kv_cache) == 2

    for key_cache, value_cache in kv_cache:
        assert key_cache.shape == (8, 16, 4, 32)
        assert value_cache.shape == (8, 16, 4, 32)

        assert key_cache.dtype == torch.float32
        assert value_cache.dtype == torch.float32

        assert key_cache.device.type == "cpu"
        assert value_cache.device.type == "cpu"


def test_allocate_kv_cache_is_zero_initialized():
    model_config = SimpleNamespace(
        num_hidden_layers=2,
        num_key_value_heads=2,
        head_dim=16,
    )

    kv_cache = allocate_kv_cache(
        model_config=model_config,
        num_blocks=4,
        block_size=16,
        device="cpu",
        dtype=torch.float32,
    )

    for key_cache, value_cache in kv_cache:
        assert torch.count_nonzero(key_cache).item() == 0
        assert torch.count_nonzero(value_cache).item() == 0


def test_allocate_kv_cache_layers_are_independent():
    model_config = SimpleNamespace(
        num_hidden_layers=2,
        num_key_value_heads=2,
        head_dim=16,
    )

    kv_cache = allocate_kv_cache(
        model_config=model_config,
        num_blocks=4,
        block_size=16,
        device="cpu",
        dtype=torch.float32,
    )

    kv_cache[0][0][0, 0, 0, 0] = 42.0

    assert kv_cache[0][0][0, 0, 0, 0].item() == 42.0
    assert kv_cache[1][0][0, 0, 0, 0].item() == 0.0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_compute_num_blocks_returns_a_given_value(device):
    config = SimpleNamespace(
        device=device,
        num_blocks=128,
    )

    assert compute_num_blocks(model=None, config=config) == 128


@pytest.mark.gpu
def test_compute_num_blocks_profiles_model_on_cuda():
    from torch import nn

    class FakeAttention:
        num_kv_heads = 2
        head_dim = 16

    class FakeLayer:
        self_attn = FakeAttention()

    class FakeBackbone:
        def __init__(self):
            self.layers = [FakeLayer(), FakeLayer()]

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = FakeBackbone()
            self.weight = nn.Parameter(torch.zeros(1, device="cuda"))
            self.profiled_tokens = None

        def forward(
            self,
            input_ids,
            positions,
            kv_cache=None,
            attn_metadata=None,
        ):
            assert kv_cache is None
            assert attn_metadata is None

            self.profiled_tokens = input_ids.numel()

            return torch.zeros(
                (1, 10),
                device=input_ids.device,
            )

    model = FakeModel().eval()

    config = SimpleNamespace(
        device="cuda",
        num_blocks=None,
        block_size=16,
        max_model_len=16,
        max_num_batched_tokens=32,
        gpu_memory_fraction=0.5,
    )

    num_blocks = compute_num_blocks(model, config)

    assert isinstance(num_blocks, int)
    assert num_blocks >= 1
    assert model.profiled_tokens == 32
