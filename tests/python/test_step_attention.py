import importlib.util
import sys
from types import ModuleType

import numpy as np
import pytest
import torch

import servellm.kernels.paged_attention as kernels
from servellm.kernels.reference import paged_attention
from servellm.runtime import SchedulerOutput, to_model_inputs

SCALE = 0.25


def make_step(query_lens, context_lens, seed=0, heads=(4, 2), head_dim=16, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    needed = [(length + 15) // 16 for length in context_lens]
    num_blocks = sum(needed) + 2
    num_heads, num_kv_heads = heads

    cache_shape = (num_blocks, 16, num_kv_heads, head_dim)
    key_cache = torch.randn(cache_shape, generator=generator).to(dtype)
    value_cache = torch.randn(cache_shape, generator=generator).to(dtype)
    for block_id in (0, -1):
        key_cache[block_id] = float("nan")
        value_cache[block_id] = float("nan")

    block_ids = iter((torch.randperm(sum(needed), generator=generator) + 1).tolist())
    block_tables = np.full((len(needed), max(needed) + 1), -1, dtype=np.int32)
    for row, count in enumerate(needed):
        block_tables[row, :count] = [next(block_ids) for _ in range(count)]

    rows, total = len(query_lens), sum(query_lens)
    output = SchedulerOutput(
        request_ids=np.arange(rows, dtype=np.uint64),
        is_prefill=np.array([length > 1 for length in query_lens]),
        input_token_ids=np.zeros(total, dtype=np.int32),
        query_start_loc=np.cumsum([0, *query_lens], dtype=np.int32),
        positions=np.zeros(total, dtype=np.int32),
        num_cached_tokens=np.zeros(rows, dtype=np.int32),
        context_lens=np.array(context_lens, dtype=np.int32),
        block_tables=block_tables,
        slot_mapping=np.zeros(total, dtype=np.int64),
    )
    metadata = to_model_inputs(output, "cpu", 16)[2]
    q = torch.randn(total, num_heads, head_dim, generator=generator).to(dtype)
    return q, key_cache, value_cache, metadata


@pytest.mark.parametrize(
    ("query_lens", "expected"),
    [([1, 1, 1], 3), ([1, 1, 5, 7], 2), ([4, 1], 0), ([1, 3, 1], 1), ([1], 1), ([6], 0)],
)
def test_leading_decode_rows_are_counted(query_lens, expected):
    metadata = make_step(query_lens, [20] * len(query_lens))[3]
    assert metadata.num_decode_requests == expected


def test_empty_step_has_no_decode_rows():
    empty = np.zeros(0, dtype=np.int32)
    output = SchedulerOutput(
        request_ids=empty,
        is_prefill=empty,
        input_token_ids=empty,
        query_start_loc=np.zeros(1, dtype=np.int32),
        positions=empty,
        num_cached_tokens=empty,
        context_lens=empty,
        block_tables=np.zeros((0, 0), dtype=np.int32),
        slot_mapping=empty,
    )
    assert to_model_inputs(output, "cpu", 16)[2].num_decode_requests == 0


@pytest.mark.parametrize(
    ("query_lens", "kernel_rows"),
    [([1, 1, 1], 3), ([1, 1, 5, 7], 2), ([1, 3, 1], 1), ([6, 2], None)],
)
def test_kernel_gets_decode_rows_and_reference_the_rest(monkeypatch, query_lens, kernel_rows):
    calls = []

    def kernel(q, key_cache, value_cache, metadata, scale):
        assert metadata.query_start_loc.tolist() == list(range(len(q) + 1))
        calls.append(len(q))
        return paged_attention(q, key_cache, value_cache, metadata, scale)

    monkeypatch.setattr(kernels, "_can_use_kernel", lambda q: True)
    monkeypatch.setattr(kernels, "triton_paged_attention_decode", kernel)
    step = make_step(query_lens, [33, 16, 40, 17][: len(query_lens)])

    actual = kernels.step_attention(*step, SCALE)

    assert calls == ([] if kernel_rows is None else [kernel_rows])
    torch.testing.assert_close(actual, paged_attention(*step, SCALE), rtol=0, atol=1e-6)


class FakeCudaQuery:
    is_cuda = True


def test_reference_is_used_without_triton_or_cuda(monkeypatch):
    monkeypatch.setattr(kernels, "triton", object())
    assert kernels._can_use_kernel(FakeCudaQuery())
    assert not kernels._can_use_kernel(torch.zeros(1))
    monkeypatch.setattr(kernels, "triton", None)
    assert not kernels._can_use_kernel(FakeCudaQuery())

    step = make_step([1, 1], [5, 20])
    torch.testing.assert_close(
        kernels.step_attention(*step, SCALE), paged_attention(*step, SCALE), rtol=0, atol=0
    )


class Pointer:
    def __init__(self, data, offset=0):
        self.data = data
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.data, self.offset + offset)


def emulated_triton():
    program = [0, 0]
    language = ModuleType("triton.language")

    def load(pointer, mask=None, other=None):
        offset = torch.as_tensor(pointer.offset)
        if mask is None:
            return pointer.data[offset]
        offset, mask = torch.broadcast_tensors(offset, mask)
        read = offset[mask]
        assert ((read >= 0) & (read < len(pointer.data))).all()
        values = torch.full(offset.shape, other, dtype=pointer.data.dtype)
        values[mask] = pointer.data[read]
        return values

    def store(pointer, values, mask):
        pointer.data[pointer.offset[mask]] = values[mask].to(pointer.data.dtype)

    def as_float(value):
        return torch.as_tensor(value, dtype=torch.float32)

    language.constexpr = int
    language.float32 = torch.float32
    language.program_id = lambda axis: program[axis]
    language.load = load
    language.store = store
    language.arange = torch.arange
    language.zeros = torch.zeros
    language.exp = torch.exp
    language.sum = lambda values, axis: values.sum(axis)
    language.max = lambda values, axis: values.max(axis).values
    language.maximum = lambda a, b: torch.maximum(as_float(a), as_float(b))
    language.where = lambda condition, a, b: torch.where(condition, a, torch.tensor(b))

    class Kernel:
        def __init__(self, function):
            self.function = function

        def __getitem__(self, grid):
            def launch(*args, num_warps):
                args = [Pointer(a.view(-1)) if isinstance(a, torch.Tensor) else a for a in args]
                for program[0] in range(grid[0]):
                    for program[1] in range(grid[1]):
                        self.function(*args)

            return launch

    package = ModuleType("triton")
    package.jit = Kernel
    package.language = language
    package.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
    return package


@pytest.fixture
def emulated(monkeypatch):
    package = emulated_triton()
    monkeypatch.setitem(sys.modules, "triton", package)
    monkeypatch.setitem(sys.modules, "triton.language", package.language)
    spec = importlib.util.spec_from_file_location("emulated_paged_attention", kernels.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("heads", "head_dim"), [((14, 2), 64), ((4, 2), 16), ((3, 3), 24)])
def test_kernel_logic_matches_reference_on_cpu(emulated, dtype, heads, head_dim):
    for seed, context_lens in enumerate([[1], [15, 16, 17], [64, 65, 130, 3, 48]]):
        q, key_cache, value_cache, metadata = make_step(
            [1] * len(context_lens), context_lens, seed, heads, head_dim, dtype
        )
        actual = emulated._launch_decode(q, key_cache, value_cache, metadata, head_dim**-0.5)
        expected = paged_attention(
            q.float(), key_cache.float(), value_cache.float(), metadata, head_dim**-0.5
        )
        assert actual.dtype == dtype
        torch.testing.assert_close(actual.float(), expected, rtol=0, atol=1e-2)
        if dtype == torch.float32:
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)


def test_kernel_rejects_prefill_rows(emulated):
    with pytest.raises(ValueError):
        emulated._launch_decode(*make_step([1, 2], [20, 20]), SCALE)
