import random

import pytest
from servellm._runtime import (
    BlockAllocator as CppBlockAllocator,
)
from servellm._runtime import (
    BlockPool as CppBlockPool,
)

from servellm.reference.allocator import (
    BlockAllocator as PyBlockAllocator,
)
from servellm.reference.allocator import (
    BlockPool as PyBlockPool,
)

UINT32_MAX = (1 << 32) - 1
EXPECTED_ALLOCATOR_ERRORS = (ValueError, IndexError, RuntimeError)


def create_allocators(num_blocks):
    cpp_pool = CppBlockPool(num_blocks)
    cpp_allocator = CppBlockAllocator(cpp_pool)

    py_pool = PyBlockPool(num_blocks)
    py_allocator = PyBlockAllocator(py_pool)

    return (
        cpp_pool,
        cpp_allocator,
        py_pool,
        py_allocator,
    )


def assert_same_state(cpp_pool, cpp_allocator, py_pool, py_allocator):
    assert cpp_pool.capacity() == py_pool.capacity()

    assert cpp_pool.free_count() == py_allocator.free_count()
    assert cpp_allocator.free_count() == py_allocator.free_count()

    for block_id in range(cpp_pool.capacity()):
        cpp_allocated = cpp_pool.is_allocated(block_id)
        py_allocated = py_pool.is_allocated(block_id)

        assert cpp_allocated == py_allocated
        assert cpp_pool.generation(block_id) == py_pool.generation(block_id)

        if cpp_allocated:
            generation = cpp_pool.generation(block_id)

            assert cpp_pool.ref_count(block_id, generation) == (
                py_pool.ref_count(block_id, generation)
            )


def run_operation(cpp_allocator, py_allocator, operation):
    operation_type, value = operation

    cpp_error = None
    py_error = None

    cpp_result = None
    py_result = None

    try:
        if operation_type == "allocate":
            cpp_result = cpp_allocator.allocate(value)
    except EXPECTED_ALLOCATOR_ERRORS as exc:
        cpp_error = exc

    try:
        if operation_type == "allocate":
            py_result = py_allocator.allocate(value)
    except EXPECTED_ALLOCATOR_ERRORS as exc:
        py_error = exc

    assert (cpp_error is None) == (py_error is None)

    if cpp_error is None:
        assert cpp_result == py_result


def test_basic_differential():
    cpp_pool, cpp_allocator, py_pool, py_allocator = create_allocators(5)

    operations = [
        ("allocate", 3),
        ("allocate", 1),
        ("allocate", 2),
    ]

    for operation in operations:
        run_operation(cpp_allocator, py_allocator, operation)
        assert_same_state(cpp_pool, cpp_allocator, py_pool, py_allocator)


def test_randomized_allocations():
    rng = random.Random(42)

    cpp_pool, cpp_allocator, py_pool, py_allocator = create_allocators(32)

    allocated = []

    for _ in range(1000):
        if allocated and rng.random() < 0.4:
            index = rng.randrange(len(allocated))
            block_id = allocated.pop(index)

            cpp_allocator.free([block_id])
            py_allocator.free([block_id])

        else:
            count = rng.randint(0, 8)

            cpp_error = None
            py_error = None

            try:
                cpp_result = cpp_allocator.allocate(count)
            except EXPECTED_ALLOCATOR_ERRORS as exc:
                cpp_error = exc
                cpp_result = None

            try:
                py_result = py_allocator.allocate(count)
            except EXPECTED_ALLOCATOR_ERRORS as exc:
                py_error = exc
                py_result = None

            assert (cpp_error is None) == (py_error is None)

            if cpp_error is None:
                assert cpp_result == py_result
                allocated.extend(cpp_result)

        assert_same_state(cpp_pool, cpp_allocator, py_pool, py_allocator)


def assert_failed_without_mutation(
    cpp_pool,
    cpp_allocator,
    py_pool,
    py_allocator,
    operation,
):
    before_cpp = [cpp_pool.is_allocated(i) for i in range(cpp_pool.capacity())]
    before_py = [py_pool.is_allocated(i) for i in range(py_pool.capacity())]

    cpp_error = None
    py_error = None

    try:
        operation(cpp_allocator)
    except EXPECTED_ALLOCATOR_ERRORS as exc:
        cpp_error = exc

    try:
        operation(py_allocator)
    except EXPECTED_ALLOCATOR_ERRORS as exc:
        py_error = exc

    assert cpp_error is not None
    assert py_error is not None

    after_cpp = [cpp_pool.is_allocated(i) for i in range(cpp_pool.capacity())]
    after_py = [py_pool.is_allocated(i) for i in range(py_pool.capacity())]

    assert before_cpp == after_cpp
    assert before_py == after_py

    assert_same_state(
        cpp_pool,
        cpp_allocator,
        py_pool,
        py_allocator,
    )


def test_failed_allocation_preserves_state():
    cpp_pool, cpp_allocator, py_pool, py_allocator = create_allocators(3)

    cpp_allocator.allocate(2)
    py_allocator.allocate(2)

    assert_failed_without_mutation(
        cpp_pool,
        cpp_allocator,
        py_pool,
        py_allocator,
        lambda allocator: allocator.allocate(5),
    )


def test_invalid_free_preserves_state():
    cpp_pool, cpp_allocator, py_pool, py_allocator = create_allocators(5)

    cpp_allocator.allocate(3)
    py_allocator.allocate(3)

    assert_failed_without_mutation(
        cpp_pool,
        cpp_allocator,
        py_pool,
        py_allocator,
        lambda allocator: allocator.free([4, 999]),
    )


def test_duplicate_free_preserves_state():
    cpp_pool, cpp_allocator, py_pool, py_allocator = create_allocators(5)

    cpp_allocator.allocate(3)
    py_allocator.allocate(3)

    assert_failed_without_mutation(
        cpp_pool,
        cpp_allocator,
        py_pool,
        py_allocator,
        lambda allocator: allocator.free([4, 4]),
    )


def test_rejects_block_id_equal_to_capacity():
    capacity = 5

    cpp_pool, cpp_allocator, py_pool, py_allocator = create_allocators(capacity)

    assert_failed_without_mutation(
        cpp_pool,
        cpp_allocator,
        py_pool,
        py_allocator,
        lambda allocator: allocator.free([capacity]),
    )


def test_generation_lifecycle_differential():
    cpp_pool = CppBlockPool(1)
    cpp_allocator = CppBlockAllocator(cpp_pool)

    py_pool = PyBlockPool(1)
    py_allocator = PyBlockAllocator(py_pool)

    assert cpp_pool.generation(0) == py_pool.generation(0) == 0

    cpp_ids = cpp_allocator.allocate(1)
    py_ids = py_allocator.allocate(1)

    assert cpp_ids == py_ids
    assert cpp_pool.generation(0) == py_pool.generation(0) == 1

    cpp_allocator.free(cpp_ids)
    py_allocator.free(py_ids)

    assert cpp_pool.generation(0) == py_pool.generation(0) == 1

    cpp_ids = cpp_allocator.allocate(1)
    py_ids = py_allocator.allocate(1)

    assert cpp_ids == py_ids
    assert cpp_pool.generation(0) == py_pool.generation(0) == 2


def test_rejects_capacity_beyond_block_id_range():
    with pytest.raises(ValueError):
        CppBlockPool(UINT32_MAX + 1)

    with pytest.raises(ValueError):
        PyBlockPool(UINT32_MAX + 1)


def test_generation_overflow_preserves_entire_allocation():
    pool = PyBlockPool(3)
    allocator = PyBlockAllocator(pool)

    # LIFO allocation order would be 2, 1, 0.
    pool.generations[1] = UINT32_MAX

    free_blocks_before = pool.free_blocks.copy()
    allocated_before = pool.allocated.copy()
    generations_before = pool.generations.copy()

    with pytest.raises(OverflowError):
        allocator.allocate(3)

    assert pool.free_blocks == free_blocks_before
    assert pool.allocated == allocated_before
    assert pool.generations == generations_before


# ==================================================
# M6: REFERENCE COUNTING TESTS
# ==================================================


def test_reference_count_lifecycle_differential():
    cpp_pool, cpp_allocator, py_pool, py_allocator = create_allocators(1)

    cpp_ids = cpp_allocator.allocate(1)
    py_ids = py_allocator.allocate(1)

    assert cpp_ids == py_ids

    cpp_id = cpp_ids[0]
    py_id = py_ids[0]

    cpp_generation = cpp_pool.generation(cpp_id)
    py_generation = py_pool.generation(py_id)

    assert cpp_generation == py_generation

    assert cpp_pool.ref_count(cpp_id, cpp_generation) == 0
    assert py_pool.ref_count(py_id, py_generation) == 0

    cpp_pool.incref(cpp_id, cpp_generation)
    py_pool.incref(py_id, py_generation)

    cpp_pool.incref(cpp_id, cpp_generation)
    py_pool.incref(py_id, py_generation)

    assert_same_state(cpp_pool, cpp_allocator, py_pool, py_allocator)

    assert cpp_pool.decref(cpp_id, cpp_generation) == 1
    assert py_pool.decref(py_id, py_generation) == 1

    assert cpp_pool.decref(cpp_id, cpp_generation) == 0
    assert py_pool.decref(py_id, py_generation) == 0

    assert_same_state(cpp_pool, cpp_allocator, py_pool, py_allocator)

    with pytest.raises(RuntimeError):
        cpp_pool.decref(cpp_id, cpp_generation)

    with pytest.raises(RuntimeError):
        py_pool.decref(py_id, py_generation)

    cpp_allocator.free(cpp_ids)
    py_allocator.free(py_ids)

    assert_same_state(cpp_pool, cpp_allocator, py_pool, py_allocator)


def test_reference_count_prevents_free_differential():
    cpp_pool, cpp_allocator, py_pool, py_allocator = create_allocators(2)

    cpp_ids = cpp_allocator.allocate(2)
    py_ids = py_allocator.allocate(2)

    assert cpp_ids == py_ids

    cpp_generation = cpp_pool.generation(cpp_ids[0])
    py_generation = py_pool.generation(py_ids[0])

    cpp_pool.incref(cpp_ids[0], cpp_generation)
    py_pool.incref(py_ids[0], py_generation)

    assert_same_state(cpp_pool, cpp_allocator, py_pool, py_allocator)

    # One referenced block must prevent the entire batch from being freed.
    with pytest.raises(RuntimeError):
        cpp_allocator.free(cpp_ids)

    with pytest.raises(RuntimeError):
        py_allocator.free(py_ids)

    # Both blocks must remain allocated after the failed operation.
    assert_same_state(cpp_pool, cpp_allocator, py_pool, py_allocator)

    assert cpp_pool.is_allocated(cpp_ids[0])
    assert cpp_pool.is_allocated(cpp_ids[1])

    assert py_pool.is_allocated(py_ids[0])
    assert py_pool.is_allocated(py_ids[1])

    assert cpp_pool.decref(cpp_ids[0], cpp_generation) == 0
    assert py_pool.decref(py_ids[0], py_generation) == 0

    cpp_allocator.free(cpp_ids)
    py_allocator.free(py_ids)

    assert_same_state(cpp_pool, cpp_allocator, py_pool, py_allocator)


def test_stale_generation_rejected_differential():
    cpp_pool, cpp_allocator, py_pool, py_allocator = create_allocators(1)

    cpp_ids = cpp_allocator.allocate(1)
    py_ids = py_allocator.allocate(1)

    old_cpp_generation = cpp_pool.generation(cpp_ids[0])
    old_py_generation = py_pool.generation(py_ids[0])

    assert old_cpp_generation == old_py_generation

    cpp_allocator.free(cpp_ids)
    py_allocator.free(py_ids)

    cpp_new_ids = cpp_allocator.allocate(1)
    py_new_ids = py_allocator.allocate(1)

    assert cpp_new_ids == py_new_ids

    new_cpp_generation = cpp_pool.generation(cpp_new_ids[0])
    new_py_generation = py_pool.generation(py_new_ids[0])

    assert new_cpp_generation == new_py_generation
    assert new_cpp_generation > old_cpp_generation

    with pytest.raises(RuntimeError):
        cpp_pool.incref(0, old_cpp_generation)

    with pytest.raises(RuntimeError):
        py_pool.incref(0, old_py_generation)

    with pytest.raises(RuntimeError):
        cpp_pool.decref(0, old_cpp_generation)

    with pytest.raises(RuntimeError):
        py_pool.decref(0, old_py_generation)

    with pytest.raises(RuntimeError):
        cpp_pool.ref_count(0, old_cpp_generation)

    with pytest.raises(RuntimeError):
        py_pool.ref_count(0, old_py_generation)

    assert cpp_pool.ref_count(0, new_cpp_generation) == 0
    assert py_pool.ref_count(0, new_py_generation) == 0

    assert_same_state(cpp_pool, cpp_allocator, py_pool, py_allocator)

    cpp_allocator.free(cpp_new_ids)
    py_allocator.free(py_new_ids)


def test_reference_operations_reject_unallocated_block():
    cpp_pool = CppBlockPool(1)
    py_pool = PyBlockPool(1)

    with pytest.raises(RuntimeError):
        cpp_pool.incref(0, 0)

    with pytest.raises(RuntimeError):
        py_pool.incref(0, 0)

    with pytest.raises(RuntimeError):
        cpp_pool.decref(0, 0)

    with pytest.raises(RuntimeError):
        py_pool.decref(0, 0)

    with pytest.raises(RuntimeError):
        cpp_pool.ref_count(0, 0)

    with pytest.raises(RuntimeError):
        py_pool.ref_count(0, 0)


def test_reference_count_overflow_in_python_reference():
    pool = PyBlockPool(1)
    allocator = PyBlockAllocator(pool)

    ids = allocator.allocate(1)
    block_id = ids[0]
    generation = pool.generation(block_id)

    pool.ref_counts[block_id] = UINT32_MAX

    with pytest.raises(RuntimeError):
        pool.incref(block_id, generation)

    assert pool.ref_count(block_id, generation) == UINT32_MAX

    # Restore state for cleanup.
    pool.ref_counts[block_id] = 0
    allocator.free(ids)
