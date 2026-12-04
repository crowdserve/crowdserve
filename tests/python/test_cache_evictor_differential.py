import random

import pytest
from servellm._runtime import CacheEvictor as CppCacheEvictor

from servellm.reference.cache_evictor import CacheEvictor as PyCacheEvictor


def create_pair():
    return CppCacheEvictor(), PyCacheEvictor()


def assert_same_state(cpp, py, num_blocks=32):
    assert cpp.size() == py.size()

    for block_id in range(num_blocks):
        assert cpp.contains(block_id) == py.contains(block_id)


def test_starts_empty():
    cpp, py = create_pair()

    assert cpp.size() == py.size() == 0

    assert cpp.contains(10) is False
    assert py.contains(10) is False


def test_add_and_contains():
    cpp, py = create_pair()

    for block_id in [10, 20, 30]:
        cpp.add(block_id)
        py.add(block_id)

    assert_same_state(cpp, py)

    for block_id in [10, 20, 30]:
        assert cpp.contains(block_id)
        assert py.contains(block_id)

    assert not cpp.contains(40)
    assert not py.contains(40)


def test_duplicate_add_rejected():
    cpp, py = create_pair()

    cpp.add(10)
    py.add(10)

    with pytest.raises(RuntimeError):
        cpp.add(10)

    with pytest.raises(RuntimeError):
        py.add(10)

    assert_same_state(cpp, py)

    assert cpp.pop_lru() == py.pop_lru() == 10


def test_remove_existing_block():
    cpp, py = create_pair()

    for block_id in [10, 20, 30]:
        cpp.add(block_id)
        py.add(block_id)

    cpp.remove(20)
    py.remove(20)

    assert_same_state(cpp, py)

    assert cpp.pop_lru() == py.pop_lru() == 10
    assert cpp.pop_lru() == py.pop_lru() == 30


def test_remove_missing_block_rejected():
    cpp, py = create_pair()

    cpp.add(10)
    py.add(10)

    with pytest.raises(RuntimeError):
        cpp.remove(20)

    with pytest.raises(RuntimeError):
        py.remove(20)

    assert_same_state(cpp, py)

    assert cpp.pop_lru() == py.pop_lru() == 10


def test_pop_lru_order():
    cpp, py = create_pair()

    for block_id in [10, 20, 30]:
        cpp.add(block_id)
        py.add(block_id)

    for expected in [10, 20, 30]:
        assert cpp.pop_lru() == expected
        assert py.pop_lru() == expected

    assert cpp.size() == py.size() == 0


def test_pop_empty_rejected():
    cpp, py = create_pair()

    with pytest.raises(RuntimeError):
        cpp.pop_lru()

    with pytest.raises(RuntimeError):
        py.pop_lru()

    assert_same_state(cpp, py)


def test_remove_and_readd_moves_to_mru():
    cpp, py = create_pair()

    for block_id in [10, 20, 30]:
        cpp.add(block_id)
        py.add(block_id)

    cpp.remove(10)
    py.remove(10)

    cpp.add(10)
    py.add(10)

    assert_same_state(cpp, py)

    for expected in [20, 30, 10]:
        assert cpp.pop_lru() == expected
        assert py.pop_lru() == expected


def test_randomized_differential_operations():
    num_blocks = 32
    num_operations = 200

    for seed in range(10):
        cpp, py = create_pair()

        rng = random.Random(seed)
        model = []

        for _ in range(num_operations):
            action = rng.randrange(4)
            block_id = rng.randrange(num_blocks)

            if action == 0:
                # Add.
                if block_id in model:
                    with pytest.raises(RuntimeError):
                        cpp.add(block_id)

                    with pytest.raises(RuntimeError):
                        py.add(block_id)
                else:
                    cpp.add(block_id)
                    py.add(block_id)
                    model.append(block_id)

            elif action == 1:
                # Remove.
                if block_id not in model:
                    with pytest.raises(RuntimeError):
                        cpp.remove(block_id)

                    with pytest.raises(RuntimeError):
                        py.remove(block_id)
                else:
                    cpp.remove(block_id)
                    py.remove(block_id)
                    model.remove(block_id)

            elif action == 2:
                # Pop LRU.
                if not model:
                    with pytest.raises(RuntimeError):
                        cpp.pop_lru()

                    with pytest.raises(RuntimeError):
                        py.pop_lru()
                else:
                    expected = model.pop(0)

                    assert cpp.pop_lru() == expected
                    assert py.pop_lru() == expected

            else:
                # Contains.
                expected = block_id in model

                assert cpp.contains(block_id) == expected
                assert py.contains(block_id) == expected

            assert_same_state(cpp, py, num_blocks)
