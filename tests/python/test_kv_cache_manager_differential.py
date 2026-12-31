import random

import pytest
from crowdserve._runtime import BlockAllocator as CppBlockAllocator
from crowdserve._runtime import BlockPool as CppBlockPool
from crowdserve._runtime import CacheEvictor as CppCacheEvictor
from crowdserve._runtime import KVCacheManager as CppKVCacheManager
from crowdserve._runtime import PrefixCache as CppPrefixCache

from crowdserve.reference.allocator import BlockAllocator as PyBlockAllocator
from crowdserve.reference.allocator import BlockPool as PyBlockPool
from crowdserve.reference.cache_evictor import CacheEvictor as PyCacheEvictor
from crowdserve.reference.kv_cache_manager import KVCacheManager as PyKVCacheManager
from crowdserve.reference.prefix_cache import PrefixCache as PyPrefixCache

BLOCK_SIZE = 16
NAMESPACE_HASH = 123456789
EXPECTED_ERRORS = (RuntimeError, ValueError, IndexError, OverflowError)


def make_tokens(count: int, start: int = 0) -> list[int]:
    return [start + i for i in range(count)]


class Side:
    def __init__(self, pool, allocator, prefix_cache, evictor, manager):
        self.pool = pool
        self.allocator = allocator
        self.prefix_cache = prefix_cache
        self.evictor = evictor
        self.manager = manager


def make_cpp(capacity: int, reply_caching: bool = False) -> Side:
    pool = CppBlockPool(capacity)
    allocator = CppBlockAllocator(pool)
    prefix_cache = CppPrefixCache(pool, NAMESPACE_HASH)
    evictor = CppCacheEvictor()
    manager = CppKVCacheManager(pool, allocator, prefix_cache, evictor, BLOCK_SIZE, reply_caching)
    return Side(pool, allocator, prefix_cache, evictor, manager)


def make_py(capacity: int, reply_caching: bool = False) -> Side:
    pool = PyBlockPool(capacity)
    allocator = PyBlockAllocator(pool)
    prefix_cache = PyPrefixCache(pool, NAMESPACE_HASH)
    evictor = PyCacheEvictor()
    manager = PyKVCacheManager(pool, allocator, prefix_cache, evictor, BLOCK_SIZE, reply_caching)
    return Side(pool, allocator, prefix_cache, evictor, manager)


def snapshot(side: Side) -> dict:
    blocks = []

    for block_id in range(side.pool.capacity()):
        allocated = side.pool.is_allocated(block_id)
        generation = side.pool.generation(block_id)
        blocks.append(
            (
                allocated,
                generation,
                side.pool.ref_count(block_id, generation) if allocated else None,
                side.prefix_cache.is_registered(block_id),
                side.evictor.contains(block_id),
            )
        )

    return {
        "blocks": blocks,
        "free_count": side.allocator.free_count(),
        "cached": side.manager.num_cached_blocks(),
        "evictor_size": side.evictor.size(),
        "entries": side.prefix_cache.num_entries(),
    }


class Pair:
    """Runs every manager call on the C++ runtime and the Python reference."""

    def __init__(self, capacity: int = 8, reply_caching: bool = False):
        self.cpp = make_cpp(capacity, reply_caching)
        self.py = make_py(capacity, reply_caching)
        self.request_ids: set[int] = set()

    def call(self, name: str, *args):
        results = []

        for side in (self.cpp, self.py):
            try:
                results.append(("ok", getattr(side.manager, name)(*args)))
            except EXPECTED_ERRORS as exc:
                results.append(("error", type(exc)))

        assert results[0] == results[1], f"{name}{args}: {results}"
        self.assert_same_state()

        return results[0][1]

    def expect_error(self, error_type, name: str, *args):
        before = snapshot(self.cpp)
        result = self.call(name, *args)

        assert result is error_type, f"{name}{args} returned {result}"
        assert snapshot(self.cpp) == before

    def assert_same_state(self):
        assert snapshot(self.cpp) == snapshot(self.py)

        for request_id in self.request_ids:
            assert self.cpp.manager.block_table(request_id) == self.py.manager.block_table(
                request_id
            )

    def match(self, tokens: list[int]) -> list[int]:
        cpp_match = self.cpp.prefix_cache.match(tokens)
        assert cpp_match == self.py.prefix_cache.match(tokens)
        return cpp_match

    def admit(
        self,
        request_id: int,
        prompt: list[int],
        cached: list[int] | None = None,
        num_prompt_tokens: int | None = None,
    ):
        result = self.call(
            "allocate_for_prefill", request_id, prompt, cached or [], num_prompt_tokens
        )

        if result is True:
            self.request_ids.add(request_id)

        return result

    def release(self, request_id: int):
        self.request_ids.discard(request_id)
        self.call("free_request", request_id)

    def ref_count(self, block_id: int) -> int:
        generation = self.cpp.pool.generation(block_id)
        return self.cpp.pool.ref_count(block_id, generation)


def test_allocation_and_release_by_state():
    pair = Pair(4)
    prompt = make_tokens(17)

    assert pair.admit(1, prompt) is True
    table = pair.cpp.manager.block_table(1)
    assert len(table) == 2

    pair.call("register_completed_blocks", 1, 17)
    assert pair.cpp.prefix_cache.is_registered(table[0])
    assert not pair.cpp.prefix_cache.is_registered(table[1])
    assert pair.ref_count(table[0]) == 1

    pair.release(1)

    assert pair.cpp.evictor.contains(table[0])
    assert pair.cpp.pool.is_allocated(table[0])
    assert pair.ref_count(table[0]) == 0
    assert not pair.cpp.pool.is_allocated(table[1])
    assert pair.cpp.manager.num_cached_blocks() == 1
    assert pair.cpp.allocator.free_count() == 3


def test_shared_prefix_activation_and_reference_counts():
    pair = Pair(6)
    prompt = make_tokens(33)

    assert pair.admit(1, prompt) is True
    pair.call("register_completed_blocks", 1, 33)
    first_table = pair.cpp.manager.block_table(1)

    cached = pair.match(prompt)
    assert cached == first_table[:2]

    assert pair.admit(2, prompt, cached) is True
    second_table = pair.cpp.manager.block_table(2)
    assert second_table[:2] == cached
    assert pair.ref_count(cached[0]) == 2
    assert pair.ref_count(cached[1]) == 2

    pair.release(1)
    assert pair.ref_count(cached[0]) == 1
    assert not pair.cpp.evictor.contains(cached[0])

    pair.release(2)
    assert pair.cpp.evictor.contains(cached[0])
    assert pair.cpp.evictor.contains(cached[1])

    assert pair.admit(3, prompt, cached) is True
    assert not pair.cpp.evictor.contains(cached[0])
    assert pair.ref_count(cached[0]) == 1
    pair.release(3)


def test_tail_first_release_and_lru_eviction_order():
    pair = Pair(4)
    parent = make_tokens(16)
    prompt_a = parent + make_tokens(17, 100)
    prompt_b = parent + make_tokens(17, 200)

    assert pair.admit(1, prompt_a) is True
    pair.call("register_completed_blocks", 1, len(prompt_a))
    table_a = pair.cpp.manager.block_table(1)
    pair.release(1)

    cached = pair.match(prompt_b)
    assert cached == [table_a[0]]
    assert pair.admit(2, prompt_b, cached) is True
    pair.call("register_completed_blocks", 2, len(prompt_b))
    table_b = pair.cpp.manager.block_table(2)
    pair.release(2)

    parent_id = table_a[0]
    child_a = table_a[1]
    child_b = table_b[1]

    for block_id in (child_a, child_b, parent_id):
        assert pair.cpp.evictor.contains(block_id)

    assert pair.admit(3, make_tokens(16, 900)) is True
    assert pair.cpp.manager.num_cached_blocks() == 3

    assert pair.admit(4, make_tokens(16, 950)) is True
    assert not pair.cpp.prefix_cache.is_registered(child_a)
    assert pair.cpp.prefix_cache.is_registered(child_b)

    assert pair.admit(5, make_tokens(16, 980)) is True
    assert not pair.cpp.prefix_cache.is_registered(child_b)
    assert pair.cpp.prefix_cache.is_registered(parent_id)
    assert pair.match(prompt_a) == [parent_id]


def test_failed_allocation_changes_nothing():
    pair = Pair(2)

    assert pair.admit(1, make_tokens(16, 100)) is True
    cached_id = pair.cpp.manager.block_table(1)[0]
    pair.call("register_completed_blocks", 1, 16)
    pair.release(1)

    assert pair.admit(2, make_tokens(16, 1000)) is True
    before = snapshot(pair.cpp)

    assert pair.call("can_allocate", 2) is False
    assert pair.admit(3, make_tokens(32, 2000)) is False

    assert snapshot(pair.cpp) == before
    assert pair.cpp.evictor.contains(cached_id)
    assert pair.cpp.prefix_cache.is_registered(cached_id)
    pair.expect_error(RuntimeError, "block_table", 3)


def test_duplicate_registration_stops_remaining_chain():
    pair = Pair(8)
    prompt = make_tokens(48)

    assert pair.admit(1, prompt) is True
    assert pair.admit(2, prompt) is True

    pair.call("register_completed_blocks", 1, 48)
    pair.call("register_completed_blocks", 2, 48)

    first = pair.cpp.manager.block_table(1)
    second = pair.cpp.manager.block_table(2)

    assert all(pair.cpp.prefix_cache.is_registered(block_id) for block_id in first)
    assert not any(pair.cpp.prefix_cache.is_registered(block_id) for block_id in second)

    pair.call("register_completed_blocks", 2, 48)
    assert not any(pair.cpp.prefix_cache.is_registered(block_id) for block_id in second)

    pair.release(2)
    for block_id in second:
        assert not pair.cpp.pool.is_allocated(block_id)
    pair.release(1)


def test_append_slot_allocates_at_block_boundary_and_reports_no_capacity():
    pair = Pair(2)
    prompt = make_tokens(16)

    assert pair.admit(1, prompt) is True
    assert len(pair.cpp.manager.block_table(1)) == 1

    assert pair.call("append_slot", 1) is True
    assert len(pair.cpp.manager.block_table(1)) == 1

    pair.call("register_completed_blocks", 1, 16)
    assert pair.call("append_slot", 1) is True
    assert len(pair.cpp.manager.block_table(1)) == 2

    pair.call("register_completed_blocks", 1, 32)
    before = snapshot(pair.cpp)
    assert pair.call("append_slot", 1) is False
    assert snapshot(pair.cpp) == before

    pair.release(1)


def test_append_slot_evicts_one_cached_block_when_free_list_is_empty():
    pair = Pair(2)

    assert pair.admit(1, make_tokens(16, 500)) is True
    cached_id = pair.cpp.manager.block_table(1)[0]
    pair.call("register_completed_blocks", 1, 16)
    pair.release(1)

    assert pair.admit(2, make_tokens(16)) is True
    pair.call("register_completed_blocks", 2, 16)
    assert pair.cpp.allocator.free_count() == 0

    assert pair.call("append_slot", 2) is True
    assert not pair.cpp.prefix_cache.is_registered(cached_id)
    assert pair.cpp.manager.block_table(2)[1] == cached_id
    pair.release(2)


def test_invalid_block_size_rejected_by_both():
    for factory in (CppKVCacheManager, PyKVCacheManager):
        side = make_cpp(2) if factory is CppKVCacheManager else make_py(2)
        with pytest.raises(ValueError):
            factory(side.pool, side.allocator, side.prefix_cache, side.evictor, 8)


def test_num_prompt_tokens_limits_registration():
    pair = Pair(8)
    tokens = make_tokens(48)

    assert pair.call("allocate_for_prefill", 1, tokens, [], 40) is True
    pair.request_ids.add(1)
    pair.call("register_completed_blocks", 1, 48)

    table = pair.cpp.manager.block_table(1)
    registered = [pair.cpp.prefix_cache.is_registered(block_id) for block_id in table]
    assert registered == [True, True, False]

    pair.expect_error(ValueError, "allocate_for_prefill", 2, tokens, [], 49)
    pair.expect_error(RuntimeError, "allocate_for_prefill", 1, tokens, [], 49)
    pair.release(1)


def registered(pair: Pair, request_id: int) -> list[bool]:
    table = pair.cpp.manager.block_table(request_id)
    return [pair.cpp.prefix_cache.is_registered(block_id) for block_id in table]


def decode(pair: Pair, request_id: int, computed: int, token: int):
    pair.call("append_token", request_id, token)
    assert pair.call("append_slot", request_id) is True
    pair.call("register_completed_blocks", request_id, computed + 1)


@pytest.mark.parametrize("reply_caching", [False, True])
def test_blocks_with_generated_tokens_are_registered_once_computed(reply_caching):
    pair = Pair(8, reply_caching)
    prompt = make_tokens(20)
    reply = make_tokens(29, 500)

    assert pair.admit(1, prompt) is True
    pair.call("register_completed_blocks", 1, 20)
    assert registered(pair, 1) == [True, False]

    for i, token in enumerate(reply[:11]):
        decode(pair, 1, 20 + i, token)
    assert registered(pair, 1) == [True, False]

    decode(pair, 1, 31, reply[11])
    assert registered(pair, 1) == [True, reply_caching]

    for i, token in enumerate(reply[12:27]):
        decode(pair, 1, 32 + i, token)
    pair.call("append_token", 1, reply[27])
    assert registered(pair, 1) == [True, reply_caching, False]

    pair.release(1)
    history = prompt + reply
    assert len(pair.match(history)) == (2 if reply_caching else 1)


@pytest.mark.parametrize("reply_caching", [False, True])
def test_known_tokens_without_kv_are_not_registered(reply_caching):
    pair = Pair(8, reply_caching)
    assert pair.admit(1, make_tokens(48)) is True
    for computed, expected in ((16, 1), (31, 1), (32, 2), (47, 2), (48, 3)):
        pair.call("register_completed_blocks", 1, computed)
        assert sum(registered(pair, 1)) == expected


def test_resumed_tokens_are_registered_only_with_reply_caching():
    for reply_caching in (False, True):
        pair = Pair(8, reply_caching)
        assert pair.admit(1, make_tokens(48), None, 20) is True
        pair.call("register_completed_blocks", 1, 48)
        assert registered(pair, 1) == [True, reply_caching, reply_caching]


def test_duplicate_reply_stops_the_chain():
    pair = Pair(8, True)
    prompt = make_tokens(16)
    for request_id in (1, 2):
        assert pair.admit(request_id, prompt) is True
    for request_id in (1, 2):
        pair.call("register_completed_blocks", request_id, 16)
        for i, token in enumerate(make_tokens(16, 700)):
            decode(pair, request_id, 16 + i, token)

    assert registered(pair, 1) == [True, True]
    assert registered(pair, 2) == [False, False]
    pair.release(2)
    pair.release(1)


def test_append_token_errors():
    pair = Pair(4, True)
    pair.expect_error(RuntimeError, "append_token", 9, 1)

    assert pair.admit(1, make_tokens(5)) is True
    pair.expect_error(RuntimeError, "append_token", 1, 7)
    pair.call("register_completed_blocks", 1, 5)
    assert pair.call("append_token", 1, 7) is None
    pair.expect_error(RuntimeError, "append_token", 1, 8)
    pair.release(1)


def test_unknown_requests_and_invalid_inputs():
    pair = Pair(4)

    for name, args in (
        ("register_completed_blocks", (99, 0)),
        ("append_slot", (99,)),
        ("free_request", (99,)),
        ("block_table", (99,)),
    ):
        pair.expect_error(RuntimeError, name, *args)

    assert pair.admit(1, make_tokens(17)) is True
    pair.expect_error(RuntimeError, "allocate_for_prefill", 1, make_tokens(17), [])

    pair.call("register_completed_blocks", 1, 17)
    pair.expect_error(ValueError, "register_completed_blocks", 1, 16)
    pair.expect_error(ValueError, "register_completed_blocks", 1, 33)

    cached = pair.match(make_tokens(17))
    assert len(cached) == 1

    pair.expect_error(ValueError, "allocate_for_prefill", 2, make_tokens(16), cached)
    pair.expect_error(ValueError, "allocate_for_prefill", 2, make_tokens(33), cached + cached)

    unregistered = pair.cpp.manager.block_table(1)[1]
    pair.expect_error(RuntimeError, "allocate_for_prefill", 2, make_tokens(33), [unregistered])
    pair.expect_error(IndexError, "allocate_for_prefill", 2, make_tokens(33), [4])

    pair.release(1)


def run_random_replies(reply_caching: bool) -> int:
    reused = 0
    for seed in range(10):
        rng = random.Random(seed)
        pair = Pair(12, reply_caching)
        live: dict[int, list[int]] = {}
        finished = [make_tokens(20), make_tokens(16, 300)]

        for step in range(200):
            action = rng.random()
            if action < 0.15 or not live:
                history = rng.choice(finished[-3:])
                prompt = history[: rng.randint(len(history) // 2, len(history))] + make_tokens(
                    rng.randint(1, 9), 1000 + 10 * rng.randrange(5)
                )
                cached = pair.match(prompt)[: (len(prompt) - 1) // BLOCK_SIZE]
                if pair.admit(step, prompt, cached) is True:
                    pair.call("register_completed_blocks", step, len(prompt))
                    live[step] = prompt
                    reused += len(cached)
            elif action < 0.93:
                request_id = rng.choice(sorted(live))
                tokens = live[request_id]
                if pair.call("append_slot", request_id) is True:
                    tokens.append(rng.randrange(3))
                    pair.call("append_token", request_id, tokens[-1])
                    pair.call("register_completed_blocks", request_id, len(tokens))
                else:
                    pair.release(request_id)
                    finished.append(live.pop(request_id))
            else:
                request_id = rng.choice(sorted(live))
                pair.release(request_id)
                finished.append(live.pop(request_id))

        for request_id in sorted(live):
            pair.release(request_id)
        assert all(not block[2] for block in snapshot(pair.cpp)["blocks"])
    return reused


def test_randomized_replies():
    without, with_replies = run_random_replies(False), run_random_replies(True)
    assert 0 < without < with_replies


def test_randomized_differential_lifecycle():
    num_blocks = 10
    num_operations = 200
    prompt_templates = [
        make_tokens(16 * k + extra, start)
        for k, extra, start in (
            (1, 3, 0),
            (2, 1, 0),
            (2, 5, 1000),
            (1, 0, 2000),
            (3, 2, 0),
        )
    ]

    for seed in range(10):
        rng = random.Random(seed)
        pair = Pair(num_blocks)
        computed: dict[int, int] = {}
        prompts: dict[int, list[int]] = {}
        next_request_id = 1

        for _ in range(num_operations):
            action = rng.randrange(4)

            if action == 0 or not pair.request_ids:
                prompt = list(rng.choice(prompt_templates))
                cached = pair.match(prompt)
                cached = cached[: (len(prompt) - 1) // BLOCK_SIZE]

                limit = rng.choice([None, rng.randint(0, len(prompt))])
                if pair.admit(next_request_id, prompt, cached, limit) is True:
                    computed[next_request_id] = len(cached) * BLOCK_SIZE
                    prompts[next_request_id] = prompt
                next_request_id += 1

            elif action == 1:
                request_id = rng.choice(sorted(pair.request_ids))
                table_tokens = len(pair.cpp.manager.block_table(request_id)) * BLOCK_SIZE
                target = min(table_tokens, max(len(prompts[request_id]), computed[request_id] + 1))
                pair.call("register_completed_blocks", request_id, target)
                computed[request_id] = target

            elif action == 2:
                request_id = rng.choice(sorted(pair.request_ids))
                pair.call("append_slot", request_id)

            else:
                request_id = rng.choice(sorted(pair.request_ids))
                pair.release(request_id)
                del computed[request_id]
                del prompts[request_id]

            state = snapshot(pair.cpp)
            active = sum(1 for block in state["blocks"] if block[2])
            assert state["free_count"] + state["cached"] + active == num_blocks

        for request_id in sorted(pair.request_ids):
            pair.release(request_id)

        final = snapshot(pair.cpp)
        assert all(not block[2] for block in final["blocks"])
