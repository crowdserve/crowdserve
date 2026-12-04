import random
from functools import partial

import pytest
from servellm._runtime import BlockAllocator as CppBlockAllocator
from servellm._runtime import BlockPool as CppBlockPool
from servellm._runtime import PrefixCache as CppPrefixCache

from servellm.reference.allocator import BlockAllocator as PyBlockAllocator
from servellm.reference.allocator import BlockPool as PyBlockPool
from servellm.reference.prefix_cache import PrefixCache as PyPrefixCache

BLOCK_SIZE = 16
ROOT_PARENT_ID = 0xFFFFFFFF


def make_tokens(start: int) -> list[int]:
    return [start + i for i in range(BLOCK_SIZE)]


def concatenate(*blocks: list[int]) -> list[int]:
    result = []

    for block in blocks:
        result.extend(block)

    return result


def create_pair(capacity: int = 8):
    cpp_pool = CppBlockPool(capacity)
    cpp_allocator = CppBlockAllocator(cpp_pool)

    py_pool = PyBlockPool(capacity)
    py_allocator = PyBlockAllocator(py_pool)

    config = ("test-model", "main", "float32", BLOCK_SIZE)

    cpp_namespace = CppPrefixCache.namespace_hash(*config)
    py_namespace = PyPrefixCache.namespace_hash(*config)

    assert cpp_namespace == py_namespace

    cpp_cache = CppPrefixCache(cpp_pool, cpp_namespace)
    py_cache = PyPrefixCache(py_pool, py_namespace)

    return (
        cpp_pool,
        cpp_allocator,
        cpp_cache,
        py_pool,
        py_allocator,
        py_cache,
    )


def run_pair(cpp_operation, py_operation):
    """Run corresponding C++ and Python operations and compare outcomes."""
    cpp_result = None
    py_result = None
    cpp_error = None
    py_error = None

    try:
        cpp_result = cpp_operation()
    except Exception as exc:  # noqa: BLE001
        cpp_error = exc

    try:
        py_result = py_operation()
    except Exception as exc:  # noqa: BLE001
        py_error = exc

    assert type(cpp_error) is type(py_error)

    if cpp_error is None:
        assert cpp_result == py_result
        return cpp_result

    return None


def snapshot_python_cache(cache):
    buckets = {hash_value: list(entries) for hash_value, entries in cache._buckets.items()}

    metadata = cache._metadata.copy()

    return buckets, metadata


def assert_pair_state(
    cpp_pool,
    cpp_allocator,
    cpp_cache,
    py_pool,
    py_allocator,
    py_cache,
):
    assert cpp_pool.capacity() == py_pool.capacity()

    assert cpp_allocator.free_count() == py_allocator.free_count()

    assert cpp_cache.num_entries() == py_cache.num_entries()

    for block_id in range(cpp_pool.capacity()):
        assert cpp_pool.is_allocated(block_id) == py_pool.is_allocated(block_id)

        assert cpp_pool.generation(block_id) == py_pool.generation(block_id)


# --------------------------------------------------
# Existing hashing tests
# --------------------------------------------------


def test_namespace_hash_matches_known_vector():
    result = PyPrefixCache.namespace_hash(
        "test-model",
        "main",
        "float32",
        16,
    )

    assert result == 0x56A9CB1ECFEF88A4


def test_one_block_hash_matches_known_vector():
    pool = PyBlockPool(1)

    namespace = PyPrefixCache.namespace_hash(
        "test-model",
        "main",
        "float32",
        16,
    )

    cache = PyPrefixCache(pool, namespace)

    tokens = list(range(16))
    hashes = cache.block_hashes(tokens)

    assert len(hashes) == 1
    assert hashes[0] == 0x2FBAD70CB03E6DDF


def test_partial_blocks_are_ignored():
    pool = PyBlockPool(1)
    namespace = PyPrefixCache.namespace_hash(
        "test-model",
        "main",
        "float32",
        16,
    )

    cache = PyPrefixCache(pool, namespace)

    assert len(cache.block_hashes([1] * 37)) == 2


def test_incomplete_block_produces_no_hash():
    pool = PyBlockPool(1)
    namespace = PyPrefixCache.namespace_hash(
        "test-model",
        "main",
        "float32",
        16,
    )

    cache = PyPrefixCache(pool, namespace)

    assert cache.block_hashes([1] * 15) == []


def test_cpp_python_namespace_hashes_match():
    config = (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "main",
        "bfloat16",
        16,
    )

    cpp_hash = CppPrefixCache.namespace_hash(*config)
    py_hash = PyPrefixCache.namespace_hash(*config)

    assert cpp_hash == py_hash


def test_cpp_python_block_hashes_match_randomized_inputs():
    config = (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "main",
        "bfloat16",
        16,
    )

    for seed in range(10):
        rng = random.Random(seed)

        cpp_pool = CppBlockPool(1)
        py_pool = PyBlockPool(1)

        cpp_namespace = CppPrefixCache.namespace_hash(*config)
        py_namespace = PyPrefixCache.namespace_hash(*config)

        cpp_cache = CppPrefixCache(cpp_pool, cpp_namespace)
        py_cache = PyPrefixCache(py_pool, py_namespace)

        for _ in range(200):
            token_count = rng.randint(0, 143)

            token_ids = [rng.randrange(151_936) for _ in range(token_count)]

            assert cpp_cache.block_hashes(token_ids) == (py_cache.block_hashes(token_ids))


# --------------------------------------------------
# Registration and matching
# --------------------------------------------------


def test_cpp_python_root_registration_and_matching():
    (
        _,
        cpp_allocator,
        cpp_cache,
        _,
        py_allocator,
        py_cache,
    ) = create_pair()

    cpp_ids = cpp_allocator.allocate(1)
    py_ids = py_allocator.allocate(1)

    assert cpp_ids == py_ids

    tokens = make_tokens(0)

    result = run_pair(
        lambda: cpp_cache.register_block(cpp_ids[0], ROOT_PARENT_ID, 0, tokens),
        lambda: py_cache.register_block(py_ids[0], ROOT_PARENT_ID, 0, tokens),
    )

    assert result is True

    matched = run_pair(
        lambda: cpp_cache.match(tokens),
        lambda: py_cache.match(tokens),
    )

    assert matched == cpp_ids
    assert cpp_cache.num_entries() == 1


def test_cpp_python_two_block_chain():
    (
        cpp_pool,
        cpp_allocator,
        cpp_cache,
        py_pool,
        py_allocator,
        py_cache,
    ) = create_pair()

    cpp_ids = cpp_allocator.allocate(2)
    py_ids = py_allocator.allocate(2)

    assert cpp_ids == py_ids

    parent_tokens = make_tokens(0)
    child_tokens = make_tokens(100)
    prompt = concatenate(parent_tokens, child_tokens)

    run_pair(
        lambda: cpp_cache.register_block(cpp_ids[0], ROOT_PARENT_ID, 0, parent_tokens),
        lambda: py_cache.register_block(py_ids[0], ROOT_PARENT_ID, 0, parent_tokens),
    )

    run_pair(
        lambda: cpp_cache.register_block(
            cpp_ids[1],
            cpp_ids[0],
            cpp_pool.generation(cpp_ids[0]),
            child_tokens,
        ),
        lambda: py_cache.register_block(
            py_ids[1],
            py_ids[0],
            py_pool.generation(py_ids[0]),
            child_tokens,
        ),
    )

    assert cpp_cache.num_entries() == py_cache.num_entries() == 2

    matched = run_pair(
        lambda: cpp_cache.match(prompt),
        lambda: py_cache.match(prompt),
    )

    assert matched == cpp_ids


def test_cpp_python_match_stops_at_first_missing_block():
    (
        _,
        cpp_allocator,
        cpp_cache,
        _,
        py_allocator,
        py_cache,
    ) = create_pair()

    cpp_ids = cpp_allocator.allocate(1)
    py_ids = py_allocator.allocate(1)

    first_tokens = make_tokens(0)
    second_tokens = make_tokens(100)
    prompt = concatenate(first_tokens, second_tokens)

    run_pair(
        lambda: cpp_cache.register_block(cpp_ids[0], ROOT_PARENT_ID, 0, first_tokens),
        lambda: py_cache.register_block(py_ids[0], ROOT_PARENT_ID, 0, first_tokens),
    )

    matched = run_pair(
        lambda: cpp_cache.match(prompt),
        lambda: py_cache.match(prompt),
    )

    assert matched == [cpp_ids[0]]


def test_cpp_python_different_namespaces_never_match():
    (
        cpp_pool,
        cpp_allocator,
        cpp_cache,
        py_pool,
        py_allocator,
        py_cache,
    ) = create_pair()

    ids = cpp_allocator.allocate(1)
    py_ids = py_allocator.allocate(1)

    tokens = make_tokens(0)

    run_pair(
        lambda: cpp_cache.register_block(ids[0], ROOT_PARENT_ID, 0, tokens),
        lambda: py_cache.register_block(py_ids[0], ROOT_PARENT_ID, 0, tokens),
    )

    other_cpp_cache = CppPrefixCache(
        cpp_pool,
        CppPrefixCache.namespace_hash("different-model", "main", "float32", 16),
    )

    other_py_cache = PyPrefixCache(
        py_pool,
        PyPrefixCache.namespace_hash("different-model", "main", "float32", 16),
    )

    assert (
        run_pair(
            lambda: other_cpp_cache.match(tokens),
            lambda: other_py_cache.match(tokens),
        )
        == []
    )


# --------------------------------------------------
# Duplicate registration and unregistration
# --------------------------------------------------


def test_cpp_python_duplicate_registration_returns_false():
    (
        _,
        cpp_allocator,
        cpp_cache,
        _,
        py_allocator,
        py_cache,
    ) = create_pair()

    cpp_ids = cpp_allocator.allocate(2)
    py_ids = py_allocator.allocate(2)

    tokens = make_tokens(0)

    run_pair(
        lambda: cpp_cache.register_block(cpp_ids[0], ROOT_PARENT_ID, 0, tokens),
        lambda: py_cache.register_block(py_ids[0], ROOT_PARENT_ID, 0, tokens),
    )

    buckets_before, metadata_before = snapshot_python_cache(py_cache)

    result = run_pair(
        lambda: cpp_cache.register_block(cpp_ids[1], ROOT_PARENT_ID, 0, tokens),
        lambda: py_cache.register_block(py_ids[1], ROOT_PARENT_ID, 0, tokens),
    )

    assert result is False

    assert cpp_cache.num_entries() == 1
    assert py_cache.num_entries() == 1

    assert snapshot_python_cache(py_cache) == (
        buckets_before,
        metadata_before,
    )

    # The duplicate physical block must not receive a metadata hash.
    assert py_cache._metadata[py_ids[1]] is None


def test_cpp_python_unregister_child_before_parent():
    (
        cpp_pool,
        cpp_allocator,
        cpp_cache,
        py_pool,
        py_allocator,
        py_cache,
    ) = create_pair()

    cpp_ids = cpp_allocator.allocate(2)
    py_ids = py_allocator.allocate(2)

    parent_tokens = make_tokens(0)
    child_tokens = make_tokens(100)

    run_pair(
        lambda: cpp_cache.register_block(cpp_ids[0], ROOT_PARENT_ID, 0, parent_tokens),
        lambda: py_cache.register_block(py_ids[0], ROOT_PARENT_ID, 0, parent_tokens),
    )

    run_pair(
        lambda: cpp_cache.register_block(
            cpp_ids[1],
            cpp_ids[0],
            cpp_pool.generation(cpp_ids[0]),
            child_tokens,
        ),
        lambda: py_cache.register_block(
            py_ids[1],
            py_ids[0],
            py_pool.generation(py_ids[0]),
            child_tokens,
        ),
    )

    run_pair(
        lambda: cpp_cache.unregister_block(cpp_ids[1]),
        lambda: py_cache.unregister_block(py_ids[1]),
    )

    run_pair(
        lambda: cpp_cache.unregister_block(cpp_ids[0]),
        lambda: py_cache.unregister_block(py_ids[0]),
    )

    assert cpp_cache.num_entries() == py_cache.num_entries() == 0
    assert all(slot is None for slot in py_cache._metadata)


# --------------------------------------------------
# Validation and exception mapping
# --------------------------------------------------


@pytest.mark.parametrize(
    ("case", "expected_exception"),
    [
        ("invalid_child", IndexError),
        ("invalid_parent", IndexError),
        ("wrong_token_count", ValueError),
        ("unallocated_child", ValueError),
        ("root_generation", ValueError),
        ("missing_parent", ValueError),
        ("stale_parent", ValueError),
        ("already_registered", ValueError),
    ],
)
def test_cpp_python_registration_exception_mapping(
    case,
    expected_exception,
):
    (
        cpp_pool,
        cpp_allocator,
        cpp_cache,
        _,
        py_allocator,
        py_cache,
    ) = create_pair()

    if case == "invalid_child":
        cpp_allocator.allocate(1)
        py_allocator.allocate(1)

        child_id = cpp_pool.capacity()
        parent_id = ROOT_PARENT_ID
        generation = 0
        tokens = [1] * 15

    elif case == "invalid_parent":
        ids = cpp_allocator.allocate(1)
        py_allocator.allocate(1)

        child_id = ids[0]
        parent_id = cpp_pool.capacity()
        generation = 0
        tokens = [1] * 15

    elif case == "wrong_token_count":
        ids = cpp_allocator.allocate(1)
        py_allocator.allocate(1)

        child_id = ids[0]
        parent_id = ROOT_PARENT_ID
        generation = 0
        tokens = [1] * 15

    elif case == "unallocated_child":
        child_id = 0
        parent_id = ROOT_PARENT_ID
        generation = 0
        tokens = make_tokens(0)

    elif case == "root_generation":
        ids = cpp_allocator.allocate(1)
        py_allocator.allocate(1)

        child_id = ids[0]
        parent_id = ROOT_PARENT_ID
        generation = 1
        tokens = make_tokens(0)

    elif case == "missing_parent":
        ids = cpp_allocator.allocate(2)
        py_allocator.allocate(2)

        child_id = ids[1]
        parent_id = ids[0]
        generation = cpp_pool.generation(parent_id)
        tokens = make_tokens(100)

    elif case == "stale_parent":
        ids = cpp_allocator.allocate(2)
        py_allocator.allocate(2)

        run_pair(
            lambda: cpp_cache.register_block(ids[0], ROOT_PARENT_ID, 0, make_tokens(0)),
            lambda: py_cache.register_block(ids[0], ROOT_PARENT_ID, 0, make_tokens(0)),
        )

        child_id = ids[1]
        parent_id = ids[0]
        generation = cpp_pool.generation(parent_id) + 1
        tokens = make_tokens(100)

    else:  # already_registered
        ids = cpp_allocator.allocate(1)
        py_allocator.allocate(1)

        child_id = ids[0]
        parent_id = ROOT_PARENT_ID
        generation = 0
        tokens = make_tokens(0)

        run_pair(
            lambda: cpp_cache.register_block(child_id, parent_id, generation, tokens),
            lambda: py_cache.register_block(child_id, parent_id, generation, tokens),
        )

    cpp_entries_before = cpp_cache.num_entries()
    py_state_before = snapshot_python_cache(py_cache)

    cpp_error = None
    py_error = None

    try:
        cpp_cache.register_block(child_id, parent_id, generation, tokens)
    except Exception as exc:  # noqa: BLE001
        cpp_error = exc

    try:
        py_cache.register_block(child_id, parent_id, generation, tokens)
    except Exception as exc:  # noqa: BLE001
        py_error = exc

    assert type(cpp_error) is expected_exception
    assert type(py_error) is expected_exception

    # Failed registration must not mutate either Python structure.
    assert snapshot_python_cache(py_cache) == py_state_before

    # The C++ public entry count must also remain unchanged.
    assert cpp_cache.num_entries() == cpp_entries_before


def test_cpp_python_unregistration_exception_mapping():
    (
        cpp_pool,
        _,
        cpp_cache,
        py_pool,
        _,
        py_cache,
    ) = create_pair()

    # Out-of-range ID.
    run_pair(
        lambda: cpp_cache.unregister_block(cpp_pool.capacity()),
        lambda: py_cache.unregister_block(py_pool.capacity()),
    )

    # Valid but unregistered ID.
    run_pair(
        lambda: cpp_cache.unregister_block(0),
        lambda: py_cache.unregister_block(0),
    )

    assert cpp_cache.num_entries() == py_cache.num_entries() == 0


# --------------------------------------------------
# Forced collision in the Python reference
# --------------------------------------------------


def test_python_collision_bucket_skips_wrong_candidate():
    pool = PyBlockPool(2)
    allocator = PyBlockAllocator(pool)

    ids = allocator.allocate(2)

    namespace = PyPrefixCache.namespace_hash("test-model", "main", "float32", 16)

    cache = PyPrefixCache(pool, namespace)

    wrong_tokens = make_tokens(0)
    requested_tokens = make_tokens(100)

    requested_hash = cache.block_hashes(requested_tokens)[0]

    # Inject a candidate with the requested hash but wrong tokens.
    wrong_entry = (
        ids[0],
        tuple(wrong_tokens),
        ROOT_PARENT_ID,
        0,
    )

    cache._buckets[requested_hash] = [wrong_entry]
    cache._metadata[ids[0]] = requested_hash

    # Register the correct candidate under that same hash.
    assert cache.register_block(
        ids[1],
        ROOT_PARENT_ID,
        0,
        requested_tokens,
    )

    assert len(cache._buckets[requested_hash]) == 2

    # Matching must skip the first candidate and accept the second.
    assert cache.match(requested_tokens) == [ids[1]]


# --------------------------------------------------
# Randomized C++/Python differential workload
# --------------------------------------------------


def build_registered_chain(tip, registered):
    chain = []
    current = tip

    while current != ROOT_PARENT_ID:
        parent_id, _, tokens = registered[current]

        chain.append((current, tokens))
        current = parent_id

    chain.reverse()

    block_ids = [block_id for block_id, _ in chain]
    prompt = concatenate(*(tokens for _, tokens in chain))

    return block_ids, prompt


def test_cpp_python_randomized_prefix_cache_operations():
    for seed in range(10):
        rng = random.Random(seed)

        (
            cpp_pool,
            cpp_allocator,
            cpp_cache,
            py_pool,
            py_allocator,
            py_cache,
        ) = create_pair(capacity=32)

        cpp_ids = cpp_allocator.allocate(32)
        py_ids = py_allocator.allocate(32)

        assert cpp_ids == py_ids

        # block_id -> (parent_id, parent_generation, token_ids)
        registered = {}

        for _ in range(200):
            choice = rng.random()

            unregistered_ids = [block_id for block_id in cpp_ids if block_id not in registered]

            registered_parent_ids = list(registered)

            if choice < 0.45 and unregistered_ids:
                # Register a new block.
                child_id = rng.choice(unregistered_ids)

                # Sometimes try an identical entry to exercise False.
                if registered and rng.random() < 0.2:
                    parent_id, parent_generation, tokens = rng.choice(list(registered.values()))
                else:
                    parent_id = (
                        ROOT_PARENT_ID
                        if not registered_parent_ids or rng.random() < 0.35
                        else rng.choice(registered_parent_ids)
                    )

                    parent_generation = (
                        0 if parent_id == ROOT_PARENT_ID else cpp_pool.generation(parent_id)
                    )

                    tokens = [rng.randrange(151_936) for _ in range(BLOCK_SIZE)]

                result = run_pair(
                    partial(
                        cpp_cache.register_block,
                        child_id,
                        parent_id,
                        parent_generation,
                        tokens,
                    ),
                    partial(
                        py_cache.register_block,
                        child_id,
                        parent_id,
                        parent_generation,
                        tokens,
                    ),
                )

                if result:
                    registered[child_id] = (
                        parent_id,
                        parent_generation,
                        tuple(tokens),
                    )

            elif choice < 0.65:
                # Try an invalid registration with the wrong token count.
                if unregistered_ids:
                    child_id = rng.choice(unregistered_ids)

                    run_pair(
                        partial(
                            cpp_cache.register_block,
                            child_id,
                            ROOT_PARENT_ID,
                            0,
                            [1] * 15,
                        ),
                        partial(
                            py_cache.register_block,
                            child_id,
                            ROOT_PARENT_ID,
                            0,
                            [1] * 15,
                        ),
                    )

            elif choice < 0.82 and registered:
                # Unregister a leaf only. Descendants must go first.
                parents_in_use = {
                    parent_id
                    for parent_id, _, _ in registered.values()
                    if parent_id != ROOT_PARENT_ID
                }

                leaves = [block_id for block_id in registered if block_id not in parents_in_use]

                if leaves:
                    victim = rng.choice(leaves)

                    run_pair(
                        partial(cpp_cache.unregister_block, victim),
                        partial(py_cache.unregister_block, victim),
                    )

                    del registered[victim]

            else:
                # Match a randomly selected registered chain.
                if registered:
                    tip = rng.choice(list(registered))
                    expected_ids, prompt = build_registered_chain(tip, registered)
                else:
                    expected_ids = []
                    prompt = [rng.randrange(151_936) for _ in range(BLOCK_SIZE)]

                matched = run_pair(
                    partial(cpp_cache.match, prompt),
                    partial(py_cache.match, prompt),
                )

                assert matched == expected_ids

            assert_pair_state(
                cpp_pool,
                cpp_allocator,
                cpp_cache,
                py_pool,
                py_allocator,
                py_cache,
            )

            # Every registered block must have a metadata hash.
            for block_id in cpp_ids:
                assert (py_cache._metadata[block_id] is not None) == (block_id in registered)


def test_cpp_python_is_registered_tracks_registration_lifecycle():
    (
        _,
        cpp_allocator,
        cpp_cache,
        _,
        py_allocator,
        py_cache,
    ) = create_pair()

    cpp_ids = cpp_allocator.allocate(1)
    py_ids = py_allocator.allocate(1)

    assert cpp_ids == py_ids

    block_id = cpp_ids[0]
    tokens = make_tokens(0)

    # Before registration.
    assert (
        run_pair(
            lambda: cpp_cache.is_registered(block_id),
            lambda: py_cache.is_registered(block_id),
        )
        is False
    )

    # Register the block.
    run_pair(
        lambda: cpp_cache.register_block(block_id, ROOT_PARENT_ID, 0, tokens),
        lambda: py_cache.register_block(block_id, ROOT_PARENT_ID, 0, tokens),
    )

    assert (
        run_pair(
            lambda: cpp_cache.is_registered(block_id),
            lambda: py_cache.is_registered(block_id),
        )
        is True
    )

    # Unregister the block.
    run_pair(
        lambda: cpp_cache.unregister_block(block_id),
        lambda: py_cache.unregister_block(block_id),
    )

    assert (
        run_pair(
            lambda: cpp_cache.is_registered(block_id),
            lambda: py_cache.is_registered(block_id),
        )
        is False
    )


def test_cpp_python_is_registered_rejects_out_of_range_id():
    (
        cpp_pool,
        _,
        cpp_cache,
        py_pool,
        _,
        py_cache,
    ) = create_pair()

    result = run_pair(
        lambda: cpp_cache.is_registered(cpp_pool.capacity()),
        lambda: py_cache.is_registered(py_pool.capacity()),
    )

    assert result is None
    assert cpp_cache.num_entries() == py_cache.num_entries() == 0
