"""M7a: the C++ Runtime and static scheduler through servellm._runtime (SPEC sections 5 and 12, D-037).

No model: sampled tokens are made up. Expected values follow D-037's rules:
- a request needs ceil((prompt + max_new_tokens) / 16) blocks in total;
- its prompt blocks are allocated at admission and the rest are reserved;
- the prefix match is capped at (prompt - 1) // 16 blocks.
"""

import math
import random

import numpy as np
import pytest
from servellm._runtime import Runtime

BLOCK_SIZE = 16
NAMESPACE_HASH = 123456789
STATS_KEYS = {
    "prefix_cache_queries",
    "prefix_cache_hits",
    "reused_tokens",
    "free_blocks",
    "cached_blocks",
    "active_blocks",
    "num_waiting",
    "num_running",
    "num_preemptions",
    "num_evictions",
}


def make_runtime(num_blocks=64, max_model_len=4096, max_num_seqs=8, caching=True) -> Runtime:
    return Runtime(
        num_blocks=num_blocks,
        block_size=BLOCK_SIZE,
        max_model_len=max_model_len,
        max_num_batched_tokens=max(4096, max_model_len),
        max_num_seqs=max_num_seqs,
        namespace_hash=NAMESPACE_HASH,
        enable_prefix_caching=caching,
        enable_reply_caching=False,
    )


def tokens(count: int, start: int = 1000) -> list[int]:
    return list(range(start, start + count))


def run_alone(runtime: Runtime, request_id: int, prompt: list[int]):
    """Admit one request with max_new_tokens=1, run its prefill and finish it."""
    runtime.add_request(request_id, prompt, 1)
    output = runtime.schedule()
    assert output.request_ids.tolist() == [request_id]
    runtime.update([0], [request_id])
    return output


# ---------- add_request ----------


def test_add_request_rejects_invalid_requests():
    runtime = make_runtime(num_blocks=4, max_model_len=100)
    runtime.add_request(1, tokens(5), 4)

    with pytest.raises(ValueError):
        runtime.add_request(1, tokens(5), 4)  # id already known
    with pytest.raises(ValueError):
        runtime.add_request(2, [], 4)  # empty prompt
    with pytest.raises(ValueError):
        runtime.add_request(3, tokens(5), 0)  # max_new_tokens < 1
    with pytest.raises(ValueError):
        runtime.add_request(4, tokens(90), 11)  # 101 tokens > max_model_len 100
    with pytest.raises(ValueError):
        runtime.add_request(5, tokens(60), 10)  # 70 tokens need 5 blocks > 4

    runtime.add_request(6, tokens(60), 4)  # 64 tokens fill exactly 4 blocks
    assert runtime.stats()["num_waiting"] == 2


# ---------- schedule ----------


def test_schedule_when_idle_returns_empty_output():
    output = make_runtime().schedule()

    assert output.request_ids.shape == (0,)
    assert output.input_token_ids.shape == (0,)
    assert output.query_start_loc.tolist() == [0]
    assert output.block_tables.shape == (0, 0)


def test_scheduler_output_dtypes_match_spec_section_6():
    runtime = make_runtime()
    runtime.add_request(1, tokens(20), 4)
    output = runtime.schedule()

    assert output.request_ids.dtype == np.uint64
    assert output.is_prefill.dtype == np.bool_
    for name in (
        "input_token_ids",
        "query_start_loc",
        "positions",
        "num_cached_tokens",
        "context_lens",
        "block_tables",
    ):
        assert getattr(output, name).dtype == np.int32, name
    assert output.slot_mapping.dtype == np.int64


def test_batch_forms_in_arrival_order_up_to_max_num_seqs():
    runtime = make_runtime(max_num_seqs=2)
    for request_id in (10, 11, 12):
        runtime.add_request(request_id, tokens(5, 1000 * request_id), 4)

    output = runtime.schedule()

    assert output.request_ids.tolist() == [10, 11]
    assert output.is_prefill.tolist() == [True, True]
    assert output.query_start_loc.tolist() == [0, 5, 10]
    assert runtime.stats()["num_running"] == 2
    assert runtime.stats()["num_waiting"] == 1


def test_batch_stops_at_first_request_that_does_not_fit():
    runtime = make_runtime(num_blocks=4)
    runtime.add_request(1, tokens(20), 12)  # 32 tokens: 2 blocks
    runtime.add_request(2, tokens(40, 2000), 8)  # 48 tokens: 3 blocks, only 2 left
    runtime.add_request(3, tokens(5, 3000), 3)  # 1 block would fit, but arrival order wins

    output = runtime.schedule()

    assert output.request_ids.tolist() == [1]
    assert runtime.stats()["num_waiting"] == 2


def test_nothing_is_admitted_while_a_batch_runs():
    runtime = make_runtime(max_num_seqs=1)
    runtime.add_request(1, tokens(5), 4)
    runtime.add_request(2, tokens(5, 2000), 4)

    assert runtime.schedule().request_ids.tolist() == [1]
    runtime.update([7], [])
    runtime.add_request(3, tokens(5, 3000), 4)

    decode = runtime.schedule()
    assert decode.request_ids.tolist() == [1]
    assert decode.is_prefill.tolist() == [False]
    runtime.update([8], [1])

    assert runtime.schedule().request_ids.tolist() == [2]


def test_decode_feeds_the_last_sampled_token_and_grows_the_block_table():
    runtime = make_runtime()
    runtime.add_request(1, tokens(16), 4)  # 20 tokens: 1 prompt block + 1 reserved

    prefill = runtime.schedule()
    assert prefill.positions.tolist() == list(range(16))
    assert prefill.block_tables.shape == (1, 1)
    runtime.update([100], [])

    decode = runtime.schedule()
    assert decode.input_token_ids.tolist() == [100]
    assert decode.positions.tolist() == [16]
    assert decode.context_lens.tolist() == [17]
    assert decode.block_tables.shape == (1, 2)
    assert decode.slot_mapping.tolist() == [int(decode.block_tables[0, 1]) * BLOCK_SIZE]


# ---------- prefix caching ----------


def test_shared_prefix_is_reused_after_the_first_request_finishes():
    prefix = tokens(40)
    runtime = make_runtime()
    first = run_alone(runtime, 1, prefix + tokens(5, 5000))

    runtime.add_request(2, prefix + tokens(5, 6000), 1)
    second = runtime.schedule()

    # Blocks 0 and 1 (tokens 0-31) are shared; tokens 32-44 are computed.
    assert second.num_cached_tokens.tolist() == [32]
    assert second.positions.tolist() == list(range(32, 45))
    assert second.context_lens.tolist() == [45]
    assert second.block_tables[0, :2].tolist() == first.block_tables[0, :2].tolist()

    stats = runtime.stats()
    assert stats["prefix_cache_queries"] == 2
    assert stats["prefix_cache_hits"] == 1
    assert stats["reused_tokens"] == 32


def test_fully_cached_prompt_still_computes_its_last_token():
    prompt = tokens(32)  # exactly two blocks
    runtime = make_runtime()
    run_alone(runtime, 1, prompt)

    runtime.add_request(2, prompt, 1)
    output = runtime.schedule()

    # The match is capped at (32 - 1) // 16 = 1 block.
    assert output.num_cached_tokens.tolist() == [16]
    assert output.positions.tolist() == list(range(16, 32))


def test_matched_prefix_survives_suffix_allocation_with_zero_free_blocks():
    # R2: the matched blocks are referenced before the suffix is allocated, so the eviction
    # the suffix needs takes another cached block, not the prefix.
    runtime = make_runtime(num_blocks=5, max_num_seqs=1)
    prefix = tokens(32)
    first = run_alone(runtime, 1, prefix + [7000])  # 3 blocks; blocks 0-1 stay cached
    run_alone(runtime, 2, tokens(32, 3000) + [7001])  # 3 more; free 1, cached 4

    runtime.add_request(3, prefix + tokens(17, 8000), 1)  # 49 tokens: 2 matched + 2 new
    output = runtime.schedule()

    assert output.num_cached_tokens.tolist() == [32]
    assert output.block_tables[0, :2].tolist() == first.block_tables[0, :2].tolist()
    stats = runtime.stats()
    assert stats["free_blocks"] == 0
    assert stats["cached_blocks"] == 1
    assert stats["num_evictions"] == 1


def test_identical_prompts_in_one_batch_register_one_chain():
    # R3: both miss the cache; request 1 registers blocks 0-1, request 2's first block is a
    # duplicate, so its chain stops and none of its blocks are registered.
    prompt = tokens(40)
    runtime = make_runtime(max_num_seqs=2)
    runtime.add_request(1, prompt, 2)
    runtime.add_request(2, prompt, 2)

    batch = runtime.schedule()
    assert batch.num_cached_tokens.tolist() == [0, 0]
    runtime.update([5, 6], [1, 2])

    stats = runtime.stats()
    assert stats["cached_blocks"] == 2
    assert stats["free_blocks"] == 62

    runtime.add_request(3, prompt, 1)
    later = runtime.schedule()
    assert later.num_cached_tokens.tolist() == [32]
    assert later.block_tables[0, :2].tolist() == batch.block_tables[0, :2].tolist()


def test_release_is_tail_first_so_eviction_takes_the_child():
    # R1: request 1's blocks enter the LRU child first, so the eviction request 2 needs takes
    # block 1 and block 0 stays matchable for request 3.
    runtime = make_runtime(num_blocks=4, max_num_seqs=1)
    run_alone(runtime, 1, tokens(40))  # 3 blocks; blocks 0-1 cached, free 2
    run_alone(runtime, 2, tokens(40, 5000))  # needs 3: evicts one cached block

    runtime.add_request(3, tokens(16) + tokens(20, 9000), 1)
    output = runtime.schedule()

    assert output.num_cached_tokens.tolist() == [16]


def test_caching_off_runs_no_lookups():
    prefix = tokens(40)
    runtime = make_runtime(caching=False)
    run_alone(runtime, 1, prefix + tokens(5, 5000))

    runtime.add_request(2, prefix + tokens(5, 6000), 1)
    output = runtime.schedule()

    assert output.num_cached_tokens.tolist() == [0]
    stats = runtime.stats()
    assert stats["prefix_cache_queries"] == 0
    assert stats["prefix_cache_hits"] == 0
    assert stats["reused_tokens"] == 0


# ---------- update and abort ----------


def test_update_rejects_wrong_number_of_sampled_tokens():
    runtime = make_runtime()
    runtime.add_request(1, tokens(5), 4)
    runtime.schedule()

    with pytest.raises(ValueError):
        runtime.update([1, 2], [])


def test_update_rejects_finishing_a_request_that_is_not_running():
    runtime = make_runtime()
    runtime.add_request(1, tokens(5), 4)
    runtime.schedule()

    with pytest.raises(ValueError):
        runtime.update([1], [42])


def test_update_rejects_reaching_max_new_tokens_without_finishing():
    runtime = make_runtime()
    runtime.add_request(1, tokens(5), 1)
    runtime.schedule()

    with pytest.raises(ValueError):
        runtime.update([1], [])


def test_update_needs_exactly_one_preceding_schedule():
    runtime = make_runtime()
    with pytest.raises(RuntimeError):
        runtime.update([], [])

    runtime.add_request(1, tokens(5), 4)
    runtime.schedule()
    runtime.update([1], [])
    with pytest.raises(RuntimeError):
        runtime.update([1], [])


def test_abort_in_each_state():
    runtime = make_runtime(max_num_seqs=1)
    runtime.add_request(1, tokens(5), 4)
    runtime.add_request(2, tokens(5, 2000), 4)
    runtime.schedule()

    runtime.abort(2)  # waiting
    assert runtime.stats()["num_waiting"] == 0

    runtime.abort(1)  # running, with an update pending
    stats = runtime.stats()
    assert stats["num_running"] == 0
    assert stats["active_blocks"] == 0

    runtime.update([5], [])  # the aborted request's slot is ignored
    runtime.abort(99)  # unknown: no-op
    runtime.abort(1)  # already gone: no-op
    assert runtime.schedule().request_ids.shape == (0,)


# ---------- stats ----------


def test_stats_has_the_spec_section_10_keys():
    stats = make_runtime(num_blocks=64).stats()

    assert set(stats) == STATS_KEYS
    assert all(isinstance(value, int) for value in stats.values())
    assert stats["free_blocks"] == 64
    assert stats["active_blocks"] == 0
    assert stats["num_preemptions"] == 0


# ---------- random workload ----------


@pytest.mark.parametrize("seed", range(10))
def test_random_workload_never_runs_out_of_blocks(seed):
    """200 random add/step/abort operations: append_slot never fails, nothing leaks."""
    rng = random.Random(seed)
    num_blocks, max_model_len, max_num_seqs = 24, 256, 4
    runtime = make_runtime(
        num_blocks=num_blocks, max_model_len=max_model_len, max_num_seqs=max_num_seqs
    )
    prefixes = [tokens(32, 1000), tokens(16, 2000), []]
    live: dict[int, list[int]] = {}  # request id -> [outputs so far, max_new_tokens]
    next_id = 0

    def step() -> bool:
        output = runtime.schedule()
        ids = [int(r) for r in output.request_ids]
        if not ids:
            return False
        finished = []
        for request_id in ids:
            live[request_id][0] += 1
            outputs, max_new = live[request_id]
            if outputs == max_new or rng.random() < 0.1:
                finished.append(request_id)
        runtime.update([rng.randrange(100) for _ in ids], finished)
        for request_id in finished:
            del live[request_id]
        return True

    for _ in range(200):
        roll = rng.random()
        if roll < 0.35:
            prompt = rng.choice(prefixes) + tokens(rng.randint(1, 40), rng.randint(3000, 9000))
            max_new = rng.randint(1, 20)
            fits = (
                len(prompt) + max_new <= max_model_len
                and math.ceil((len(prompt) + max_new) / BLOCK_SIZE) <= num_blocks
            )
            if fits:
                runtime.add_request(next_id, prompt, max_new)
                live[next_id] = [0, max_new]
                next_id += 1
        elif roll < 0.9:
            step()
        elif live:
            request_id = rng.choice(list(live))
            runtime.abort(request_id)
            del live[request_id]

        stats = runtime.stats()
        assert stats["free_blocks"] + stats["cached_blocks"] + stats["active_blocks"] == num_blocks
        assert stats["num_running"] <= max_num_seqs

    while live:
        assert step(), "requests left waiting with nothing running"

    stats = runtime.stats()
    assert stats["active_blocks"] == 0
    assert stats["num_waiting"] == 0
    assert stats["num_running"] == 0
