import random

import numpy as np
import pytest
from crowdserve._runtime import Runtime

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


def make_runtime(
    num_blocks=64,
    max_model_len=4096,
    max_num_seqs=8,
    caching=True,
    token_budget=None,
    reply_caching=False,
) -> Runtime:
    return Runtime(
        num_blocks=num_blocks,
        block_size=BLOCK_SIZE,
        max_model_len=max_model_len,
        max_num_batched_tokens=token_budget or max(4096, max_model_len),
        max_num_seqs=max_num_seqs,
        namespace_hash=NAMESPACE_HASH,
        enable_prefix_caching=caching,
        enable_reply_caching=reply_caching,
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


def test_add_request_rejects_invalid_requests():
    runtime = make_runtime(num_blocks=4, max_model_len=100)
    runtime.add_request(1, tokens(5), 4)

    with pytest.raises(ValueError):
        runtime.add_request(1, tokens(5), 4)
    with pytest.raises(ValueError):
        runtime.add_request(2, [], 4)
    with pytest.raises(ValueError):
        runtime.add_request(3, tokens(5), 0)
    with pytest.raises(ValueError):
        runtime.add_request(4, tokens(90), 11)
    with pytest.raises(ValueError):
        runtime.add_request(5, tokens(60), 10)

    runtime.add_request(6, tokens(60), 4)
    assert runtime.stats()["num_waiting"] == 2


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


def test_admission_in_arrival_order_up_to_max_num_seqs():
    runtime = make_runtime(max_num_seqs=2)
    for request_id in (10, 11, 12):
        runtime.add_request(request_id, tokens(5, 1000 * request_id), 4)

    output = runtime.schedule()

    assert output.request_ids.tolist() == [10, 11]
    assert output.is_prefill.tolist() == [True, True]
    assert output.query_start_loc.tolist() == [0, 5, 10]
    assert runtime.stats()["num_running"] == 2
    assert runtime.stats()["num_waiting"] == 1


def test_admission_stops_at_the_first_request_that_does_not_fit():
    runtime = make_runtime(num_blocks=4)
    runtime.add_request(1, tokens(20), 12)
    runtime.add_request(2, tokens(40, 2000), 8)
    runtime.add_request(3, tokens(5, 3000), 3)

    output = runtime.schedule()

    assert output.request_ids.tolist() == [1]
    assert runtime.stats()["num_waiting"] == 2


def test_new_requests_join_the_next_step():
    runtime = make_runtime(max_num_seqs=2)
    runtime.add_request(1, tokens(5), 4)
    assert runtime.schedule().request_ids.tolist() == [1]
    runtime.update([7], [])

    runtime.add_request(2, tokens(5, 2000), 4)
    runtime.add_request(3, tokens(5, 3000), 4)
    mixed = runtime.schedule()

    assert mixed.request_ids.tolist() == [1, 2]
    assert mixed.is_prefill.tolist() == [False, True]
    assert mixed.query_start_loc.tolist() == [0, 1, 6]
    runtime.update([8, 9], [1])

    after = runtime.schedule()
    assert after.request_ids.tolist() == [2, 3]
    assert after.is_prefill.tolist() == [False, True]


def test_token_budget_counts_decodes_and_uncached_suffixes():
    runtime = make_runtime(max_model_len=40, token_budget=40)
    runtime.add_request(1, tokens(10), 4)
    runtime.schedule()
    runtime.update([1], [])

    runtime.add_request(2, tokens(30, 2000), 4)
    runtime.add_request(3, tokens(10, 3000), 4)
    runtime.add_request(4, tokens(9, 4000), 4)

    output = runtime.schedule()
    assert output.request_ids.tolist() == [1, 2]
    assert len(output.input_token_ids) == 31
    runtime.update([2, 2], [])

    output = runtime.schedule()
    assert output.request_ids.tolist() == [1, 2, 3, 4]
    assert len(output.input_token_ids) == 21


def advance(runtime: Runtime, token: int = 1):
    output = runtime.schedule()
    runtime.update([token] * len(output.request_ids), [])
    return output


def test_newest_request_is_preempted_and_resumes_with_its_outputs():
    runtime = make_runtime(num_blocks=4)
    runtime.add_request(1, tokens(16), 33)
    runtime.add_request(2, tokens(16, 2000), 33)
    runtime.add_request(3, tokens(5, 3000), 4)

    first = runtime.schedule()
    assert first.request_ids.tolist() == [1, 2, 3]
    runtime.update([1, 1, 1], [3])
    for step in range(16):
        assert advance(runtime, 100 + step).request_ids.tolist() == [1, 2]
    assert runtime.stats()["num_preemptions"] == 0

    runtime.add_request(4, tokens(5, 4000), 1)
    squeezed = advance(runtime, 200)
    stats = runtime.stats()
    assert squeezed.request_ids.tolist() == [1]
    assert stats["num_preemptions"] == 1
    assert stats["num_waiting"] == 2
    assert stats["cached_blocks"] == 1
    assert stats["free_blocks"] == 0

    blocked = runtime.schedule()
    assert blocked.request_ids.tolist() == [1]
    runtime.update([201], [1])

    resumed = runtime.schedule()
    assert resumed.request_ids.tolist() == [2, 4]
    assert resumed.is_prefill.tolist() == [True, True]
    assert resumed.num_cached_tokens.tolist() == [16, 0]
    assert resumed.positions.tolist() == [*range(16, 33), *range(5)]
    assert resumed.input_token_ids.tolist()[:17] == [1, *range(100, 116)]
    runtime.update([5, 6], [4])

    decode = runtime.schedule()
    assert decode.request_ids.tolist() == [2]
    assert decode.input_token_ids.tolist() == [5]
    assert decode.positions.tolist() == [33]


def test_generated_tokens_are_not_registered_after_a_resume():
    runtime = make_runtime(num_blocks=4)
    prompts = {1: tokens(16), 2: tokens(16, 2000)}
    for request_id, prompt in prompts.items():
        runtime.add_request(request_id, prompt, 40)

    for _ in range(17):
        advance(runtime, 9)
    assert advance(runtime, 9).request_ids.tolist() == [1]
    runtime.schedule()
    runtime.update([9], [1])

    assert runtime.schedule().request_ids.tolist() == [2]
    runtime.update([9], [2])

    runtime.add_request(3, prompts[2] + [9] * 17, 1)
    assert runtime.schedule().num_cached_tokens.tolist() == [16]


def test_request_can_preempt_itself():
    runtime = make_runtime(num_blocks=3)
    runtime.add_request(1, tokens(17), 10)
    runtime.add_request(2, tokens(16, 2000), 10)

    assert runtime.schedule().request_ids.tolist() == [1, 2]
    runtime.update([1, 1], [])

    output = runtime.schedule()
    assert output.request_ids.tolist() == [1]
    assert runtime.stats()["num_preemptions"] == 1
    assert runtime.stats()["num_waiting"] == 1


def test_two_victims_resume_in_admission_order_and_nothing_is_admitted():
    runtime = make_runtime(num_blocks=4)
    runtime.add_request(1, tokens(32), 20)
    runtime.add_request(2, tokens(16, 2000), 20)
    runtime.add_request(3, tokens(16, 3000), 20)
    assert runtime.schedule().request_ids.tolist() == [1, 2, 3]
    runtime.update([1, 1, 1], [])
    runtime.add_request(4, tokens(2, 4000), 1)

    output = runtime.schedule()
    assert output.request_ids.tolist() == [1]
    assert runtime.stats()["num_preemptions"] == 2
    assert runtime.stats()["num_waiting"] == 3
    with pytest.raises(ValueError):
        runtime.update([1], [2])
    runtime.update([1], [1])

    assert runtime.schedule().request_ids.tolist() == [2, 3]


@pytest.mark.parametrize("reply_caching", [False, True])
def test_second_turn_reuses_the_reply(reply_caching):
    runtime = make_runtime(reply_caching=reply_caching)
    prompt = tokens(20)
    reply = tokens(29, 5000)
    runtime.add_request(1, prompt, 29)
    for token in reply:
        runtime.schedule()
        runtime.update([token], [1] if token == reply[-1] else [])

    runtime.add_request(2, prompt + reply + tokens(3, 9000), 1)
    assert runtime.schedule().num_cached_tokens.tolist() == [48 if reply_caching else 16]


def test_shared_prefix_started_in_one_step_delays_reuse_by_one_turn():
    runtime = make_runtime(reply_caching=True)
    system = tokens(32)
    histories = {1: system + tokens(16, 2000), 2: system + tokens(16, 3000)}

    reused = []
    for turn in range(3):
        for request_id, history in histories.items():
            runtime.add_request(10 * turn + request_id, history, 2)
        reused.append(runtime.schedule().num_cached_tokens.tolist())
        runtime.update([1, 1], [])
        runtime.schedule()
        runtime.update([2, 2], [10 * turn + request_id for request_id in histories])
        for history in histories.values():
            history += [1, 2, *tokens(14, 5000 + 100 * turn)]

    assert reused == [[0, 0], [48, 32], [64, 64]]


def test_last_sampled_token_never_completes_a_block():
    runtime = make_runtime(reply_caching=True)
    runtime.add_request(1, tokens(20), 12)
    for step in range(12):
        runtime.schedule()
        runtime.update([5000 + step], [1] if step == 11 else [])

    runtime.add_request(2, tokens(20) + tokens(12, 5000) + [1], 1)
    assert runtime.schedule().num_cached_tokens.tolist() == [16]


def test_resumed_request_reuses_its_own_reply():
    runtime = make_runtime(num_blocks=6, reply_caching=True)
    runtime.add_request(1, tokens(16), 60)
    runtime.add_request(2, tokens(16, 2000), 60)
    for step in range(33):
        assert advance(runtime, 100 + step).request_ids.tolist() == [1, 2]

    assert advance(runtime, 200).request_ids.tolist() == [1]
    assert runtime.stats()["num_preemptions"] == 1
    runtime.schedule()
    runtime.update([201], [1])

    resumed = runtime.schedule()
    assert resumed.request_ids.tolist() == [2]
    assert resumed.num_cached_tokens.tolist() == [32]
    assert resumed.positions.tolist() == list(range(32, 49))


def test_reply_caching_needs_prefix_caching():
    with pytest.raises(ValueError):
        make_runtime(caching=False, reply_caching=True)


def test_abort_of_a_preempted_request():
    runtime = make_runtime(num_blocks=3)
    runtime.add_request(1, tokens(17), 10)
    runtime.add_request(2, tokens(16, 2000), 10)
    advance(runtime)
    advance(runtime)
    assert runtime.stats()["num_preemptions"] == 1

    runtime.abort(2)
    assert runtime.stats()["num_waiting"] == 0
    assert advance(runtime).request_ids.tolist() == [1]


@pytest.mark.parametrize(
    ("max_model_len", "token_budget", "max_num_seqs"), [(64, 63, 8), (64, 64, 0), (64, 64, 65)]
)
def test_constructor_rejects_inconsistent_limits(max_model_len, token_budget, max_num_seqs):
    with pytest.raises(ValueError):
        make_runtime(
            max_model_len=max_model_len, token_budget=token_budget, max_num_seqs=max_num_seqs
        )


def test_decode_feeds_the_last_sampled_token_and_grows_the_block_table():
    runtime = make_runtime()
    runtime.add_request(1, tokens(16), 4)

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


def test_shared_prefix_is_reused_after_the_first_request_finishes():
    prefix = tokens(40)
    runtime = make_runtime()
    first = run_alone(runtime, 1, prefix + tokens(5, 5000))

    runtime.add_request(2, prefix + tokens(5, 6000), 1)
    second = runtime.schedule()

    assert second.num_cached_tokens.tolist() == [32]
    assert second.positions.tolist() == list(range(32, 45))
    assert second.context_lens.tolist() == [45]
    assert second.block_tables[0, :2].tolist() == first.block_tables[0, :2].tolist()

    stats = runtime.stats()
    assert stats["prefix_cache_queries"] == 2
    assert stats["prefix_cache_hits"] == 1
    assert stats["reused_tokens"] == 32


def test_fully_cached_prompt_still_computes_its_last_token():
    prompt = tokens(32)
    runtime = make_runtime()
    run_alone(runtime, 1, prompt)

    runtime.add_request(2, prompt, 1)
    output = runtime.schedule()

    assert output.num_cached_tokens.tolist() == [16]
    assert output.positions.tolist() == list(range(16, 32))


def test_matched_prefix_survives_suffix_allocation_with_zero_free_blocks():
    runtime = make_runtime(num_blocks=5, max_num_seqs=1)
    prefix = tokens(32)
    first = run_alone(runtime, 1, prefix + [7000])
    run_alone(runtime, 2, tokens(32, 3000) + [7001])

    runtime.add_request(3, prefix + tokens(17, 8000), 1)
    output = runtime.schedule()

    assert output.num_cached_tokens.tolist() == [32]
    assert output.block_tables[0, :2].tolist() == first.block_tables[0, :2].tolist()
    stats = runtime.stats()
    assert stats["free_blocks"] == 0
    assert stats["cached_blocks"] == 1
    assert stats["num_evictions"] == 1


def test_identical_prompts_in_one_batch_register_one_chain():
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
    runtime = make_runtime(num_blocks=4, max_num_seqs=1)
    run_alone(runtime, 1, tokens(40))
    run_alone(runtime, 2, tokens(40, 5000))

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

    runtime.abort(2)
    assert runtime.stats()["num_waiting"] == 0

    runtime.abort(1)
    stats = runtime.stats()
    assert stats["num_running"] == 0
    assert stats["active_blocks"] == 0

    runtime.update([5], [])
    runtime.abort(99)
    runtime.abort(1)
    assert runtime.schedule().request_ids.shape == (0,)


def test_stats_has_the_spec_section_10_keys():
    stats = make_runtime(num_blocks=64).stats()

    assert set(stats) == STATS_KEYS
    assert all(isinstance(value, int) for value in stats.values())
    assert stats["free_blocks"] == 64
    assert stats["active_blocks"] == 0
    assert stats["num_preemptions"] == 0


def run_random_workload(seed: int, reply_caching: bool) -> dict:
    rng = random.Random(seed)
    num_blocks, max_model_len, max_num_seqs, token_budget = 12, 128, 5, 128
    runtime = make_runtime(
        num_blocks=num_blocks,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        token_budget=token_budget,
        reply_caching=reply_caching,
    )
    prefixes = [tokens(32, 1000), tokens(16, 2000), []]
    histories: list[list[int]] = [[]]
    live: dict[int, list] = {}
    next_id = 0

    def step() -> bool:
        output = runtime.schedule()
        ids = [int(r) for r in output.request_ids]
        if not ids:
            return False
        assert len(ids) <= max_num_seqs
        assert len(output.input_token_ids) <= token_budget
        prefill = output.is_prefill.tolist()
        assert prefill == sorted(prefill)

        for row, request_id in enumerate(ids):
            start, end = output.query_start_loc[row], output.query_start_loc[row + 1]
            history = live[request_id][0]
            assert output.positions[start:end].tolist() == list(
                range(len(history) - (end - start), len(history))
            )
            assert output.input_token_ids[start:end].tolist() == history[-(end - start) :]

        sampled = [rng.randrange(100) for _ in ids]
        finished = []
        for request_id, token in zip(ids, sampled, strict=True):
            live[request_id][0].append(token)
            live[request_id][1] -= 1
            if live[request_id][1] == 0 or rng.random() < 0.03:
                finished.append(request_id)
        runtime.update(sampled, finished)
        for request_id in finished:
            histories.append(live.pop(request_id)[0])
        return True

    for _ in range(200):
        roll = rng.random()
        if roll < 0.3:
            prompt = rng.choice(prefixes) + tokens(rng.randint(1, 40), rng.randint(3000, 9000))
            if rng.random() < 0.4:
                prompt = (rng.choice(histories[-4:]) + prompt[-5:])[:78]
            max_new = rng.randint(1, 50)
            runtime.add_request(next_id, prompt, max_new)
            live[next_id] = [list(prompt), max_new]
            next_id += 1
        elif roll < 0.95:
            step()
        elif live:
            request_id = rng.choice(list(live))
            runtime.abort(request_id)
            del live[request_id]

        stats = runtime.stats()
        assert stats["free_blocks"] + stats["cached_blocks"] + stats["active_blocks"] == num_blocks
        assert stats["num_running"] + stats["num_waiting"] == len(live)

    while live:
        assert step()

    stats = runtime.stats()
    assert stats["active_blocks"] == 0
    assert stats["num_waiting"] == 0
    assert stats["num_running"] == 0
    return stats


def test_random_workload_with_preemption():
    for seed in range(10):
        for reply_caching in (False, True):
            assert run_random_workload(seed, reply_caching)["num_preemptions"] > 0
