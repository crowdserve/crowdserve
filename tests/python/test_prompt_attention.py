import random

import pytest
import torch
import torch.nn.functional as F
from test_step_attention import SCALE, make_step

import crowdserve.kernels.paged_attention as kernels
from crowdserve.kernels.reference import paged_attention
from crowdserve.runtime import MAX_GROUP_KEYS, MAX_GROUP_PAIRS, split_into_groups


def random_prompts(seed):
    """Decode rows first, then prompts with and without cached tokens, in random order."""
    rng = random.Random(seed)
    decodes = rng.randint(0, 3)
    query_lens = [1] * decodes + [rng.choice([1, 2, 15, 16, 17, 90]) for _ in range(9)]
    context_lens = [
        rng.randint(1, 60) if row < decodes else length + rng.choice([0, 0, 16, 32, 160])
        for row, length in enumerate(query_lens)
    ]
    return query_lens, context_lens


@pytest.fixture
def attention_calls(monkeypatch):
    shapes = []
    original = F.scaled_dot_product_attention

    def recording(q, k, v, **options):
        shapes.append((q.shape[0], q.shape[2], k.shape[2]))
        return original(q, k, v, **options)

    monkeypatch.setattr(F, "scaled_dot_product_attention", recording)
    return shapes


@pytest.mark.parametrize("seed", range(20))
def test_groups_match_reference_and_never_read_padding(seed):
    query_lens, context_lens = random_prompts(seed)
    step = make_step(query_lens, context_lens, seed)
    actual = kernels.step_attention(*step, 0.17)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, paged_attention(*step, 0.17), rtol=0, atol=1e-6)


@pytest.mark.parametrize("limit", ["MAX_GROUP_KEYS", "MAX_GROUP_PAIRS"])
def test_small_limits_split_a_step_but_not_its_result(monkeypatch, limit):
    monkeypatch.setattr(f"crowdserve.runtime.{limit}", 100)
    step = make_step([1, 40, 3, 20, 3], [30, 40, 19, 20, 3])
    assert len(step[3].prompt_groups) >= 2
    torch.testing.assert_close(
        kernels.step_attention(*step, SCALE), paged_attention(*step, SCALE), rtol=0, atol=1e-6
    )


def test_prompts_that_share_a_prefix_take_one_call(attention_calls):
    query_lens, context_lens = [64] * 29, [1088] * 29
    step = make_step(query_lens, context_lens)
    kernels.step_attention(*step, SCALE)
    assert attention_calls == [(29, 64, 1088)]


def test_shapes_of_padded_groups(attention_calls):
    kernels.step_attention(*make_step([5, 3, 7], [5, 35, 23]), SCALE)
    assert attention_calls == [(3, 7, 48)]


@pytest.mark.parametrize(
    ("query_lens", "key_lens", "expected"),
    [
        ([], [], []),
        ([4096], [4096], [[0]]),
        ([512] * 8, [512] * 8, [[0, 1, 2, 3, 4, 5, 6, 7]]),
        ([2048, 512, 512, 512, 512], [2048, 512, 512, 512, 512], [[1, 2, 3, 4], [0]]),
        ([2048, 2048], [2048, 2048], [[0], [1]]),
        ([1] * 9, [4096] * 9, [[0, 1, 2, 3, 4, 5, 6, 7], [8]]),
        ([2, 1, 2], [16, 64, 32], [[1, 0, 2]]),
        ([1] * 8 + [2] * 9, [4096] * 8 + [16] * 9, [[*range(8)], [*range(8, 17)]]),
    ],
)
def test_split_into_groups(query_lens, key_lens, expected):
    assert split_into_groups(query_lens, key_lens) == expected


def test_groups_hold_every_row_once_and_stay_within_the_limits():
    rng = random.Random(0)
    for _ in range(200):
        query_lens = [rng.randint(1, 600) for _ in range(rng.randint(1, 64))]
        key_lens = [length + 16 * rng.randint(0, 200) for length in query_lens]
        groups = split_into_groups(query_lens, key_lens)
        assert sorted(row for rows in groups for row in rows) == list(range(len(query_lens)))
        for rows in groups:
            keys = len(rows) * max(key_lens[row] for row in rows)
            pairs = keys * max(query_lens[row] for row in rows)
            assert len(rows) == 1 or (keys <= MAX_GROUP_KEYS and pairs <= MAX_GROUP_PAIRS)


def test_prompt_tokens_without_groups_are_an_error():
    q, key_cache, value_cache, metadata = make_step([1, 5, 7], [20, 20, 20])
    metadata.prompt_groups = metadata.prompt_groups[1:]
    with pytest.raises(ValueError):
        kernels.step_attention(q, key_cache, value_cache, metadata, SCALE)
