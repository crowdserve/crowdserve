import pytest
import torch

from servellm.sampling import SamplingParams, sample

LOGITS = torch.tensor([1.0, 5.0, 2.0, 3.0])


def counts(params: SamplingParams, n: int = 400, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    result = torch.zeros(LOGITS.numel())
    for _ in range(n):
        result[sample(LOGITS, params, generator)] += 1
    return result


def test_defaults_match_spec():
    params = SamplingParams()
    assert (params.temperature, params.top_p, params.top_k) == (1.0, 1.0, -1)
    assert (params.max_tokens, params.stop, params.seed) == (256, [], None)


def test_returns_python_int():
    assert isinstance(sample(LOGITS, SamplingParams(temperature=0)), int)


def test_greedy_picks_argmax():
    assert sample(LOGITS, SamplingParams(temperature=0)) == 1


def test_greedy_ignores_top_k_and_top_p():
    params = SamplingParams(temperature=0, top_k=2, top_p=0.1)
    assert sample(LOGITS, params) == 1


def test_top_k_one_always_picks_argmax():
    assert set(counts(SamplingParams(top_k=1)).nonzero().flatten().tolist()) == {1}


def test_top_k_two_only_samples_two_best():
    assert set(counts(SamplingParams(top_k=2)).nonzero().flatten().tolist()) == {1, 3}


@pytest.mark.parametrize("off", [-1, 0])
def test_top_k_off_samples_every_token(off):
    assert (counts(SamplingParams(top_k=off, temperature=5.0)) > 0).all()


def test_top_p_keeps_smallest_prefix_reaching_threshold():
    # Probabilities ~ [0.015, 0.83, 0.04, 0.11]: top token alone is below 0.9,
    # so the second-best (index 3) must be kept too, and the rest dropped.
    assert set(counts(SamplingParams(top_p=0.9)).nonzero().flatten().tolist()) == {1, 3}


def test_top_p_always_keeps_top_token():
    assert set(counts(SamplingParams(top_p=1e-6)).nonzero().flatten().tolist()) == {1}


def test_temperature_applies_before_top_p():
    # At high temperature the distribution flattens, so top_p=0.9 must keep more tokens.
    hot = set(counts(SamplingParams(temperature=10.0, top_p=0.9)).nonzero().flatten().tolist())
    assert len(hot) > 2


def test_fixed_seed_is_reproducible():
    params = SamplingParams(temperature=1.0)
    assert torch.equal(counts(params, n=50, seed=7), counts(params, n=50, seed=7))


def test_accepts_batch_of_one():
    assert sample(LOGITS.unsqueeze(0), SamplingParams(temperature=0)) == 1


def test_rejects_batch_larger_than_one():
    with pytest.raises(ValueError):
        sample(torch.stack([LOGITS, LOGITS]), SamplingParams(temperature=0))
