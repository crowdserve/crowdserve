import json

import pytest
import torch

import crowdserve.engine as engine_module
from crowdserve.sampling import SamplingParams, recommended_sampling, sample, sample_batch

LOGITS = torch.tensor([1.0, 5.0, 2.0, 3.0])


def replace_sampling(monkeypatch, sample_one) -> None:
    """Make the engine call `sample_one(logits, params, generator)` for each row in turn."""

    def one_by_one(logits, params, generators):
        rows = zip(logits.split(1), params, generators, strict=True)
        return [sample_one(*row) for row in rows]

    monkeypatch.setattr(engine_module, "sample_batch", one_by_one)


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
    assert set(counts(SamplingParams(top_p=0.9)).nonzero().flatten().tolist()) == {1, 3}


def test_top_p_always_keeps_top_token():
    assert set(counts(SamplingParams(top_p=1e-6)).nonzero().flatten().tolist()) == {1}


def test_temperature_applies_before_top_p():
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


def test_tiny_temperature_is_greedy():
    logits = torch.tensor([1.0, 30.0, 2.0])
    for temperature in (1e-320, 1e-40, 1e-6, 1e-5):
        assert sample(logits, SamplingParams(temperature=temperature)) == 1


def check_batch(device):
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(6, 50, generator=generator)
    logits[:4, [10, 30]] = 9.0
    logits[1] = 0
    logits = logits.to(device, torch.bfloat16)
    settings = [
        SamplingParams(temperature=0),
        SamplingParams(temperature=0, top_k=2, top_p=0.1),
        SamplingParams(temperature=1.0),
        SamplingParams(temperature=1e-6),
        SamplingParams(temperature=2.0, top_k=5),
        SamplingParams(temperature=0.7, top_p=0.8),
    ]

    def generators():
        return [torch.Generator(device).manual_seed(seed) for seed in range(6)]

    for params in (settings, settings[:2] * 3, settings[4:] * 3):
        one_by_one, batch = generators(), generators()
        for _ in range(5):
            expected = [
                sample(row, p, g) for row, p, g in zip(logits, params, one_by_one, strict=True)
            ]
            actual = sample_batch(logits, params, batch)
            assert actual == expected
            assert all(type(token_id) is int for token_id in actual)


def test_batch_equals_one_by_one():
    check_batch("cpu")


@pytest.mark.gpu
def test_batch_equals_one_by_one_on_cuda():
    check_batch("cuda")


def test_first_of_equal_logits_wins():
    logits = torch.tensor([[1.0, 3.0, 3.0], [2.0, 2.0, 2.0]])
    assert sample_batch(logits, [SamplingParams(temperature=0)] * 2, [None] * 2) == [1, 0]


def test_greedy_batch_is_read_once(monkeypatch):
    reads = []
    original = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda x: reads.append(x.shape) or original(x))
    monkeypatch.setattr(torch.Tensor, "item", lambda x: pytest.fail("one row was read alone"))
    sample_batch(torch.randn(8, 50), [SamplingParams(temperature=0)] * 8, [None] * 8)
    assert reads == [(8,)]


def test_recommended_sampling_comes_from_the_model(tmp_path):
    assert recommended_sampling(str(tmp_path)) == SamplingParams()
    config = {"temperature": 0.7, "top_p": 0.8, "top_k": None, "repetition_penalty": 1.1}
    (tmp_path / "generation_config.json").write_text(json.dumps(config))
    assert recommended_sampling(str(tmp_path)) == SamplingParams(temperature=0.7, top_p=0.8)
