"""M2 contiguous KV cache: cached prefill + decode must equal recomputing without a cache."""

import torch
from test_generation import PROMPT_IDS, IdTokenizer, hf_greedy

from servellm.generation import generate
from servellm.model.llama import LlamaModel, causal_mask
from servellm.sampling import SamplingParams

TOLERANCE = 1e-4  # SPEC section 12, tiny fp32 model


def tiny_model(tiny_config, tiny_hf) -> LlamaModel:
    model = LlamaModel(tiny_config).eval()
    state = {k: v for k, v in tiny_hf.state_dict().items() if k != "lm_head.weight"}
    model.load_state_dict(state, strict=False)
    return model


def at(position: int) -> dict:
    return {"cache_position": position}


def test_decode_logits_match_no_cache_at_every_step(tiny_config, tiny_hf):
    model = tiny_model(tiny_config, tiny_hf)
    ids = list(PROMPT_IDS)
    steps = 120

    with torch.no_grad():
        cache = model.allocate_kv_cache(len(ids) + steps)
        cached = model(torch.tensor(ids), torch.arange(len(ids)), cache, at(0))

        for _ in range(steps):
            full = model(torch.tensor(ids), torch.arange(len(ids)))
            assert (cached - full).abs().max().item() <= TOLERANCE

            token = int(full[0].argmax())
            ids.append(token)
            position = len(ids) - 1
            cached = model(torch.tensor([token]), torch.tensor([position]), cache, at(position))


def test_multi_token_step_after_cached_prefix_matches_no_cache(tiny_config, tiny_hf):
    # The shape of M7's suffix-only prefill: 8 new tokens attending over 16 cached ones.
    model = tiny_model(tiny_config, tiny_hf)
    ids = torch.arange(1000, 1024)

    with torch.no_grad():
        cache = model.allocate_kv_cache(32)
        model(ids[:16], torch.arange(16), cache, at(0))
        suffix = model(ids[16:], torch.arange(16, 24), cache, at(16))
        full = model(ids, torch.arange(24))

    assert (suffix - full).abs().max().item() <= TOLERANCE


def test_greedy_matches_hugging_face_for_120_tokens(tiny_config, tiny_hf):
    # PLAN M2 done-when: greedy output identical to Hugging Face for 100+ tokens.
    text = generate(
        tiny_model(tiny_config, tiny_hf),
        IdTokenizer(),
        " ".join(map(str, PROMPT_IDS)),
        SamplingParams(temperature=0, max_tokens=120),
    )
    assert [int(x) for x in text.split()] == hf_greedy(tiny_hf, PROMPT_IDS, 120)


def test_causal_mask_is_aligned_to_the_last_key():
    mask = causal_mask(2, 5, torch.device("cpu"))
    assert mask.tolist() == [
        [True, True, True, True, False],
        [True, True, True, True, True],
    ]
    assert causal_mask(1, 5, torch.device("cpu")) is None
    assert torch.equal(
        causal_mask(4, 4, torch.device("cpu")), torch.ones(4, 4, dtype=torch.bool).tril()
    )
