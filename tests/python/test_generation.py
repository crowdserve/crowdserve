from typing import ClassVar

import pytest
import torch

from servellm.config import EngineConfig
from servellm.generation import generate
from servellm.model.llama import LlamaModel
from servellm.model.loader import load_model
from servellm.sampling import SamplingParams

PROMPT_IDS = list(range(1000, 1012))


class IdTokenizer:
    """Stand-in tokenizer for the tiny model: text is a space-separated list of ids."""

    stop_token_ids: ClassVar[set[int]] = {151645, 151643}

    def encode(self, text: str) -> list[int]:
        return [int(x) for x in text.split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


def tiny_model(tiny_config, tiny_hf) -> LlamaModel:
    model = LlamaModel(tiny_config).eval()
    state = {k: v for k, v in tiny_hf.state_dict().items() if k != "lm_head.weight"}
    model.load_state_dict(state, strict=False)
    return model


def hf_greedy(tiny_hf, ids: list[int], n: int) -> list[int]:
    with torch.no_grad():
        out = tiny_hf.generate(
            torch.tensor([ids]),
            max_new_tokens=n,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )
    return out[0, len(ids) :].tolist()


def test_greedy_matches_hugging_face_for_32_tokens(tiny_config, tiny_hf):
    # D-021: on the tiny fp32 model, identical token ids over 32 tokens.
    text = generate(
        tiny_model(tiny_config, tiny_hf),
        IdTokenizer(),
        " ".join(map(str, PROMPT_IDS)),
        SamplingParams(temperature=0, max_tokens=32),
    )
    assert [int(x) for x in text.split()] == hf_greedy(tiny_hf, PROMPT_IDS, 32)


def test_max_tokens_limits_output(tiny_config, tiny_hf):
    text = generate(
        tiny_model(tiny_config, tiny_hf),
        IdTokenizer(),
        " ".join(map(str, PROMPT_IDS)),
        SamplingParams(temperature=0, max_tokens=5),
    )
    assert len(text.split()) == 5


def test_stop_token_ends_and_is_not_included(tiny_config, tiny_hf):
    expected = hf_greedy(tiny_hf, PROMPT_IDS, 6)
    tokenizer = IdTokenizer()
    tokenizer.stop_token_ids = {expected[3]}  # instance attribute shadows the class default

    text = generate(
        tiny_model(tiny_config, tiny_hf),
        tokenizer,
        " ".join(map(str, PROMPT_IDS)),
        SamplingParams(temperature=0, max_tokens=6),
    )
    assert [int(x) for x in text.split()] == expected[:3]


def test_stop_string_cuts_text(tiny_config, tiny_hf):
    expected = hf_greedy(tiny_hf, PROMPT_IDS, 6)
    stop = str(expected[2])

    text = generate(
        tiny_model(tiny_config, tiny_hf),
        IdTokenizer(),
        " ".join(map(str, PROMPT_IDS)),
        SamplingParams(temperature=0, max_tokens=6, stop=[stop]),
    )
    assert stop not in text
    assert text.split() == [str(t) for t in expected[:2]]


def test_seeded_sampling_is_reproducible(tiny_config, tiny_hf):
    model = tiny_model(tiny_config, tiny_hf)
    params = SamplingParams(temperature=1.0, max_tokens=8, seed=123)
    prompt = " ".join(map(str, PROMPT_IDS))

    assert generate(model, IdTokenizer(), prompt, params) == generate(
        model, IdTokenizer(), prompt, params
    )


@pytest.mark.hf_weights
def test_real_model_greedy_text_matches_transformers(weights_dir):
    from transformers import AutoModelForCausalLM

    from servellm.tokenizer import Tokenizer

    tokenizer = Tokenizer(str(weights_dir))
    model = load_model(EngineConfig(model_path=str(weights_dir), device="cpu", num_blocks=256))
    reference = AutoModelForCausalLM.from_pretrained(
        str(weights_dir), dtype=torch.float32, local_files_only=True
    ).eval()
    prompt = "The capital of France is"
    ours = generate(model, tokenizer, prompt, SamplingParams(temperature=0, max_tokens=100))

    ids = torch.tensor([tokenizer.encode(prompt)])
    with torch.no_grad():
        out = reference.generate(
            ids,
            max_new_tokens=100,
            do_sample=False,
            repetition_penalty=1.0,
            eos_token_id=sorted(tokenizer.stop_token_ids),
            pad_token_id=tokenizer.tokenizer.pad_token_id,
        )
    theirs = tokenizer.decode(out[0, ids.shape[1] :].tolist())

    assert ours == theirs
