"""M7b: LLMEngine over the C++ Runtime on the tiny model (SPEC sections 9 and 12, D-037)."""

import pytest
from test_generation import IdTokenizer

import servellm.engine as engine_module
from servellm.config import EngineConfig
from servellm.engine import LLMEngine, generate
from servellm.generation import generate as m2_generate
from servellm.sampling import SamplingParams

PREFIX = list(range(1000, 1040))  # 40 shared tokens: blocks 0-1 are shareable
SUFFIX_LENGTHS = [3, 9, 17, 1, 25]


def prompts() -> list[str]:
    return [
        " ".join(map(str, PREFIX + list(range(2000 + 100 * i, 2000 + 100 * i + n))))
        for i, n in enumerate(SUFFIX_LENGTHS)
    ]


def make_engine(tiny_checkpoint, caching=True, max_num_seqs=2, max_model_len=4096) -> LLMEngine:
    config = EngineConfig(
        model_path=str(tiny_checkpoint),
        device="cpu",
        num_blocks=256,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        enable_prefix_caching=caching,
    )
    return LLMEngine(config, tokenizer=IdTokenizer())


class RecordingRuntime:
    """Wraps the Runtime to keep every SchedulerOutput."""

    def __init__(self, runtime):
        self._runtime = runtime
        self.outputs = []

    def schedule(self):
        output = self._runtime.schedule()
        self.outputs.append(output)
        return output

    def __getattr__(self, name):
        return getattr(self._runtime, name)


def test_caching_on_equals_caching_off_equals_m2(tiny_checkpoint):
    # SPEC section 12: identical token ids over 32 tokens; max_num_seqs=2 spreads the five
    # prompts over three static batches, so the later batches hit the shared prefix.
    params = SamplingParams(temperature=0, max_tokens=32)

    cached = make_engine(tiny_checkpoint, caching=True)
    uncached = make_engine(tiny_checkpoint, caching=False)
    expected = [m2_generate(cached.model, IdTokenizer(), p, params) for p in prompts()]

    assert generate(cached, prompts(), params) == expected
    assert generate(uncached, prompts(), params) == expected


def test_prefill_computes_only_the_uncached_suffix(tiny_checkpoint):
    engine = make_engine(tiny_checkpoint)
    engine.runtime = RecordingRuntime(engine.runtime)

    generate(engine, prompts(), SamplingParams(temperature=0, max_tokens=8))
    stats = engine.stats()

    prefill_tokens = 0
    later_hits = 0
    for output in engine.runtime.outputs:
        for i, is_prefill in enumerate(output.is_prefill.tolist()):
            if not is_prefill:
                continue
            start, end = int(output.query_start_loc[i]), int(output.query_start_loc[i + 1])
            assert int(output.positions[start]) == int(output.num_cached_tokens[i])
            prefill_tokens += end - start
            later_hits += int(output.num_cached_tokens[i]) > 0

    total_prompt_tokens = sum(len(PREFIX) + n for n in SUFFIX_LENGTHS)
    assert stats["reused_tokens"] > 0
    assert later_hits == 3  # batches 2 and 3 reuse blocks 0-1
    assert prefill_tokens == total_prompt_tokens - stats["reused_tokens"]
    assert stats["active_blocks"] == 0


def test_step_reports_each_scheduled_request(tiny_checkpoint, monkeypatch):
    monkeypatch.setattr(engine_module, "sample", lambda logits, params, generator: 7)
    engine = make_engine(tiny_checkpoint)
    request_id = engine.add_request(PREFIX[:5], SamplingParams(temperature=0, max_tokens=3))

    outputs = [engine.step() for _ in range(3)]

    assert [len(step) for step in outputs] == [1, 1, 1]
    assert [step[0].new_token_ids for step in outputs] == [[7], [7], [7]]
    assert "".join(step[0].new_text for step in outputs) == "7 7 7"
    last = outputs[-1][0]
    assert last.request_id == request_id
    assert last.finished and last.finish_reason == "length"
    assert (last.prompt_tokens, last.completion_tokens) == (5, 3)
    assert engine.step() == []


def test_stop_token_ends_the_request_and_is_not_emitted(tiny_checkpoint, monkeypatch):
    tokens = iter([7, 8, 151645])
    monkeypatch.setattr(engine_module, "sample", lambda logits, params, generator: next(tokens))
    engine = make_engine(tiny_checkpoint)
    engine.add_request(PREFIX[:5], SamplingParams(temperature=0, max_tokens=10))

    outputs = [engine.step()[0] for _ in range(3)]

    assert outputs[-1].finish_reason == "stop"
    assert outputs[-1].new_token_ids == []
    assert "".join(o.new_text for o in outputs) == "7 8"


def test_stop_string_matches_m2(tiny_checkpoint):
    engine = make_engine(tiny_checkpoint)
    prompt = prompts()[0]
    greedy = m2_generate(engine.model, IdTokenizer(), prompt, SamplingParams(temperature=0))
    stop = greedy.split()[3]
    params = SamplingParams(temperature=0, max_tokens=32, stop=[stop])

    expected = m2_generate(engine.model, IdTokenizer(), prompt, params)
    assert generate(engine, [prompt], params) == [expected]


def test_add_request_checks_and_clamps_max_tokens(tiny_checkpoint, monkeypatch):
    monkeypatch.setattr(engine_module, "sample", lambda logits, params, generator: 7)
    engine = make_engine(tiny_checkpoint, max_model_len=64)

    with pytest.raises(ValueError):
        engine.add_request(PREFIX[:5], SamplingParams(max_tokens=0))
    with pytest.raises(ValueError):
        engine.add_request(list(range(1000, 1064)), SamplingParams(max_tokens=1))

    engine.add_request(list(range(1000, 1060)), SamplingParams(temperature=0, max_tokens=32))
    outputs = []
    while engine.has_unfinished_requests():
        outputs += engine.step()

    assert outputs[-1].finish_reason == "length"
    assert outputs[-1].completion_tokens == 4  # clamped to 64 - 60


def test_abort_releases_the_request(tiny_checkpoint):
    engine = make_engine(tiny_checkpoint)
    params = SamplingParams(temperature=0, max_tokens=8)
    first = engine.add_request(PREFIX[:20], params)
    engine.add_request(PREFIX[:30], params)

    engine.step()
    engine.abort(first)
    while engine.has_unfinished_requests():
        engine.step()

    stats = engine.stats()
    assert stats["active_blocks"] == 0
    assert stats["num_running"] == 0
    assert stats["num_waiting"] == 0


@pytest.mark.hf_weights
def test_real_model_caching_on_equals_off_equals_m2(weights_dir):
    """SPEC section 12: three chat prompts sharing the system prompt, fp32 CPU, 32 tokens."""
    from servellm.tokenizer import Tokenizer

    tokenizer = Tokenizer(str(weights_dir))
    system = {
        "role": "system",
        "content": "You are a concise assistant. Answer in one short sentence. " * 4,
    }
    questions = ["What is the capital of France?", "Name a prime number.", "What colour is grass?"]
    prompt_ids = [tokenizer.apply_chat([system, {"role": "user", "content": q}]) for q in questions]
    params = SamplingParams(temperature=0, max_tokens=32)

    def run(caching: bool) -> tuple[list[str], dict]:
        config = EngineConfig(
            model_path=str(weights_dir),
            device="cpu",
            num_blocks=256,
            max_num_seqs=1,
            enable_prefix_caching=caching,
        )
        engine = LLMEngine(config, tokenizer=tokenizer)
        ids = [engine.add_request(p, params) for p in prompt_ids]
        texts = dict.fromkeys(ids, "")
        while engine.has_unfinished_requests():
            for output in engine.step():
                texts[output.request_id] += output.new_text
        return [texts[i] for i in ids], engine.stats()

    class FixedIds:
        def __init__(self, ids):
            self.ids, self.stop_token_ids = ids, tokenizer.stop_token_ids

        def encode(self, text):
            return self.ids

        def decode(self, ids):
            return tokenizer.decode(ids)

    cached_texts, cached_stats = run(True)
    uncached_texts, _ = run(False)
    engine_model = LLMEngine(
        EngineConfig(model_path=str(weights_dir), device="cpu", num_blocks=256),
        tokenizer=tokenizer,
    ).model
    expected = [m2_generate(engine_model, FixedIds(p), "", params) for p in prompt_ids]

    assert cached_stats["reused_tokens"] > 0
    assert cached_texts == uncached_texts == expected
