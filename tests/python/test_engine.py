"""M7b: LLMEngine over the C++ Runtime on the tiny model (SPEC sections 9 and 12, D-037)."""

import pytest
import torch
from test_generation import IdTokenizer

import servellm.engine as engine_module
import servellm.generation as generation_module
from servellm.config import EngineConfig
from servellm.engine import LLMEngine, generate
from servellm.generation import generate as m2_generate
from servellm.sampling import SamplingParams

PREFIX = list(range(1000, 1040))
SUFFIX_LENGTHS = [3, 9, 17, 1, 25]


def prompts() -> list[str]:
    return [
        " ".join(map(str, PREFIX + list(range(2000 + 100 * i, 2000 + 100 * i + n))))
        for i, n in enumerate(SUFFIX_LENGTHS)
    ]


def make_engine(
    tiny_checkpoint,
    caching=True,
    max_num_seqs=2,
    max_model_len=4096,
    num_blocks=256,
    reply_caching=False,
) -> LLMEngine:
    config = EngineConfig(
        model_path=str(tiny_checkpoint),
        device="cpu",
        num_blocks=num_blocks,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        enable_prefix_caching=caching,
        enable_reply_caching=reply_caching,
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
    assert later_hits == 3
    assert prefill_tokens == total_prompt_tokens - stats["reused_tokens"]
    assert stats["active_blocks"] == 0


def concurrent_prompts(count: int = 40) -> list[str]:
    lengths = [5, 16, 17, 40, 31, 1, 48, 23]
    return [
        " ".join(map(str, range(1000 + 60 * i, 1000 + 60 * i + lengths[i % len(lengths)])))
        for i in range(count)
    ]


@pytest.fixture(scope="module")
def concurrent_expected(tiny_checkpoint):
    model = make_engine(tiny_checkpoint).model
    params = SamplingParams(temperature=0, max_tokens=32)
    return [m2_generate(model, IdTokenizer(), prompt, params) for prompt in concurrent_prompts()]


@pytest.mark.parametrize("reply_caching", [False, True])
@pytest.mark.parametrize(("num_blocks", "preempts"), [(256, False), (20, True)])
def test_forty_concurrent_requests_match_m2(
    tiny_checkpoint, concurrent_expected, num_blocks, preempts, reply_caching
):
    engine = make_engine(
        tiny_checkpoint, max_num_seqs=40, num_blocks=num_blocks, reply_caching=reply_caching
    )
    params = SamplingParams(temperature=0, max_tokens=32)

    assert generate(engine, concurrent_prompts(), params) == concurrent_expected
    stats = engine.stats()
    assert (stats["num_preemptions"] > 0) == preempts
    assert stats["active_blocks"] == 0


def test_conversations_match_m2_and_reuse_replies(tiny_checkpoint):
    params = SamplingParams(temperature=0, max_tokens=32)
    engines = [make_engine(tiny_checkpoint, reply_caching=on) for on in (False, True)]
    conversations = concurrent_prompts(4)

    for turn in range(3):
        expected = [
            m2_generate(engines[0].model, IdTokenizer(), prompt, params) for prompt in conversations
        ]
        for engine in engines:
            assert generate(engine, conversations, params) == expected
        conversations = [
            f"{prompt} {reply} {3000 + turn} {3001 + turn}"
            for prompt, reply in zip(conversations, expected, strict=True)
        ]

    off, on = (engine.stats()["reused_tokens"] for engine in engines)
    assert on >= off + 2 * 4 * 16


def test_reply_caching_needs_prefix_caching(tiny_checkpoint):
    with pytest.raises(ValueError):
        make_engine(tiny_checkpoint, caching=False, reply_caching=True)


def test_requests_added_while_others_run_match_m2(tiny_checkpoint, concurrent_expected):
    engine = make_engine(tiny_checkpoint, max_num_seqs=8, num_blocks=20)
    params = SamplingParams(temperature=0, max_tokens=32)
    waiting = concurrent_prompts()
    texts = {}

    while waiting or engine.has_unfinished_requests():
        if waiting:
            request_id = engine.add_request(IdTokenizer().encode(waiting.pop(0)), params)
            texts[request_id] = ""
        for output in engine.step():
            texts[output.request_id] += output.new_text

    assert [texts[i] for i in sorted(texts)] == concurrent_expected
    assert engine.stats()["num_preemptions"] > 0


def test_mixed_length_batch_logits_match_m2_at_every_step(tiny_checkpoint, monkeypatch):
    engine = make_engine(tiny_checkpoint, max_num_seqs=4)
    params = SamplingParams(temperature=0, max_tokens=32)
    prompts = concurrent_prompts(4)
    original_sample = engine_module.sample

    def capture(captured):
        def sample(logits, sampling_params, generator):
            captured.append(logits.detach().clone())
            token_id = original_sample(logits, sampling_params, generator)
            return 0 if token_id in IdTokenizer.stop_token_ids else token_id

        return sample

    reference = []
    for prompt in prompts:
        reference.append([])
        monkeypatch.setattr(generation_module, "sample", capture(reference[-1]))
        m2_generate(engine.model, IdTokenizer(), prompt, params)

    batched = []
    monkeypatch.setattr(engine_module, "sample", capture(batched))
    generate(engine, prompts, params)

    assert len(batched) == 4 * 32
    for step in range(32):
        for row in range(4):
            torch.testing.assert_close(
                batched[4 * step + row], reference[row][step], rtol=0, atol=1e-4
            )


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


def test_ignore_eos_treats_a_stop_token_as_output(tiny_checkpoint, monkeypatch):
    tokens = iter([7, 151645, 8, 151643, 9])
    monkeypatch.setattr(engine_module, "sample", lambda logits, params, generator: next(tokens))
    engine = make_engine(tiny_checkpoint)
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    engine.add_request(PREFIX[:5], params)

    outputs = [engine.step()[0] for _ in range(4)]

    assert [o.new_token_ids for o in outputs] == [[7], [151645], [8], [151643]]
    assert [o.finished for o in outputs] == [False, False, False, True]
    assert outputs[-1].finish_reason == "length"
    assert outputs[-1].completion_tokens == 4
    assert not engine.has_unfinished_requests()


def test_ignore_eos_keeps_stop_strings(tiny_checkpoint, monkeypatch):
    tokens = iter([151645, 8])
    monkeypatch.setattr(engine_module, "sample", lambda logits, params, generator: next(tokens))
    engine = make_engine(tiny_checkpoint)
    params = SamplingParams(temperature=0, max_tokens=9, stop=["8"], ignore_eos=True)
    engine.add_request(PREFIX[:5], params)
    assert [engine.step()[0].finish_reason for _ in range(2)] == [None, "stop"]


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
    assert outputs[-1].completion_tokens == 4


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


class ByteTokenizer:
    stop_token_ids = frozenset({999})

    def encode(self, text):
        return list(text.encode())

    def decode(self, token_ids):
        return bytes(token_ids).decode("utf-8", errors="replace")


def run_bytes(tiny_checkpoint, monkeypatch, data: bytes, **params) -> list[str]:
    generated = iter(data)
    monkeypatch.setattr(engine_module, "sample", lambda *args: next(generated))
    engine = make_engine(tiny_checkpoint)
    engine.tokenizer = ByteTokenizer()
    engine.add_request([1000, 1001], SamplingParams(max_tokens=len(data), **params))
    pieces = []
    while engine.has_unfinished_requests():
        pieces += [output.new_text for output in engine.step()]
    return pieces


def test_characters_split_across_tokens_are_returned_whole(tiny_checkpoint, monkeypatch):
    text = "é € 😀!"
    pieces = run_bytes(tiny_checkpoint, monkeypatch, text.encode())

    assert "".join(pieces) == text
    assert [piece for piece in pieces if piece] == list(text)

    generated = iter(text.encode())
    monkeypatch.setattr(engine_module, "sample", lambda *args: next(generated))
    engine = make_engine(tiny_checkpoint)
    engine.tokenizer = ByteTokenizer()
    assert generate(engine, ["abc"], SamplingParams(max_tokens=len(text.encode()))) == [text]


def test_split_characters_next_to_a_stop_string(tiny_checkpoint, monkeypatch):
    pieces = run_bytes(tiny_checkpoint, monkeypatch, "a😀EéEND".encode(), stop=["END"])
    assert "".join(pieces) == "a😀Eé"
    assert all("\ufffd" not in piece for piece in pieces)


def test_incomplete_character_at_the_end_is_returned(tiny_checkpoint, monkeypatch):
    assert "".join(run_bytes(tiny_checkpoint, monkeypatch, "a😀".encode()[:3])) == "a\ufffd"


INVALID_SAMPLING = [
    {"temperature": -1.0},
    {"temperature": float("nan")},
    {"temperature": float("inf")},
    {"top_p": 0.0},
    {"top_p": 1.5},
    {"top_p": float("nan")},
    {"top_k": -2},
    {"stop": ["a", "b", "c", "d", "e"]},
    {"stop": [""]},
    {"seed": 2**63},
]


@pytest.mark.parametrize("params", INVALID_SAMPLING)
def test_add_request_rejects_invalid_sampling(tiny_checkpoint, params):
    engine = make_engine(tiny_checkpoint)
    with pytest.raises(ValueError):
        engine.add_request([1000, 1001], SamplingParams(**params))
    assert not engine.has_unfinished_requests()
    assert engine.stats()["num_waiting"] == 0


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


@pytest.mark.hf_weights
def test_real_model_concurrent_requests_with_preemption_match_m2(weights_dir):
    from servellm.tokenizer import Tokenizer

    engine = LLMEngine(
        EngineConfig(model_path=str(weights_dir), device="cpu", num_blocks=12, max_num_seqs=8),
        tokenizer=Tokenizer(str(weights_dir)),
    )
    prompts = [
        "The capital of France is",
        "Three prime numbers are",
        "Water boils at",
        "The opposite of hot is",
        "A short poem about rain:",
        "The first president of the United States was",
        "In Python, a list is",
        "The largest planet in the solar system is",
    ]
    params = SamplingParams(temperature=0, max_tokens=32)
    expected = [m2_generate(engine.model, engine.tokenizer, p, params) for p in prompts]

    assert generate(engine, prompts, params) == expected
    assert engine.stats()["num_preemptions"] > 0


@pytest.mark.hf_weights
def test_real_model_two_turn_chat_with_reply_caching(weights_dir):
    from servellm.tokenizer import Tokenizer

    tokenizer = Tokenizer(str(weights_dir))
    params = SamplingParams(temperature=0, max_tokens=64)
    texts, reused = [], []
    for reply_caching in (False, True):
        config = EngineConfig(
            model_path=str(weights_dir),
            device="cpu",
            num_blocks=64,
            enable_reply_caching=reply_caching,
        )
        engine = LLMEngine(config, tokenizer=tokenizer)
        messages = [{"role": "user", "content": "Tell me about the city of Paris."}]
        replies = []
        for question in ("What about Rome?", None):
            engine.add_request(tokenizer.apply_chat(messages), params)
            reply = ""
            while engine.has_unfinished_requests():
                reply += "".join(output.new_text for output in engine.step())
            replies.append(reply)
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": question},
            ]
        texts.append(replies)
        reused.append(engine.stats()["reused_tokens"])

    assert texts[0] == texts[1]
    assert reused[1] > reused[0]
