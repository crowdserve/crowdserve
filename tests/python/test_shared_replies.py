"""M17a: equal greedy requests share one computation (SPEC "Shared replies", D-066)."""

import random

import pytest
from test_engine import ByteTokenizer, RecordingRuntime, concurrent_prompts, make_engine
from test_generation import IdTokenizer
from test_sampling import replace_sampling

from crowdserve.engine import generate
from crowdserve.sampling import SamplingParams

PROMPT = list(range(1000, 1020))
GREEDY = SamplingParams(temperature=0, max_tokens=12)


class Replies:
    """Steps an engine and keeps what every request received."""

    def __init__(self, engine):
        self.engine = engine
        self.outputs = {}

    def add(self, prompt, **params) -> int:
        params = {"temperature": 0, "max_tokens": 12} | params
        request_id = self.engine.add_request(prompt, SamplingParams(**params))
        self.outputs[request_id] = []
        return request_id

    def step(self, count=1):
        for _ in range(count):
            for output in self.engine.step():
                self.outputs[output.request_id].append(output)

    def finish(self):
        while self.engine.has_unfinished_requests():
            self.step()

    def text(self, request_id) -> str:
        return "".join(output.new_text for output in self.outputs[request_id])

    def result(self, request_id) -> tuple:
        last = self.outputs[request_id][-1]
        token_ids = [t for output in self.outputs[request_id] for t in output.new_token_ids]
        assert last.finished
        return self.text(request_id), token_ids, last.finish_reason, last.completion_tokens


@pytest.fixture
def replies(tiny_checkpoint) -> Replies:
    return Replies(make_engine(tiny_checkpoint, max_num_seqs=8))


@pytest.fixture
def scripted(monkeypatch):
    def use(tokens):
        remaining = iter(tokens)
        replace_sampling(monkeypatch, lambda logits, params, generator: next(remaining))

    return use


@pytest.mark.parametrize("reply_caching", [False, True])
@pytest.mark.parametrize(("num_blocks", "preempts"), [(256, False), (9, True)])
@pytest.mark.parametrize("seed", range(3))
def test_random_arrivals_equal_sharing_off(
    tiny_checkpoint, num_blocks, preempts, reply_caching, seed
):
    rng = random.Random(seed)
    prompts = [IdTokenizer().encode(prompt) for prompt in concurrent_prompts(5)]
    alone = Replies(make_engine(tiny_checkpoint, shared_replies=False))
    probes = [alone.add(prompt, max_tokens=32) for prompt in prompts]
    alone.finish()
    long_replies = [alone.result(probe)[1] for probe in probes]

    class Tokenizer(IdTokenizer):
        stop_token_ids = frozenset(reply[15] for reply in long_replies[:3])

    def make(**options):
        engine = make_engine(tiny_checkpoint, reply_caching=reply_caching, **options)
        engine.tokenizer = Tokenizer()
        return Replies(engine)

    requests = []
    for _ in range(40):
        index = rng.randrange(5)
        params = {"max_tokens": rng.randint(1, 32), "ignore_eos": rng.random() < 0.5}
        if rng.random() < 0.3:
            params["stop"] = [str(rng.choice(long_replies[index]))]
        requests.append((prompts[index], params))

    expected = make(shared_replies=False)
    expected_ids = [expected.add(prompt, **params) for prompt, params in requests]
    expected.finish()

    shared = make(max_num_seqs=4, num_blocks=num_blocks)
    aborted = set()
    waiting = list(requests)
    while waiting or shared.engine.has_unfinished_requests():
        for _ in range(min(len(waiting), rng.randrange(4))):
            prompt, params = waiting.pop(0)
            shared.add(prompt, **params)
        if rng.random() < 0.1 and shared.outputs:
            request_id = rng.choice(sorted(shared.outputs))
            if not any(output.finished for output in shared.outputs[request_id]):
                shared.engine.abort(request_id)
                aborted.add(request_id)
        shared.step()

    for request_id, expected_id in enumerate(expected_ids):
        if request_id in aborted:
            assert expected.text(expected_id).startswith(shared.text(request_id))
        else:
            assert shared.result(request_id) == expected.result(expected_id)

    stats = shared.engine.stats()
    assert 0 < len(aborted) < 40
    assert stats["shared_requests"] > 0
    assert (stats["num_preemptions"] > 0) == preempts
    assert (stats["active_blocks"], stats["num_running"], stats["num_waiting"]) == (0, 0, 0)
    assert not shared.engine._computations
    assert not shared.engine._newest_shared


@pytest.mark.parametrize(("sharing", "rows"), [(True, 1), (False, 64)])
def test_equal_requests_use_one_row(tiny_checkpoint, sharing, rows):
    engine = make_engine(tiny_checkpoint, max_num_seqs=64, num_blocks=512, shared_replies=sharing)
    engine.runtime = RecordingRuntime(engine.runtime)
    prompt = " ".join(map(str, PROMPT))

    texts = generate(engine, [prompt] * 64, GREEDY)

    assert len(set(texts)) == 1
    steps = [output for output in engine.runtime.outputs if len(output.request_ids)]
    assert [len(step.request_ids) for step in steps] == [rows] * 12
    stats = engine.stats()
    assert stats["shared_requests"] == (63 if sharing else 0)
    assert stats["shared_tokens"] == (63 * 12 if sharing else 0)


@pytest.mark.parametrize(
    ("prompt", "params"),
    [(PROMPT, {"temperature": 0.7, "seed": 1}), (PROMPT[:-1], {}), ([*PROMPT, 5], {})],
)
def test_other_requests_do_not_share(replies, prompt, params):
    replies.add(PROMPT)
    replies.add(prompt, **params)
    replies.add(prompt, **params)
    replies.step()
    expected = 3 if "temperature" in params else 2
    assert replies.engine.stats()["num_running"] == expected


def test_late_member_gets_all_earlier_text_at_once(replies):
    first = replies.add(PROMPT)
    replies.step(5)
    late = replies.add(PROMPT)
    replies.step()

    (output,) = replies.outputs[late]
    assert output.new_token_ids == [t for o in replies.outputs[first] for t in o.new_token_ids]
    assert output.new_text == replies.text(first)
    assert (output.completion_tokens, output.cached_tokens) == (6, len(PROMPT))
    assert not output.finished

    replies.finish()
    assert replies.result(late) == replies.result(first)
    assert len(replies.outputs[late]) == 7
    assert replies.engine.stats()["shared_tokens"] == 12


def test_late_member_with_a_small_limit_ends_at_once(replies):
    first = replies.add(PROMPT)
    replies.step(5)
    late = replies.add(PROMPT, max_tokens=3)
    replies.step()

    text, token_ids, reason, count = replies.result(late)
    assert text == " ".join(replies.text(first).split()[:3])
    assert (len(token_ids), reason, count) == (3, "length", 3)
    replies.finish()
    assert replies.result(first)[3] == 12


@pytest.mark.parametrize(("max_tokens", "reason", "count"), [(9, "stop", 2), (2, "length", 2)])
def test_late_member_after_a_stop_token(replies, scripted, max_tokens, reason, count):
    scripted([7, 8, 151645, 9, 10])
    first = replies.add(PROMPT, max_tokens=5, ignore_eos=True)
    replies.step(4)
    late = replies.add(PROMPT, max_tokens=max_tokens)
    replies.step()
    assert replies.result(late) == ("7 8", [7, 8], reason, count)
    assert replies.result(first) == ("7 8 151645 9 10", [7, 8, 151645, 9, 10], "length", 5)


def test_members_end_at_their_own_places(replies, scripted):
    scripted([7, 8, 151645, 9, 10])
    ids = [
        replies.add(PROMPT, max_tokens=5),
        replies.add(PROMPT, max_tokens=1),
        replies.add(PROMPT, max_tokens=5, stop=["8"]),
        replies.add(PROMPT, max_tokens=4, ignore_eos=True),
        replies.add(PROMPT, max_tokens=3, ignore_eos=True),
    ]
    replies.finish()
    assert [replies.result(i) for i in ids] == [
        ("7 8", [7, 8], "stop", 2),
        ("7", [7], "length", 1),
        ("7 ", [7, 8], "stop", 2),
        ("7 8 151645 9", [7, 8, 151645, 9], "length", 4),
        ("7 8 151645", [7, 8, 151645], "length", 3),
    ]


def test_late_request_with_stop_strings_starts_its_own(replies):
    first = replies.add(PROMPT)
    replies.step(3)
    late = replies.add(PROMPT, stop=["never"])
    later = replies.add(PROMPT)
    replies.step()
    stats = replies.engine.stats()
    assert (stats["num_running"], stats["shared_requests"]) == (2, 1)
    assert len(replies.outputs[later]) == len(replies.outputs[late]) == 1
    replies.finish()
    assert replies.text(first) == replies.text(late) == replies.text(later)


def test_the_newest_computation_stays_open_when_an_older_one_ends(replies):
    first = replies.add(PROMPT)
    replies.step()
    second = replies.add(PROMPT, stop=["never"])
    replies.step()
    replies.engine.abort(first)
    third = replies.add(PROMPT)
    replies.finish()
    assert replies.text(second) == replies.text(third)
    assert replies.engine.stats()["shared_requests"] == 1


def test_first_member_may_leave(replies):
    first, second = replies.add(PROMPT), replies.add(PROMPT)
    other = replies.add(PROMPT[:9])
    replies.step(2)
    replies.engine.abort(first)
    replies.engine.abort(first)
    third = replies.add(PROMPT, max_tokens=20)
    replies.finish()

    assert len(replies.outputs[first]) == 2
    assert replies.result(third)[0].startswith(replies.result(second)[0])
    assert (replies.result(second)[3], replies.result(third)[3]) == (12, 20)
    assert replies.result(other)[3] == 12
    assert replies.engine.stats()["active_blocks"] == 0


def test_last_member_that_leaves_frees_the_blocks(replies):
    ids = [replies.add(PROMPT) for _ in range(3)]
    replies.step(2)
    for request_id in ids[:2]:
        replies.engine.abort(request_id)
    assert replies.engine.stats()["num_running"] == 1
    replies.engine.abort(ids[2])
    stats = replies.engine.stats()
    assert (stats["num_running"], stats["active_blocks"]) == (0, 0)
    assert not replies.engine.has_unfinished_requests()

    again = replies.add(PROMPT)
    replies.finish()
    assert replies.result(again)[3] == 12


def test_a_limit_that_cannot_be_raised_is_refused_as_before(tiny_checkpoint):
    replies = Replies(make_engine(tiny_checkpoint, num_blocks=3))
    first = replies.add(PROMPT)
    with pytest.raises(ValueError):
        replies.add(PROMPT, max_tokens=40)
    replies.finish()
    assert replies.result(first)[3] == 12


def test_late_member_gets_no_half_characters(replies, scripted):
    data = "é😀!".encode()
    scripted(data)
    replies.engine.tokenizer = ByteTokenizer()
    first = replies.add(PROMPT, max_tokens=len(data))
    replies.step(3)
    late = replies.add(PROMPT, max_tokens=len(data))
    cut = replies.add(PROMPT, max_tokens=3)
    replies.step()
    assert replies.outputs[late][0].new_text == "é"
    replies.finish()
    assert replies.text(first) == replies.text(late) == "é😀!"
    assert replies.text(cut) == "é\ufffd"
