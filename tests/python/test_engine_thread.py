import threading

import pytest
from test_engine import make_engine

import servellm.engine as engine_module
from servellm.engine import generate
from servellm.engine_thread import EngineThread
from servellm.sampling import SamplingParams

TIMEOUT = 30
PARAMS = SamplingParams(temperature=0, max_tokens=8)
ENDLESS = SamplingParams(temperature=0, max_tokens=4000)


class Collector:
    def __init__(self):
        self.text = ""
        self.error = None
        self.calls = 0
        self.started = threading.Event()
        self.done = threading.Event()

    def __call__(self, result):
        assert not self.done.is_set()
        self.calls += 1
        if isinstance(result, Exception):
            self.error = result
            self.done.set()
            return
        self.text += result.new_text
        self.started.set()
        if result.finished:
            self.done.set()


@pytest.fixture
def never_stop(monkeypatch):
    monkeypatch.setattr(engine_module, "sample", lambda logits, params, generator: 7)


@pytest.fixture
def running(tiny_checkpoint):
    thread = EngineThread(make_engine(tiny_checkpoint, max_num_seqs=8))
    thread.start()
    yield thread
    thread.stop()


def test_submissions_from_several_threads_match_generate(tiny_checkpoint, running):
    prompts = [list(range(1000 + 50 * i, 1005 + 53 * i)) for i in range(12)]
    expected = generate(
        make_engine(tiny_checkpoint), [" ".join(map(str, p)) for p in prompts], PARAMS
    )
    collectors = [Collector() for _ in prompts]

    def submit(offset):
        for i in range(offset, len(prompts), 4):
            running.submit(prompts[i], PARAMS, collectors[i])

    submitters = [threading.Thread(target=submit, args=(offset,)) for offset in range(4)]
    for submitter in submitters:
        submitter.start()
    for submitter in submitters:
        submitter.join(TIMEOUT)
    for collector in collectors:
        assert collector.done.wait(TIMEOUT)

    assert [collector.text for collector in collectors] == expected
    assert [collector.error for collector in collectors] == [None] * len(prompts)


def test_bad_request_is_reported_and_others_continue(running):
    bad, good = Collector(), Collector()
    running.submit([], PARAMS, bad)
    running.submit([1000, 1001], PARAMS, good)

    assert bad.done.wait(TIMEOUT)
    assert good.done.wait(TIMEOUT)
    assert isinstance(bad.error, ValueError)
    assert good.error is None


def test_invalid_sampling_does_not_stop_other_requests(running):
    good, bad, later = Collector(), Collector(), Collector()
    running.submit([1000, 1001], SamplingParams(temperature=0, max_tokens=200), good)
    running.submit([1000, 1001], SamplingParams(temperature=-1, max_tokens=4), bad)
    assert bad.done.wait(TIMEOUT)
    running.submit([1000, 1002], PARAMS, later)

    assert good.done.wait(TIMEOUT)
    assert later.done.wait(TIMEOUT)
    assert isinstance(bad.error, ValueError)
    assert (good.error, later.error) == (None, None)


def test_abort_ends_callbacks_and_frees_blocks(never_stop, running):
    aborted, later = Collector(), Collector()
    handle = running.submit([1000, 1001], ENDLESS, aborted)
    assert aborted.started.wait(TIMEOUT)

    handle.abort()
    running.submit([1000, 1001], PARAMS, later)
    assert later.done.wait(TIMEOUT)
    calls = aborted.calls
    running.stop()
    handle.abort()

    assert aborted.calls == calls
    assert aborted.error is None
    assert not aborted.done.is_set()
    assert running.stats()["active_blocks"] == 0


def test_stop_reports_unfinished_requests(never_stop, running):
    collector = Collector()
    running.submit([1000, 1001], ENDLESS, collector)
    assert collector.started.wait(TIMEOUT)

    running.stop()
    running.stop()

    assert isinstance(collector.error, RuntimeError)
    assert running.stats()["active_blocks"] == 0
    with pytest.raises(RuntimeError):
        running.submit([1000], PARAMS, Collector())


def test_submit_before_start_raises(tiny_checkpoint):
    thread = EngineThread(make_engine(tiny_checkpoint))
    with pytest.raises(RuntimeError):
        thread.submit([1000], PARAMS, Collector())
    thread.stop()


def test_failing_step_is_reported_to_every_request(monkeypatch, running):
    def fail(logits, params, generator):
        raise RuntimeError("sampling failed")

    monkeypatch.setattr(engine_module, "sample", fail)
    collectors = [Collector(), Collector()]
    handles = []
    for collector in collectors:
        try:
            handles.append(running.submit([1000, 1001], PARAMS, collector))
        except RuntimeError:
            collector(RuntimeError("sampling failed"))

    for collector in collectors:
        assert collector.done.wait(TIMEOUT)
        assert str(collector.error) == "sampling failed"
    with pytest.raises(RuntimeError):
        running.submit([1000], PARAMS, Collector())


def test_failing_callback_aborts_only_its_request(never_stop, running):
    calls = []

    def broken(result):
        calls.append(result)
        raise KeyError("callback failed")

    good = Collector()
    running.submit([1000, 1001], ENDLESS, broken)
    running.submit([1000, 1002], PARAMS, good)

    assert good.done.wait(TIMEOUT)
    assert good.error is None
    running.stop()
    assert len(calls) == 1
    assert running.stats()["active_blocks"] == 0
