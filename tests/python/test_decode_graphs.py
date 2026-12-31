"""M15: decode steps from fixed buffers and recorded graphs (SPEC section 9, D-062)."""

from types import SimpleNamespace

import pytest
import torch
from test_engine import concurrent_expected, concurrent_prompts, make_engine  # noqa: F401
from test_generation import IdTokenizer

from crowdserve.config import EngineConfig
from crowdserve.decode_graphs import DecodeGraphs, graph_sizes, only_decodes
from crowdserve.engine import LLMEngine, generate
from crowdserve.model.loader import load_model
from crowdserve.runtime import BLOCK_SIZE, to_model_inputs
from crowdserve.sampling import SamplingParams


def use_stand_in_graphs(engine, monkeypatch) -> list[int]:
    """Give a CPU engine decode graphs that run the padded step instead of replaying it."""
    replayed = []

    def record(self, size):
        def replay():
            replayed.append(size)
            self._run_model(size)

        return SimpleNamespace(replay=replay)

    monkeypatch.setattr(DecodeGraphs, "_record", record)
    engine.decode_graphs = DecodeGraphs(engine.model, engine.kv_cache, engine.config)
    return replayed


def count_replays(engine, monkeypatch) -> list[int]:
    replayed = []
    original = engine.decode_graphs.replay
    monkeypatch.setattr(
        engine.decode_graphs, "replay", lambda size: replayed.append(size) or original(size)
    )
    return replayed


@pytest.mark.parametrize(
    ("max_num_seqs", "sizes"),
    [
        (1, [1]),
        (2, [1, 2]),
        (3, [1, 2, 3]),
        (8, [1, 2, 4, 8]),
        (12, [1, 2, 4, 8, 12]),
        (16, [1, 2, 4, 8, 16]),
        (20, [1, 2, 4, 8, 16, 20]),
        (64, [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]),
    ],
)
def test_sizes(max_num_seqs, sizes):
    assert graph_sizes(max_num_seqs) == sizes


def test_no_graphs_on_the_cpu(tiny_checkpoint):
    assert make_engine(tiny_checkpoint).decode_graphs is None


def check_one_step(engine, rows):
    for number in range(rows):
        prompt = list(range(1000 + 50 * number, 1000 + 50 * number + 14 + 5 * number))
        engine.add_request(prompt, SamplingParams(temperature=0, max_tokens=8))
    engine.step()
    scheduled = engine.runtime.schedule()
    assert only_decodes(scheduled) and len(scheduled.request_ids) == rows

    before = [(k.clone(), v.clone()) for k, v in engine.kv_cache]
    size = engine.decode_graphs.load(scheduled)
    actual = engine.decode_graphs.replay(size)[:rows].clone()
    assert size == min(s for s in graph_sizes(engine.config.max_num_seqs) if s >= rows)

    allowed = torch.zeros((engine.num_blocks + 1) * BLOCK_SIZE, dtype=torch.bool)
    allowed[torch.from_numpy(scheduled.slot_mapping)] = True
    assert int(allowed.sum()) == rows
    allowed[engine.num_blocks * BLOCK_SIZE] = True
    for old, new in zip(before, engine.kv_cache, strict=True):
        for old_tensor, new_tensor in zip(old, new, strict=True):
            changed = (old_tensor != new_tensor).flatten(0, 1).flatten(1).any(dim=1).cpu()
            assert changed.any()
            assert not (changed & ~allowed).any()
            new_tensor.copy_(old_tensor)

    input_ids, positions, metadata = to_model_inputs(scheduled, engine.device, BLOCK_SIZE)
    with torch.no_grad():
        expected = engine.model(
            input_ids, positions, kv_cache=engine.kv_cache, attn_metadata=metadata
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("rows", [1, 3, 8, 9])
def test_padded_step_matches_a_normal_step(tiny_checkpoint, monkeypatch, rows):
    engine = make_engine(tiny_checkpoint, max_num_seqs=20, num_blocks=64)
    use_stand_in_graphs(engine, monkeypatch)
    check_one_step(engine, rows)


def test_padding_rows_point_only_at_the_extra_block(tiny_checkpoint, monkeypatch):
    engine = make_engine(tiny_checkpoint, max_num_seqs=8, max_model_len=100, num_blocks=16)
    use_stand_in_graphs(engine, monkeypatch)
    for start in (1000, 2000, 3000):
        engine.add_request(list(range(start, start + 20)), SamplingParams(max_tokens=8))
    engine.step()
    scheduled = engine.runtime.schedule()
    graphs = engine.decode_graphs
    for buffer in (graphs._input_ids, graphs._positions, graphs._context_lens):
        buffer.fill_(77)
    graphs._block_tables.fill_(77)

    assert graphs.load(scheduled) == 4
    assert graphs._input_ids[:4].tolist() == [*scheduled.input_token_ids, 0]
    assert graphs._positions[:4].tolist() == [20, 20, 20, 0]
    assert graphs._context_lens[:4].tolist() == [21, 21, 21, 1]
    assert graphs._slot_mapping[:4].tolist() == [*scheduled.slot_mapping, 16 * BLOCK_SIZE]
    assert graphs._query_start_loc.tolist() == list(range(9))
    tables = graphs._block_tables[:4].tolist()
    assert tables[:3] == [[*row, *[-1] * 5] for row in scheduled.block_tables.tolist()]
    assert tables[3] == [16, *[-1] * 6]


def check_joining_and_leaving(engine, replayed, expected):
    params = SamplingParams(temperature=0, max_tokens=32)
    short = SamplingParams(temperature=0, max_tokens=7)
    waiting = concurrent_prompts()
    texts, shortened = {}, set()

    while waiting or engine.has_unfinished_requests():
        for _ in range(min(3, len(waiting))):
            prompt = IdTokenizer().encode(waiting.pop(0))
            ends_early = len(texts) % 3 == 0
            request_id = engine.add_request(prompt, short if ends_early else params)
            texts[request_id] = ""
            if ends_early:
                shortened.add(request_id)
        for _ in range(4):
            for output in engine.step():
                texts[output.request_id] += output.new_text

    for request_id, text in texts.items():
        full = expected[request_id]
        assert text and full.startswith(text) if request_id in shortened else text == full
    assert len(set(replayed)) > 3
    assert engine.stats()["num_preemptions"] > 0
    assert engine.stats()["active_blocks"] == 0


@pytest.mark.parametrize("caching", [False, True])
def test_requests_that_join_and_leave_match_m2(
    tiny_checkpoint,
    concurrent_expected,  # noqa: F811
    monkeypatch,
    caching,
):
    engine = make_engine(tiny_checkpoint, caching=caching, max_num_seqs=20, num_blocks=20)
    replayed = use_stand_in_graphs(engine, monkeypatch)
    check_joining_and_leaving(engine, replayed, concurrent_expected)


def test_steps_with_a_prefill_do_not_use_a_graph(tiny_checkpoint, monkeypatch):
    engine = make_engine(tiny_checkpoint, max_num_seqs=4)
    replayed = use_stand_in_graphs(engine, monkeypatch)
    params = SamplingParams(temperature=0, max_tokens=8)
    engine.add_request(list(range(1000, 1010)), params)
    engine.step()
    assert replayed == []
    engine.step()
    assert replayed == [1]
    engine.add_request(list(range(2000, 2010)), params)
    engine.step()
    assert replayed == [1]
    engine.step()
    assert replayed == [1, 2]


def cuda_engine(tiny_checkpoint, **changes) -> LLMEngine:
    values = {"device": "cuda", "dtype": "float32", "num_blocks": 20, "max_num_seqs": 20}
    config = EngineConfig(model_path=str(tiny_checkpoint), **(values | changes))
    return LLMEngine(config, tokenizer=IdTokenizer())


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 3, 8, 9])
def test_replayed_step_matches_a_normal_step(tiny_checkpoint, rows):
    check_one_step(cuda_engine(tiny_checkpoint, num_blocks=64), rows)


@pytest.mark.gpu
@pytest.mark.parametrize("caching", [False, True])
def test_replayed_requests_match_m2(
    tiny_checkpoint,
    concurrent_expected,  # noqa: F811
    monkeypatch,
    caching,
):
    engine = cuda_engine(tiny_checkpoint, enable_prefix_caching=caching)
    check_joining_and_leaving(engine, count_replays(engine, monkeypatch), concurrent_expected)


@pytest.mark.gpu
def test_graphs_can_be_turned_off(tiny_checkpoint):
    on = cuda_engine(tiny_checkpoint)
    off = cuda_engine(tiny_checkpoint, enable_cuda_graphs=False)
    params = SamplingParams(temperature=0, max_tokens=32)
    assert on.decode_graphs is not None and off.decode_graphs is None
    assert generate(on, concurrent_prompts(), params) == generate(off, concurrent_prompts(), params)


@pytest.mark.gpu
@pytest.mark.hf_weights
def test_real_model_graphs_need_little_memory(weights_dir):
    config = EngineConfig(model_path=str(weights_dir), num_blocks=1024)
    engine = LLMEngine(config, model=load_model(config))
    graphs = engine.decode_graphs
    print(f"{len(graphs.sizes)} graphs, {graphs.recording_seconds:.1f} s, {graphs.memory_bytes} B")
    assert graphs.memory_bytes < 256e6
