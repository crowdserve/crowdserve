import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_engine import make_engine
from test_generation import IdTokenizer

import crowdserve.tokenizer
from crowdserve.engine import generate
from crowdserve.sampling import SamplingParams


class ChatTokenizer(IdTokenizer):
    tokenizer = SimpleNamespace(vocab_size=3000)

    def __init__(self, model_path=None):
        pass

    def apply_chat(self, messages):
        return self.encode(" ".join(message["content"] for message in messages))


@pytest.fixture(scope="module")
def script():
    path = Path(__file__).parents[2] / "benchmarks" / "benchmark_multi_turn.py"
    spec = importlib.util.spec_from_file_location("benchmark_multi_turn", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def small_options(script, **changes):
    values = {"users": 3, "turns": 2, "max_tokens": 24, "warmup_runs": 0, "runs": 1}
    values |= {"system_tokens": 40, "user_tokens": 10, "mean_start_gap": 0, "mean_think_time": 0}
    return script.Options(**(values | changes))


def test_benchmark_shows_reuse_of_replies(script, tiny_checkpoint):
    results = script.benchmark(
        lambda on: make_engine(tiny_checkpoint, max_num_seqs=1, reply_caching=on),
        ChatTokenizer(),
        small_options(script),
        (1000, 3000),
    )
    off, on = results["runs"]["off"][0], results["runs"]["on"][0]

    assert results["identical_replies_share"] == 1
    assert set(off["time_to_first_token_seconds"]) == {"1", "2"}
    assert off["prompt_tokens"] == on["prompt_tokens"]
    assert off["prefill_tokens_computed"] + off["prefix_tokens_reused"] == off["prompt_tokens"]
    assert on["prefill_tokens_computed"] + on["prefix_tokens_reused"] == on["prompt_tokens"]
    assert (off["prefix_tokens_reused"], on["prefix_tokens_reused"]) == (208, 256)
    assert on["retokenization_mismatch_rate"] == 0
    assert on["median_matching_share_of_reply"] == 1


def test_command_writes_both_result_files(script, tiny_checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(crowdserve.tokenizer, "Tokenizer", ChatTokenizer)
    monkeypatch.setattr(script, "RESULTS_DIR", tmp_path)
    command = f"--model {tiny_checkpoint} --device cpu --num-blocks 64 --users 1 --turns 1"
    script.main(f"{command} --max-tokens 4 --warmup-runs 1 --runs 2 --seed 3".split())

    (markdown,) = tmp_path.glob("*.md")
    (data,) = tmp_path.glob("*.json")
    results = json.loads(data.read_text())
    assert len(results["runs"]["on"]) == 2
    assert results["options"]["seed"] == 3
    assert results["environment"]["config"]["num_blocks"] == 64
    assert "| Time to first token, turn 1 (ms) |" in markdown.read_text()
    assert str(tiny_checkpoint) not in data.read_text() + markdown.read_text()


def test_workload_depends_only_on_the_seed(script):
    options = small_options(script, mean_think_time=2.0, mean_start_gap=0.5)
    first, again, other = (
        script.make_workload(ChatTokenizer(), options, seed, (1000, 3000)) for seed in (1, 1, 2)
    )
    assert first == again
    assert first != other
    assert len(first.system.split()) == 40
    assert [len(message.split()) for message in first.users[0].messages] == [10, 10]
    assert first.users[0].start == 0 < first.users[1].start < first.users[2].start


def test_conversation_stops_before_the_context_is_full(script, tiny_checkpoint):
    options = small_options(script, users=1, turns=5)
    engine = make_engine(tiny_checkpoint, max_model_len=120)
    workload = script.make_workload(ChatTokenizer(), options, 0, (1000, 3000))
    result = script.run_workload(engine, ChatTokenizer(), workload, options)
    assert 1 <= len(result["replies"][0]) < 5


def test_mismatch_is_measured_in_the_next_prompt(script, tiny_checkpoint):
    class LossyTokenizer(ChatTokenizer):
        def apply_chat(self, messages):
            token_ids = super().apply_chat(messages)
            return token_ids[:60] + [7] + token_ids[61:] if len(messages) > 2 else token_ids

    options = small_options(script, users=1, turns=1)
    engine = make_engine(tiny_checkpoint)
    workload = script.make_workload(LossyTokenizer(), options, 0, (1000, 3000))
    result = script.run_workload(engine, LossyTokenizer(), workload, options)
    assert result["retokenization_mismatch_rate"] == 1
    assert result["median_matching_share_of_reply"] == pytest.approx(10 / 24)


def test_percentile_90(script):
    assert script.percentile_90([5.0, 1.0, 3.0, 2.0, 4.0]) == 5.0
    assert script.percentile_90(list(range(1, 11))) == 9
    assert script.percentile_90([7.0]) == 7.0


def test_reply_that_encodes_differently_gives_the_same_output(tiny_checkpoint):
    params = SamplingParams(temperature=0, max_tokens=32)
    prompt = " ".join(map(str, range(1000, 1020)))
    outputs, reused = [], []
    for reply_caching in (False, True):
        engine = make_engine(tiny_checkpoint, reply_caching=reply_caching)
        reply = generate(engine, [prompt], params)[0].split()
        assert len(reply) == 32
        reply[20:22] = ["4242"]
        outputs.append(generate(engine, [f"{prompt} {' '.join(reply)} 3000 3001"], params))
        reused.append(engine.stats()["reused_tokens"])

    assert outputs[0] == outputs[1]
    assert reused == [16, 32]


def test_cpu_name(script, tmp_path):
    path = tmp_path / "cpuinfo"
    assert script.cpu_name(path) == "unknown"
    path.write_text("model\t\t: 85\nmodel name\t: Some CPU\n\nmodel name\t: Some CPU\n")
    assert script.cpu_name(path) == "Some CPU"
    path.write_text("vendor_id\t: V\ncpu family\t: 6\nmodel\t\t: 85\nmodel name\t: unknown\n")
    assert script.cpu_name(path) == "V family 6 model 85"
