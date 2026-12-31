import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from test_benchmark_engine import load

START = datetime(2024, 1, 1, tzinfo=UTC)


@pytest.fixture(scope="module")
def script():
    return load("count_repeats")


def conversation(seconds, user, *texts):
    """The user's messages and the replies to them, one minute apart."""
    messages = []
    for number, text in enumerate(texts):
        moment = START + timedelta(seconds=seconds + 60 * number)
        messages += [
            {"role": "user", "content": text, "timestamp": None, "hashed_ip": user},
            {"role": "assistant", "content": f"to {text}", "timestamp": moment, "hashed_ip": None},
        ]
    return {"timestamp": START, "hashed_ip": user, "conversation": messages}


def all_requests(script, *conversations):
    return [request for each in conversations for request in script.requests(each)]


def test_request_is_the_whole_conversation(script):
    one, two, other_start = (
        conversation(0, "a", "hi", "more"),
        conversation(0, "b", "hi", "more"),
        conversation(0, "a", "hello", "more"),
    )
    first, second = script.requests(one)
    assert [first.is_first, second.is_first] == [True, False]
    assert second.seconds - first.seconds == 60
    assert first.user == "a"
    assert [request.prompt for request in script.requests(two)] == [first.prompt, second.prompt]
    assert second.prompt not in {request.prompt for request in script.requests(other_start)}


def test_empty_messages_are_left_out(script):
    assert [request.is_first for request in script.requests(conversation(0, "a", " ", "x"))] == [
        False
    ]


def test_message_without_a_reply_uses_the_time_of_the_conversation(script):
    unanswered = conversation(100, "a", "hi")
    unanswered["conversation"].pop()
    (request,) = script.requests(unanswered)
    assert request.seconds == START.timestamp()


def test_counting(script):
    found = all_requests(
        script,
        conversation(0, "a", "same"),
        conversation(5, "a", "same"),
        conversation(30, "b", "same"),
        *(conversation(40 + n, "c", f"other {n}") for n in range(16)),
        conversation(5000, "a", "same"),
    )
    result = script.count(reversed(found))
    assert (result["requests"], result["users"]) == (20, 3)
    anybody, others = result["equal_to_one_before"].values()
    assert anybody["at any time"] == pytest.approx(3 / 20)
    assert others["at any time"] == pytest.approx(2 / 20)
    assert anybody["within_requests"]["10"] == pytest.approx(2 / 20)
    assert anybody["within_requests"]["100"] == pytest.approx(3 / 20)
    assert others["within_requests"]["10"] == pytest.approx(1 / 20)
    assert list(anybody["within_seconds"].values()) == pytest.approx([1 / 20, 2 / 20, 2 / 20, 0.15])


def test_report_from_files(script, tmp_path, capsys, monkeypatch):
    pyarrow = pytest.importorskip("pyarrow")
    monkeypatch.syspath_prepend(Path(__file__).parents[2] / "benchmarks")
    from pyarrow import parquet

    rows = [conversation(n, f"user {n}", "secret text", f"{n}") for n in range(4)]
    for number in range(2):
        table = pyarrow.Table.from_pylist(rows[2 * number : 2 * number + 2])
        parquet.write_table(table, tmp_path / f"{number}.parquet")
    script.main(["--data", str(tmp_path), "--json", str(tmp_path / "result.json")])
    text = capsys.readouterr().out
    assert "8 requests from 4 users" in text
    assert "| at any time before it | 37.500% | 37.500% |" in text
    assert "| at any time before it | 75.000% | 75.000% |" in text
    assert "secret" not in text + (tmp_path / "result.json").read_text()
    assert json.loads((tmp_path / "result.json").read_text())["files"] == 2


def test_folder_without_files(script, tmp_path):
    with pytest.raises(FileNotFoundError, match="no parquet files"):
        script.main(["--data", str(tmp_path)])
