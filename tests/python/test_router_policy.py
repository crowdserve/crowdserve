import os
import random

import pytest

from crowdserve.router.__main__ import parse_args
from crowdserve.router.policy import Replica, Router
from crowdserve.router.tree import RadixTree


def test_tree_matches_reference_on_random_texts():
    for seed in range(10):
        rng = random.Random(seed)
        tree, texts = RadixTree(10**6), []
        for _ in range(200):
            base = rng.choice(texts) if texts and rng.random() < 0.7 else ""
            text = base[: rng.randint(0, len(base))]
            text += "".join(rng.choice("abé") for _ in range(rng.randint(0, 6)))
            expected = max((len(os.path.commonprefix([text, t])) for t in texts), default=0)
            assert tree.match(text) == expected
            tree.insert(text)
            texts.append(text)
            prefixes = {t[:n] for t in texts for n in range(1, len(t) + 1)}
            assert tree.size() == len(prefixes)
        assert all(tree.match(text) == len(text) for text in texts)


def test_tree_removes_the_least_recently_used_leaves():
    tree = RadixTree(12)
    tree.insert("aaaa1111")
    tree.insert("aaaa2222")
    assert tree.size() == 12
    tree.insert("aaaa1111")
    tree.insert("aaaa33")

    assert tree.match("aaaa1111") == 8
    assert tree.match("aaaa2222") == 4
    assert tree.match("aaaa33") == 6
    assert tree.size() == 10


def test_matching_does_not_count_as_use():
    tree = RadixTree(8)
    tree.insert("aaaa")
    tree.insert("bbbb")
    assert tree.match("aaaa") == 4
    tree.insert("cccc")
    assert [tree.match(text) for text in ("aaaa", "bbbb", "cccc")] == [0, 4, 4]


def test_tree_stays_within_its_size():
    rng = random.Random(0)
    tree = RadixTree(100)
    for _ in range(500):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 150)))
        tree.insert(text)
        assert tree.size() <= 100
        assert tree.match(text) == min(len(text), 100)
    tree.clear()
    assert (tree.size(), tree.match("a")) == (0, 0)


def make_router(loads, policy="prefix-aware", texts=()):
    replicas = [Replica(i, f"http://replica{i}") for i in range(len(loads))]
    for replica, load in zip(replicas, loads, strict=True):
        replica.check_passed()
        replica.poll_finished(load, 0)
    for index, text in texts:
        replicas[index].tree.insert(text)
    return Router(replicas, policy)


def decide(router, text="x" * 10, exclude=()):
    choice = router.start(text, exclude)
    return choice.replica.index, choice.route


def test_long_match_beats_lower_load():
    router = make_router([5, 0], texts=[(0, "x" * 5)])
    choice = router.start("x" * 10)
    assert (choice.replica.index, choice.route) == (0, "prefix")
    assert (choice.matched, choice.length) == (5, 10)


def test_match_below_half_goes_to_the_least_loaded():
    assert decide(make_router([5, 0], texts=[(0, "x" * 4)])) == (1, "load")


@pytest.mark.parametrize(
    ("loads", "expected"),
    [
        ([8, 0], (0, "prefix")),
        ([9, 0], (1, "override")),
        ([27, 18], (0, "prefix")),
        ([28, 18], (1, "override")),
        ([30, 20], (0, "prefix")),
    ],
)
def test_load_override_needs_both_conditions(loads, expected):
    assert decide(make_router(loads, texts=[(0, "x" * 10)])) == expected


def test_ties():
    both = [(0, "x" * 10), (1, "x" * 10)]
    assert decide(make_router([3, 2], texts=both)) == (1, "prefix")
    assert decide(make_router([2, 2], texts=both)) == (0, "prefix")
    assert decide(make_router([1, 0, 0])) == (1, "load")


def test_empty_text_uses_load_and_is_not_learned():
    router = make_router([1, 0])
    assert decide(router, "") == (1, "load")
    assert router.replicas[1].tree.size() == 0


def test_started_requests_count_before_the_next_poll():
    router = make_router([0, 0, 0], "least-loaded")
    choices = [router.start("") for _ in range(4)]
    assert [choice.replica.index for choice in choices] == [0, 1, 2, 0]

    router.finish(choices[1])
    assert decide(router, "") == (1, "load")


def test_load_formula():
    replica = Replica(0, "http://replica")
    replica.in_flight = 3
    assert replica.load == 3
    replica.poll_finished(5, 3)
    assert replica.load == 5
    replica.in_flight = 6
    assert replica.load == 8
    replica.in_flight = 0
    assert replica.load == 2
    replica.poll_finished(0, 2)
    assert replica.load == 0


def test_texts_are_learned_when_sent():
    router = make_router([0, 0, 0])
    assert decide(router, "x" * 10) == (0, "load")
    assert decide(router, "x" * 12) == (0, "prefix")


def test_round_robin_skips_unhealthy_replicas():
    router = make_router([0, 0, 9], "round-robin")
    assert [decide(router)[0] for _ in range(4)] == [0, 1, 2, 0]
    router.replicas[1].check_failed()
    router.replicas[1].check_failed()
    assert [decide(router)[0] for _ in range(3)] == [2, 0, 2]


def test_health_and_exclusion():
    router = make_router([0, 0], texts=[(0, "x" * 10)])
    first, second = router.replicas
    assert decide(router, exclude=[first]) == (1, "load")

    first.check_failed()
    assert first.healthy
    first.check_passed()
    first.check_failed()
    assert first.healthy
    first.check_failed()
    assert not first.healthy
    assert first.tree.size() == 0

    second.check_failed()
    second.check_failed()
    assert router.start("x") is None
    first.check_passed()
    assert decide(router) == (0, "load")


def test_replicas_start_unhealthy():
    assert Router([Replica(0, "http://replica")]).start("x") is None


def test_unknown_policy():
    with pytest.raises(ValueError):
        Router([], "random")


def test_flags():
    args = parse_args(["--replicas", "http://a:1/, https://b:2"])
    assert args.replicas == ["http://a:1", "https://b:2"]
    assert (args.host, args.port, args.policy) == ("127.0.0.1", 9000, "prefix-aware")


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--replicas", ""],
        ["--replicas", "a:1"],
        ["--replicas", "http://a:1,http://a:1/"],
        ["--replicas", "http://a:1", "--policy", "random"],
    ],
)
def test_bad_flags(argv):
    with pytest.raises(SystemExit) as error:
        parse_args(argv)
    assert error.value.code == 2
