from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from crowdserve.router.tree import RadixTree

POLICIES = ("prefix-aware", "least-loaded", "round-robin")
MAX_TREE_CHARS = 1_000_000
MAX_LOAD_DIFFERENCE = 8
MAX_LOAD_RATIO = 1.5
MIN_MATCH_SHARE = 0.5
FAILED_CHECKS_UNTIL_UNHEALTHY = 2


class Replica:
    def __init__(self, index: int, url: str, max_tree_chars: int = MAX_TREE_CHARS) -> None:
        self.index = index
        self.url = url
        self.tree = RadixTree(max_tree_chars)
        self.healthy = False
        self.in_flight = 0
        self._failed_checks = 0
        self._polled_load = 0
        self._in_flight_at_poll = 0

    @property
    def load(self) -> int:
        return max(0, self._polled_load + self.in_flight - self._in_flight_at_poll)

    def poll_finished(self, load: int, in_flight_when_sent: int) -> None:
        self._polled_load = load
        self._in_flight_at_poll = in_flight_when_sent

    def check_passed(self) -> None:
        self._failed_checks = 0
        self.healthy = True

    def check_failed(self) -> None:
        self._failed_checks += 1
        if self.healthy and self._failed_checks >= FAILED_CHECKS_UNTIL_UNHEALTHY:
            self.healthy = False
            self.tree.clear()


@dataclass(frozen=True)
class Choice:
    replica: Replica
    route: str
    matched: int
    length: int


class Router:
    def __init__(self, replicas: list[Replica], policy: str = "prefix-aware") -> None:
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy: {policy}")
        self.replicas = replicas
        self._policy = policy
        self._next_index = 0

    def start(self, text: str, exclude: Collection[Replica] = ()) -> Choice | None:
        candidates = [r for r in self.replicas if r.healthy and r not in exclude]
        if not candidates:
            return None

        matches = {replica.index: replica.tree.match(text) for replica in candidates}
        replica, route = self._choose(candidates, matches, len(text))
        choice = Choice(replica, route, matches[replica.index], len(text))

        replica.in_flight += 1
        if text:
            replica.tree.insert(text)
        return choice

    def finish(self, choice: Choice) -> None:
        choice.replica.in_flight -= 1

    def _choose(
        self, candidates: list[Replica], matches: dict[int, int], length: int
    ) -> tuple[Replica, str]:
        if self._policy == "round-robin":
            count = len(self.replicas)
            replica = min(candidates, key=lambda r: (r.index - self._next_index) % count)
            self._next_index = (replica.index + 1) % count
            return replica, "round-robin"

        least_loaded = min(candidates, key=lambda r: (r.load, r.index))
        if self._policy == "least-loaded":
            return least_loaded, "load"

        lowest, highest = least_loaded.load, max(r.load for r in candidates)
        if highest - lowest > MAX_LOAD_DIFFERENCE and highest > MAX_LOAD_RATIO * lowest:
            return least_loaded, "override"

        best = min(candidates, key=lambda r: (-matches[r.index], r.load, r.index))
        if length and matches[best.index] >= MIN_MATCH_SHARE * length:
            return best, "prefix"
        return least_loaded, "load"
