from __future__ import annotations

import heapq


class _Node:
    __slots__ = ("children", "edge", "last_used", "parent")

    def __init__(self, edge: str, parent: _Node | None, last_used: int) -> None:
        self.edge = edge
        self.parent = parent
        self.last_used = last_used
        self.children: dict[str, _Node] = {}


def _common_length(edge: str, text: str, start: int) -> int:
    if text.startswith(edge, start):
        return len(edge)
    low, high = 0, min(len(edge), len(text) - start)
    while low < high:
        middle = (low + high + 1) // 2
        if text.startswith(edge[:middle], start):
            low = middle
        else:
            high = middle - 1
    return low


class RadixTree:
    def __init__(self, max_chars: int) -> None:
        self._max_chars = max_chars
        self._clock = 0
        self.clear()

    def clear(self) -> None:
        self._root = _Node("", None, 0)
        self._size = 0

    def size(self) -> int:
        return self._size

    def match(self, text: str) -> int:
        node, position = self._root, 0
        while position < len(text):
            child = node.children.get(text[position])
            if child is None:
                break
            common = _common_length(child.edge, text, position)
            position += common
            if common < len(child.edge):
                break
            node = child
        return position

    def insert(self, text: str) -> None:
        text = text[: self._max_chars]
        self._clock += 1
        node, position = self._root, 0

        while position < len(text):
            child = node.children.get(text[position])
            if child is None:
                child = _Node(text[position:], node, self._clock)
                node.children[text[position]] = child
                self._size += len(child.edge)
                break
            common = _common_length(child.edge, text, position)
            if common < len(child.edge):
                child = self._split(child, common)
            child.last_used = self._clock
            position += common
            node = child

        if self._size > self._max_chars:
            self._trim()

    def _split(self, node: _Node, length: int) -> _Node:
        upper = _Node(node.edge[:length], node.parent, node.last_used)
        node.parent.children[upper.edge[0]] = upper
        node.edge = node.edge[length:]
        node.parent = upper
        upper.children[node.edge[0]] = node
        return upper

    def _trim(self) -> None:
        leaves = []
        stack = [self._root]
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            if not node.children:
                leaves.append((node.last_used, id(node), node))
        heapq.heapify(leaves)

        while self._size > self._max_chars:
            node = heapq.heappop(leaves)[2]
            parent = node.parent
            del parent.children[node.edge[0]]
            self._size -= len(node.edge)
            if not parent.children and parent is not self._root:
                heapq.heappush(leaves, (parent.last_used, id(parent), parent))
