from collections import OrderedDict


class CacheEvictor:
    """LRU collection of cached, unreferenced physical blocks."""

    def __init__(self) -> None:
        # Oldest entry first, newest entry last.
        self._blocks: OrderedDict[int, None] = OrderedDict()

    def add(self, block_id: int) -> None:
        if block_id in self._blocks:
            raise RuntimeError("Block is already present in CacheEvictor")

        self._blocks[block_id] = None

    def remove(self, block_id: int) -> None:
        if block_id not in self._blocks:
            raise RuntimeError("Block is not present in CacheEvictor")

        del self._blocks[block_id]

    def contains(self, block_id: int) -> bool:
        return block_id in self._blocks

    def pop_lru(self) -> int:
        if not self._blocks:
            raise RuntimeError("Cannot evict from an empty CacheEvictor")

        block_id, _ = self._blocks.popitem(last=False)
        return block_id

    def size(self) -> int:
        return len(self._blocks)
