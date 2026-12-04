UINT32_MAX = (1 << 32) - 1


class BlockPool:
    def __init__(self, num_blocks: int):
        if num_blocks < 0:
            raise ValueError("num_blocks cannot be negative")

        if num_blocks > UINT32_MAX:
            raise ValueError("Block pool capacity exceeds BlockId range")

        self._capacity = num_blocks
        self.free_blocks = list(range(num_blocks))
        self.allocated = [False] * num_blocks
        self.generations = [0] * num_blocks
        self.ref_counts = [0] * num_blocks

    def is_allocated(self, block_id: int) -> bool:
        if block_id < 0 or block_id >= self._capacity:
            raise IndexError("Invalid block ID")

        return self.allocated[block_id]

    def capacity(self) -> int:
        return self._capacity

    def generation(self, block_id: int) -> int:
        if block_id < 0 or block_id >= self._capacity:
            raise IndexError("Invalid block ID")

        return self.generations[block_id]

    def incref(self, block_id: int, expected_generation: int) -> None:
        if block_id < 0 or block_id >= self._capacity:
            raise RuntimeError("Invalid block ID")

        if not self.allocated[block_id]:
            raise RuntimeError("Cannot reference an unallocated block")

        if self.generations[block_id] != expected_generation:
            raise RuntimeError("Stale block generation")

        if self.ref_counts[block_id] == UINT32_MAX:
            raise RuntimeError("Block reference count overflow")

        self.ref_counts[block_id] += 1

    def decref(self, block_id: int, expected_generation: int) -> int:
        if block_id < 0 or block_id >= self._capacity:
            raise RuntimeError("Invalid block ID")

        if not self.allocated[block_id]:
            raise RuntimeError("Cannot dereference an unallocated block")

        if self.generations[block_id] != expected_generation:
            raise RuntimeError("Stale block generation")

        if self.ref_counts[block_id] == 0:
            raise RuntimeError("Block reference count is already zero")

        self.ref_counts[block_id] -= 1
        return self.ref_counts[block_id]

    def ref_count(self, block_id: int, expected_generation: int) -> int:
        if block_id < 0 or block_id >= self._capacity:
            raise RuntimeError("Invalid block ID")

        if not self.allocated[block_id]:
            raise RuntimeError("Block is not allocated")

        if self.generations[block_id] != expected_generation:
            raise RuntimeError("Stale block generation")

        return self.ref_counts[block_id]


class BlockAllocator:
    def __init__(self, pool: BlockPool):
        self.pool = pool

    def allocate(self, count: int) -> list[int]:
        # Phase 1: Validate the requested count and available capacity.
        if count < 0:
            raise ValueError("count cannot be negative")

        if count > len(self.pool.free_blocks):
            raise RuntimeError("Insufficient free blocks")

        # Phase 2: Determine the exact LIFO allocation order.
        result = [self.pool.free_blocks[-1 - i] for i in range(count)]

        # Phase 3: Preflight every selected generation.
        for block_id in result:
            if self.pool.generations[block_id] == UINT32_MAX:
                raise OverflowError("Block generation counter would overflow")

        # Phase 4: Mutate only after every selected block passes.
        for block_id in result:
            self.pool.free_blocks.pop()
            self.pool.generations[block_id] += 1
            self.pool.allocated[block_id] = True

        return result

    def free(self, block_ids: list[int]) -> None:
        # Phase 1: Validate the entire batch.
        seen = set()

        for block_id in block_ids:
            if block_id < 0 or block_id >= self.pool.capacity():
                raise IndexError("Invalid block ID")

            if block_id in seen:
                raise ValueError("Duplicate block ID")

            if not self.pool.allocated[block_id]:
                raise ValueError("Block is already free")

            seen.add(block_id)

        # Phase 2: Check reference counts.
        for block_id in block_ids:
            if self.pool.ref_counts[block_id] != 0:
                raise RuntimeError("Cannot free a block with active references")

        # Phase 3: Mutate only after validation.
        for block_id in block_ids:
            self.pool.allocated[block_id] = False
            self.pool.free_blocks.append(block_id)

    def free_count(self) -> int:
        return len(self.pool.free_blocks)
