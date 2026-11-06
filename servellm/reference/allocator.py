class BlockPool:
    def __init__(self, num_blocks: int):
        if num_blocks < 0:
            raise ValueError("num_blocks cannot be negative")

        self.capacity = num_blocks
        self.free_blocks = list(range(num_blocks))
        self.allocated = [False] * num_blocks

    def is_allocated(self, block_id: int) -> bool:
        if block_id < 0 or block_id >= self.capacity:
            raise IndexError("Invalid block ID")

        return self.allocated[block_id]


class BlockAllocator:
    def __init__(self, pool: BlockPool):
        self.pool = pool

    def allocate(self, count: int) -> list[int]:
        if count < 0:
            raise ValueError("count cannot be negative")

        if count > len(self.pool.free_blocks):
            raise RuntimeError("Insufficient free blocks")

        result = []

        for _ in range(count):
            block_id = self.pool.free_blocks.pop()
            self.pool.allocated[block_id] = True
            result.append(block_id)

        return result

    def free(self, block_ids: list[int]) -> None:
        # Phase 1: Validate the entire batch.
        seen = set()

        for block_id in block_ids:
            if block_id < 0 or block_id >= self.pool.capacity:
                raise IndexError("Invalid block ID")

            if block_id in seen:
                raise ValueError("Duplicate block ID")

            if not self.pool.allocated[block_id]:
                raise ValueError("Block is already free")

            seen.add(block_id)

        # Phase 2: Mutate only after validation.
        for block_id in block_ids:
            self.pool.allocated[block_id] = False
            self.pool.free_blocks.append(block_id)

    def free_count(self) -> int:
        return len(self.pool.free_blocks)
