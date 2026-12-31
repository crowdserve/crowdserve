from .allocator import BlockPool

FNV_OFFSET_BASIS = 14695981039346656037
FNV_PRIME = 1099511628211
MASK_64 = 0xFFFFFFFFFFFFFFFF

BLOCK_SIZE = 16
ROOT_PARENT_ID = 0xFFFFFFFF

Entry = tuple[int, tuple[int, ...], int, int]


def _fnv1a64(data: bytes | bytearray) -> int:
    """Calculate a 64-bit FNV-1a hash over a sequence of bytes."""
    hash_value = FNV_OFFSET_BASIS

    for byte in data:
        hash_value ^= byte
        hash_value = (hash_value * FNV_PRIME) & MASK_64

    return hash_value


def _hash_block(parent_hash: int, token_ids: tuple[int, ...]) -> int:
    """Hash one complete block using its parent's hash."""
    payload = bytearray()

    payload.extend(parent_hash.to_bytes(8, byteorder="little", signed=False))

    for token_id in token_ids:
        payload.extend(token_id.to_bytes(4, byteorder="little", signed=True))

    return _fnv1a64(payload)


class PrefixCache:
    def __init__(self, pool: BlockPool, namespace_hash: int):
        self.pool = pool
        self._namespace_hash = namespace_hash

        self._buckets: dict[int, list[Entry]] = {}

        self._metadata: list[int | None] = [None] * pool.capacity()

    @staticmethod
    def namespace_hash(
        model_id: str,
        revision: str,
        dtype: str,
        block_size: int,
    ) -> int:
        value = f"crowdserve-kv-v1|{model_id}|{revision}|{dtype}|{block_size}"
        return _fnv1a64(value.encode("utf-8"))

    def block_hashes(self, token_ids: list[int]) -> list[int]:
        complete_blocks = len(token_ids) // BLOCK_SIZE

        hashes = []
        parent_hash = self._namespace_hash

        for block in range(complete_blocks):
            start = block * BLOCK_SIZE
            block_tokens = tuple(token_ids[start : start + BLOCK_SIZE])

            current_hash = _hash_block(parent_hash, block_tokens)

            hashes.append(current_hash)
            parent_hash = current_hash

        return hashes

    def match(self, token_ids: list[int]) -> list[int]:
        hashes = self.block_hashes(token_ids)

        matched_blocks = []

        for block_index, block_hash in enumerate(hashes):
            bucket = self._buckets.get(block_hash)

            if bucket is None:
                break

            start = block_index * BLOCK_SIZE
            requested_tokens = tuple(token_ids[start : start + BLOCK_SIZE])

            if block_index == 0:
                expected_parent_id = ROOT_PARENT_ID
                expected_parent_generation = 0
            else:
                expected_parent_id = matched_blocks[-1]
                expected_parent_generation = self.pool.generation(expected_parent_id)

            matched_entry = None

            for entry in bucket:
                (
                    _,
                    entry_tokens,
                    entry_parent_id,
                    entry_parent_generation,
                ) = entry

                if (
                    entry_tokens == requested_tokens
                    and entry_parent_id == expected_parent_id
                    and entry_parent_generation == expected_parent_generation
                ):
                    matched_entry = entry
                    break

            if matched_entry is None:
                break

            matched_blocks.append(matched_entry[0])

        return matched_blocks

    def register_block(
        self,
        block_id: int,
        parent_block_id: int,
        parent_generation: int,
        token_ids: list[int],
    ) -> bool:
        if block_id < 0 or block_id >= self.pool.capacity():
            raise IndexError("Invalid child block ID")

        if parent_block_id != ROOT_PARENT_ID and (
            parent_block_id < 0 or parent_block_id >= self.pool.capacity()
        ):
            raise IndexError("Invalid parent block ID")

        if len(token_ids) != BLOCK_SIZE:
            raise ValueError("A registered block must contain exactly 16 tokens")

        if not self.pool.is_allocated(block_id):
            raise ValueError("Child block is not allocated")

        if self._metadata[block_id] is not None:
            raise ValueError("Child block is already registered")

        if parent_block_id == ROOT_PARENT_ID:
            if parent_generation != 0:
                raise ValueError("Root parent generation must be zero")

            parent_hash = self._namespace_hash

        else:
            stored_parent_hash = self._metadata[parent_block_id]

            if stored_parent_hash is None:
                raise ValueError("Parent block is not registered")

            if parent_generation != self.pool.generation(parent_block_id):
                raise ValueError("Parent generation is stale")

            parent_hash = stored_parent_hash

        block_tokens = tuple(token_ids)
        child_hash = _hash_block(parent_hash, block_tokens)

        entry: Entry = (
            block_id,
            block_tokens,
            parent_block_id,
            parent_generation,
        )

        bucket = self._buckets.get(child_hash)

        if bucket is not None:
            for existing_entry in bucket:
                (
                    _existing_block_id,
                    existing_tokens,
                    existing_parent_id,
                    existing_parent_generation,
                ) = existing_entry

                if (
                    existing_tokens == block_tokens
                    and existing_parent_id == parent_block_id
                    and existing_parent_generation == parent_generation
                ):
                    return False

            bucket.append(entry)
            self._metadata[block_id] = child_hash
            return True

        self._buckets[child_hash] = [entry]

        self._metadata[block_id] = child_hash

        return True

    def unregister_block(self, block_id: int) -> None:
        if block_id < 0 or block_id >= self.pool.capacity():
            raise IndexError("Invalid block ID")

        block_hash = self._metadata[block_id]

        if block_hash is None:
            raise ValueError("Block is not registered")

        bucket = self._buckets[block_hash]

        entry_index = None

        for index, entry in enumerate(bucket):
            if entry[0] == block_id:
                entry_index = index
                break

        if entry_index is None:
            raise RuntimeError("PrefixCache metadata and bucket structures are inconsistent")

        bucket.pop(entry_index)

        if not bucket:
            del self._buckets[block_hash]

        self._metadata[block_id] = None

    def is_registered(self, block_id: int) -> bool:
        if block_id < 0 or block_id >= self.pool.capacity():
            raise IndexError("Invalid block ID")

        return self._metadata[block_id] is not None

    def num_entries(self) -> int:
        return sum(len(bucket) for bucket in self._buckets.values())
