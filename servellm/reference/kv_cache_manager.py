from dataclasses import dataclass, field

from .allocator import UINT32_MAX, BlockAllocator, BlockPool
from .cache_evictor import CacheEvictor
from .prefix_cache import ROOT_PARENT_ID, PrefixCache

REQUIRED_BLOCK_SIZE = 16


@dataclass
class _RequestState:
    block_table: list[int] = field(default_factory=list)
    prompt_token_ids: list[int] = field(default_factory=list)
    computed_tokens: int = 0
    num_cached_tokens: int = 0
    registration_stopped: bool = False


class KVCacheManager:
    """Test-only reference for the C++ KVCacheManager bookkeeping (D-019)."""

    def __init__(
        self,
        pool: BlockPool,
        allocator: BlockAllocator,
        prefix_cache: PrefixCache,
        evictor: CacheEvictor,
        block_size: int,
    ) -> None:
        if block_size != REQUIRED_BLOCK_SIZE:
            raise ValueError("KVCacheManager requires a block size of 16")

        self.pool = pool
        self.allocator = allocator
        self.prefix_cache = prefix_cache
        self.evictor = evictor
        self._block_size = block_size
        self._requests: dict[int, _RequestState] = {}

    def can_allocate(self, count: int) -> bool:
        return count <= self.allocator.free_count() + self.evictor.size()

    def _evict_blocks(self, count: int) -> None:
        for _ in range(count):
            victim = self.evictor.pop_lru()
            generation = self.pool.generation(victim)

            if self.pool.ref_count(victim, generation) != 0:
                raise RuntimeError("CacheEvictor contains a referenced block")

            if not self.prefix_cache.is_registered(victim):
                raise RuntimeError("Cached block has no PrefixCache registration")

            # Remove the hash before returning the block to the free list.
            self.prefix_cache.unregister_block(victim)
            self.allocator.free([victim])

    def allocate_for_prefill(
        self,
        request_id: int,
        prompt_token_ids: list[int],
        cached_block_ids: list[int],
    ) -> bool:
        if request_id in self._requests:
            raise RuntimeError("Request already exists")

        block_size = self._block_size
        prompt_size = len(prompt_token_ids)
        prompt_blocks = (prompt_size + block_size - 1) // block_size

        # Always leave at least the final prompt token to be computed.
        max_cached_blocks = 0 if prompt_size == 0 else (prompt_size - 1) // block_size

        if len(cached_block_ids) > max_cached_blocks:
            raise ValueError("Cached prefix must leave at least one prompt token to compute")

        # Validate the cached prefix before changing references or LRU state.
        seen: set[int] = set()
        cached_blocks_to_reactivate = 0

        for block_id in cached_block_ids:
            if block_id in seen:
                raise ValueError("Cached prefix contains a duplicate block ID")

            seen.add(block_id)

            if not self.pool.is_allocated(block_id) or not self.prefix_cache.is_registered(
                block_id
            ):
                raise RuntimeError("Cached prefix contains an unavailable or unregistered block")

            generation = self.pool.generation(block_id)
            references = self.pool.ref_count(block_id, generation)

            if self.evictor.contains(block_id):
                if references != 0:
                    raise RuntimeError("Cached block unexpectedly has active references")

                cached_blocks_to_reactivate += 1
            elif references == 0:
                raise RuntimeError("Unreferenced registered block is missing from CacheEvictor")

            if references == UINT32_MAX:
                raise RuntimeError("Block reference count overflow")

        new_blocks = prompt_blocks - len(cached_block_ids)

        # Reactivated cache hits leave the evictor, so they count against capacity.
        if not self.can_allocate(new_blocks + cached_blocks_to_reactivate):
            return False

        state = _RequestState(
            block_table=list(cached_block_ids),
            prompt_token_ids=list(prompt_token_ids),
            computed_tokens=len(cached_block_ids) * block_size,
            num_cached_tokens=len(cached_block_ids) * block_size,
        )
        self._requests[request_id] = state

        # R2: reference the cached prefix before allocating the suffix.
        for block_id in cached_block_ids:
            if self.evictor.contains(block_id):
                self.evictor.remove(block_id)

            self.pool.incref(block_id, self.pool.generation(block_id))

        # Evict only the shortfall after using already-free blocks.
        blocks_to_evict = max(0, new_blocks - self.allocator.free_count())
        self._evict_blocks(blocks_to_evict)

        for block_id in self.allocator.allocate(new_blocks):
            self.pool.incref(block_id, self.pool.generation(block_id))
            state.block_table.append(block_id)

        return True

    def register_completed_blocks(self, request_id: int, computed_tokens: int) -> None:
        request = self._requests.get(request_id)

        if request is None:
            raise RuntimeError("Unknown request ID")

        if computed_tokens < request.computed_tokens:
            raise ValueError("Computed token count cannot move backwards")

        if computed_tokens > len(request.block_table) * self._block_size:
            raise ValueError("Computed token count exceeds the request's block table")

        if request.registration_stopped:
            request.computed_tokens = computed_tokens
            return

        # D-015: only complete blocks wholly inside the original prompt.
        eligible_tokens = min(computed_tokens, len(request.prompt_token_ids))
        complete_prompt_blocks = eligible_tokens // self._block_size

        # Parent to child.
        for i in range(complete_prompt_blocks):
            block_id = request.block_table[i]

            # Matched prefix blocks are already registered.
            if self.prefix_cache.is_registered(block_id):
                continue

            if i == 0:
                parent_id = ROOT_PARENT_ID
                parent_generation = 0
            else:
                parent_id = request.block_table[i - 1]
                parent_generation = self.pool.generation(parent_id)

            start = i * self._block_size
            block_tokens = request.prompt_token_ids[start : start + self._block_size]

            registered = self.prefix_cache.register_block(
                block_id, parent_id, parent_generation, block_tokens
            )

            if not registered:
                # R3: do not register descendants of a duplicate block.
                request.registration_stopped = True
                break

        request.computed_tokens = computed_tokens

    def append_slot(self, request_id: int) -> bool:
        request = self._requests.get(request_id)

        if request is None:
            raise RuntimeError("Unknown request ID")

        # The next token position determines the required block.
        required_block = request.computed_tokens // self._block_size

        if required_block < len(request.block_table):
            return True

        if required_block != len(request.block_table):
            raise RuntimeError("Request block table is inconsistent with computed token count")

        # R4: check capacity before evicting anything.
        if not self.can_allocate(1):
            return False

        if self.allocator.free_count() == 0:
            self._evict_blocks(1)

        block_id = self.allocator.allocate(1)[0]
        self.pool.incref(block_id, self.pool.generation(block_id))
        request.block_table.append(block_id)

        return True

    def free_request(self, request_id: int) -> None:
        request = self._requests.get(request_id)

        if request is None:
            raise RuntimeError("Unknown request ID")

        # R1: release blocks tail first.
        for block_id in reversed(request.block_table):
            remaining = self.pool.decref(block_id, self.pool.generation(block_id))

            # Another request still references this block.
            if remaining != 0:
                continue

            if self.prefix_cache.is_registered(block_id):
                self.evictor.add(block_id)  # ACTIVE -> CACHED
            else:
                self.allocator.free([block_id])  # ACTIVE -> FREE

        del self._requests[request_id]

    def block_table(self, request_id: int) -> list[int]:
        request = self._requests.get(request_id)

        if request is None:
            raise RuntimeError("Unknown request ID")

        return list(request.block_table)

    def num_cached_blocks(self) -> int:
        return self.evictor.size()
