from dataclasses import dataclass, field

from .allocator import UINT32_MAX, BlockAllocator, BlockPool
from .cache_evictor import CacheEvictor
from .prefix_cache import ROOT_PARENT_ID, PrefixCache

REQUIRED_BLOCK_SIZE = 16


@dataclass
class _RequestState:
    block_table: list[int] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    num_prompt_tokens: int = 0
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
        enable_reply_caching: bool = False,
    ) -> None:
        if block_size != REQUIRED_BLOCK_SIZE:
            raise ValueError("KVCacheManager requires a block size of 16")

        self.pool = pool
        self.allocator = allocator
        self.prefix_cache = prefix_cache
        self.evictor = evictor
        self._block_size = block_size
        self._enable_reply_caching = enable_reply_caching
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

            self.prefix_cache.unregister_block(victim)
            self.allocator.free([victim])

    def allocate_for_prefill(
        self,
        request_id: int,
        token_ids: list[int],
        cached_block_ids: list[int],
        num_prompt_tokens: int | None = None,
    ) -> bool:
        if request_id in self._requests:
            raise RuntimeError("Request already exists")

        if num_prompt_tokens is None:
            num_prompt_tokens = len(token_ids)
        if num_prompt_tokens > len(token_ids):
            raise ValueError("num_prompt_tokens exceeds the number of tokens")

        block_size = self._block_size
        prompt_size = len(token_ids)
        prompt_blocks = (prompt_size + block_size - 1) // block_size

        max_cached_blocks = 0 if prompt_size == 0 else (prompt_size - 1) // block_size

        if len(cached_block_ids) > max_cached_blocks:
            raise ValueError("Cached prefix must leave at least one prompt token to compute")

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

        if not self.can_allocate(new_blocks + cached_blocks_to_reactivate):
            return False

        state = _RequestState(
            block_table=list(cached_block_ids),
            token_ids=list(token_ids),
            num_prompt_tokens=num_prompt_tokens,
            computed_tokens=len(cached_block_ids) * block_size,
            num_cached_tokens=len(cached_block_ids) * block_size,
        )
        self._requests[request_id] = state

        for block_id in cached_block_ids:
            if self.evictor.contains(block_id):
                self.evictor.remove(block_id)

            self.pool.incref(block_id, self.pool.generation(block_id))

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

        registrable_tokens = (
            len(request.token_ids) if self._enable_reply_caching else request.num_prompt_tokens
        )
        complete_blocks = min(computed_tokens, registrable_tokens) // self._block_size

        for i in range(complete_blocks):
            block_id = request.block_table[i]

            if self.prefix_cache.is_registered(block_id):
                continue

            if i == 0:
                parent_id = ROOT_PARENT_ID
                parent_generation = 0
            else:
                parent_id = request.block_table[i - 1]
                parent_generation = self.pool.generation(parent_id)

            start = i * self._block_size
            block_tokens = request.token_ids[start : start + self._block_size]

            registered = self.prefix_cache.register_block(
                block_id, parent_id, parent_generation, block_tokens
            )

            if not registered:
                request.registration_stopped = True
                break

        request.computed_tokens = computed_tokens

    def append_token(self, request_id: int, token_id: int) -> None:
        request = self._requests.get(request_id)

        if request is None:
            raise RuntimeError("Unknown request ID")

        if len(request.token_ids) != request.computed_tokens:
            raise RuntimeError("A token can only follow tokens that all have K/V")

        request.token_ids.append(token_id)

    def append_slot(self, request_id: int) -> bool:
        request = self._requests.get(request_id)

        if request is None:
            raise RuntimeError("Unknown request ID")

        required_block = request.computed_tokens // self._block_size

        if required_block < len(request.block_table):
            return True

        if required_block != len(request.block_table):
            raise RuntimeError("Request block table is inconsistent with computed token count")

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

        for block_id in reversed(request.block_table):
            remaining = self.pool.decref(block_id, self.pool.generation(block_id))

            if remaining != 0:
                continue

            if self.prefix_cache.is_registered(block_id):
                self.evictor.add(block_id)
            else:
                self.allocator.free([block_id])

        del self._requests[request_id]

    def block_table(self, request_id: int) -> list[int]:
        request = self._requests.get(request_id)

        if request is None:
            raise RuntimeError("Unknown request ID")

        return list(request.block_table)

    def num_cached_blocks(self) -> int:
        return self.evictor.size()
