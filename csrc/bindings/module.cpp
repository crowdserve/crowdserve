
#include "prefix_cache.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "block_allocator.hpp"
#include "block_pool.hpp"
#include "cache_evictor.hpp"
#include "kv_cache_manager.hpp"

namespace py = pybind11;
using namespace servellm;

PYBIND11_MODULE(_runtime, m) {

    m.doc() = "ServeLLM native C++ runtime";

    // --------------------------------------------------
    // BlockPool
    // --------------------------------------------------

    py::class_<BlockPool>(m, "BlockPool")
        .def(py::init<std::size_t>())
        .def("capacity", &BlockPool::capacity)
        .def("free_count", &BlockPool::free_count)
        .def("is_allocated", &BlockPool::is_allocated)
        .def("generation", &BlockPool::generation)
        .def("incref", &BlockPool::incref)
        .def("decref", &BlockPool::decref)
        .def("ref_count", &BlockPool::ref_count);

    // --------------------------------------------------
    // BlockAllocator
    // --------------------------------------------------

    py::class_<BlockAllocator>(m, "BlockAllocator")
        .def(py::init<BlockPool&>(), py::keep_alive<1, 2>())
        .def("allocate", &BlockAllocator::allocate)
        .def("free", &BlockAllocator::free)
        .def("free_count", &BlockAllocator::free_count);

    // --------------------------------------------------
    // PrefixCache
    // --------------------------------------------------

    py::class_<PrefixCache>(m, "PrefixCache")
        .def(
            py::init<BlockPool&, std::uint64_t>(),
            py::keep_alive<1, 2>()
        )
        .def_static(
            "namespace_hash",
            &PrefixCache::namespace_hash
        )
        .def("block_hashes", &PrefixCache::block_hashes)
        .def("match", &PrefixCache::match)
        .def("register_block", &PrefixCache::register_block)
        .def("unregister_block", &PrefixCache::unregister_block)
        .def("is_registered", &PrefixCache::is_registered)
        .def("num_entries", &PrefixCache::num_entries);

    // --------------------------------------------------
    // CacheEvictor
    // --------------------------------------------------

    py::class_<CacheEvictor>(m, "CacheEvictor")
        .def(py::init<>())
        .def("add", &CacheEvictor::add)
        .def("remove", &CacheEvictor::remove)
        .def("contains", &CacheEvictor::contains)
        .def("pop_lru", &CacheEvictor::pop_lru)
        .def("size", &CacheEvictor::size);

    // --------------------------------------------------
    // KVCacheManager
    // --------------------------------------------------

    py::class_<KVCacheManager>(m, "KVCacheManager")
        .def(
            py::init<
                BlockPool&,
                BlockAllocator&,
                PrefixCache&,
                CacheEvictor&,
                std::size_t
            >(),
            py::keep_alive<1, 2>(),
            py::keep_alive<1, 3>(),
            py::keep_alive<1, 4>(),
            py::keep_alive<1, 5>()
        )
        .def("can_allocate", &KVCacheManager::can_allocate)
        .def(
            "allocate_for_prefill",
            &KVCacheManager::allocate_for_prefill
        )
        .def(
            "register_completed_blocks",
            &KVCacheManager::register_completed_blocks
        )
        .def("append_slot", &KVCacheManager::append_slot)
        .def("free_request", &KVCacheManager::free_request)
        .def("block_table", &KVCacheManager::block_table)
        .def(
            "num_cached_blocks",
            &KVCacheManager::num_cached_blocks
        );
}
