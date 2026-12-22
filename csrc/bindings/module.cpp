
#include "prefix_cache.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>

#include "block_allocator.hpp"
#include "block_pool.hpp"
#include "cache_evictor.hpp"
#include "kv_cache_manager.hpp"
#include "runtime.hpp"

namespace py = pybind11;
using namespace servellm;

namespace {

// Copies a C++ vector into a new 1-D NumPy array of the same element type.
template <typename T>
py::array_t<T> to_numpy(const std::vector<T>& values) {
    py::array_t<T> array(static_cast<py::ssize_t>(values.size()));
    if (!values.empty()) {
        std::memcpy(array.mutable_data(), values.data(), values.size() * sizeof(T));
    }
    return array;
}

// Builds servellm.runtime.SchedulerOutput (SPEC section 6 names and dtypes) from the C++ struct.
py::object to_python(const SchedulerOutput& output) {
    const auto num_requests = static_cast<py::ssize_t>(output.request_ids.size());
    const auto width = static_cast<py::ssize_t>(output.block_table_width);

    py::array_t<std::int32_t> block_tables({num_requests, width});
    if (!output.block_tables.empty()) {
        std::memcpy(
            block_tables.mutable_data(),
            output.block_tables.data(),
            output.block_tables.size() * sizeof(std::int32_t)
        );
    }

    py::object scheduler_output =
        py::module_::import("servellm.runtime").attr("SchedulerOutput");

    return scheduler_output(
        py::arg("request_ids") = to_numpy(output.request_ids),
        py::arg("is_prefill") = to_numpy(output.is_prefill).attr("astype")("bool"),
        py::arg("input_token_ids") = to_numpy(output.input_token_ids),
        py::arg("query_start_loc") = to_numpy(output.query_start_loc),
        py::arg("positions") = to_numpy(output.positions),
        py::arg("num_cached_tokens") = to_numpy(output.num_cached_tokens),
        py::arg("context_lens") = to_numpy(output.context_lens),
        py::arg("block_tables") = block_tables,
        py::arg("slot_mapping") = to_numpy(output.slot_mapping)
    );
}

}  // namespace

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

    // --------------------------------------------------
    // Runtime (M7, D-037)
    // --------------------------------------------------

    py::class_<Runtime>(m, "Runtime")
        .def(
            py::init<
                std::size_t,
                std::size_t,
                std::size_t,
                std::size_t,
                std::size_t,
                std::uint64_t,
                bool,
                bool
            >(),
            py::arg("num_blocks"),
            py::arg("block_size"),
            py::arg("max_model_len"),
            py::arg("max_num_batched_tokens"),
            py::arg("max_num_seqs"),
            py::arg("namespace_hash"),
            py::arg("enable_prefix_caching"),
            py::arg("enable_reply_caching")
        )
        .def(
            "add_request",
            &Runtime::add_request,
            py::arg("request_id"),
            py::arg("prompt_token_ids"),
            py::arg("max_new_tokens")
        )
        .def("schedule", [](Runtime& runtime) { return to_python(runtime.schedule()); })
        .def(
            "update",
            &Runtime::update,
            py::arg("sampled_token_ids"),
            py::arg("finished_request_ids")
        )
        .def("abort", &Runtime::abort, py::arg("request_id"))
        .def("stats", &Runtime::stats);
}
