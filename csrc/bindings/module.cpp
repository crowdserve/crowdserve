
#include "prefix_cache.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "block_allocator.hpp"
#include "block_pool.hpp"

namespace py = pybind11;
using namespace servellm;

PYBIND11_MODULE(_runtime, m) {

    m.doc() = "ServeLLM native C++ runtime";

    py::class_<BlockPool>(m, "BlockPool")
        .def(py::init<std::size_t>())
        .def("capacity", &BlockPool::capacity)
        .def("free_count", &BlockPool::free_count)
        .def("is_allocated", &BlockPool::is_allocated)
        .def("generation", &BlockPool::generation);

    py::class_<BlockAllocator>(m, "BlockAllocator")
        .def(py::init<BlockPool&>(), py::keep_alive<1, 2>())
        .def("allocate", &BlockAllocator::allocate)
        .def("free", &BlockAllocator::free)
        .def("free_count", &BlockAllocator::free_count);

    py::class_<PrefixCache>(m, "PrefixCache")
        .def(
            py::init<BlockPool&, std::uint64_t>(),
            py::keep_alive<1, 2>()
        )
        .def_static(
            "namespace_hash",
            &PrefixCache::namespace_hash
        )
        .def(
            "block_hashes",
            &PrefixCache::block_hashes
        )
        .def(
            "match",
            &PrefixCache::match
        )
        .def(
            "register_block",
            &PrefixCache::register_block
        )
        .def(
            "unregister_block",
            &PrefixCache::unregister_block
        )
        .def(
            "num_entries",
            &PrefixCache::num_entries
        );
}
