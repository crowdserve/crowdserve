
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
        .def("is_allocated", &BlockPool::is_allocated);

    py::class_<BlockAllocator>(m, "BlockAllocator")
        .def(py::init<BlockPool&>(), py::keep_alive<1, 2>())
        .def("allocate", &BlockAllocator::allocate)
        .def("free", &BlockAllocator::free)
        .def("free_count", &BlockAllocator::free_count);
}
