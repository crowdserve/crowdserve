
cmake_minimum_required(VERSION 3.18)

project(CrowdServeRuntime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# --------------------------------------------------
# Python extension
# --------------------------------------------------

pybind11_add_module(_runtime MODULE
    csrc/bindings/module.cpp
    csrc/runtime/block_allocator.cpp
    csrc/runtime/prefix_cache.cpp
    csrc/runtime/cache_evictor.cpp
    csrc/runtime/kv_cache_manager.cpp
    csrc/runtime/request.cpp
    csrc/runtime/scheduler.cpp
    csrc/runtime/runtime.cpp
)

target_include_directories(_runtime PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/runtime
)

install(TARGETS _runtime
    LIBRARY DESTINATION crowdserve
    RUNTIME DESTINATION crowdserve
)

# --------------------------------------------------
# C++ Unit Tests
# --------------------------------------------------

option(CROWDSERVE_BUILD_TESTS "Build C++ unit tests" OFF)

if(CROWDSERVE_BUILD_TESTS)

    include(FetchContent)

    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    )

    FetchContent_MakeAvailable(googletest)

    enable_testing()
    include(GoogleTest)

    option(CROWDSERVE_ENABLE_SANITIZERS
        "Enable AddressSanitizer and UndefinedBehaviorSanitizer"
        OFF
    )

    # BlockAllocator
    add_executable(test_block_allocator
        tests/cpp/test_block_allocator.cpp
        csrc/runtime/block_allocator.cpp
    )

    target_include_directories(test_block_allocator PRIVATE
        csrc/runtime
    )

    target_link_libraries(test_block_allocator PRIVATE
        GTest::gtest_main
    )

    # PrefixCache
    add_executable(test_prefix_cache
        tests/cpp/test_prefix_cache.cpp
        csrc/runtime/prefix_cache.cpp
        csrc/runtime/block_allocator.cpp
    )

    target_include_directories(test_prefix_cache PRIVATE
        csrc/runtime
    )

    target_link_libraries(test_prefix_cache PRIVATE
        GTest::gtest_main
    )

    # CacheEvictor
    add_executable(test_cache_evictor
        tests/cpp/test_cache_evictor.cpp
        csrc/runtime/cache_evictor.cpp
    )

    target_include_directories(test_cache_evictor PRIVATE
        csrc/runtime
    )

    target_link_libraries(test_cache_evictor PRIVATE
        GTest::gtest_main
    )

    # KVCacheManager
    add_executable(test_kv_cache_manager
        tests/cpp/test_kv_cache_manager.cpp
        csrc/runtime/kv_cache_manager.cpp
        csrc/runtime/block_allocator.cpp
        csrc/runtime/prefix_cache.cpp
        csrc/runtime/cache_evictor.cpp
    )

    target_include_directories(test_kv_cache_manager PRIVATE
        csrc/runtime
    )

    target_link_libraries(test_kv_cache_manager PRIVATE
        GTest::gtest_main
    )

    # Runtime (M7)
    add_executable(test_runtime
        tests/cpp/test_runtime.cpp
        csrc/runtime/runtime.cpp
        csrc/runtime/scheduler.cpp
        csrc/runtime/request.cpp
        csrc/runtime/kv_cache_manager.cpp
        csrc/runtime/block_allocator.cpp
        csrc/runtime/prefix_cache.cpp
        csrc/runtime/cache_evictor.cpp
    )

    target_include_directories(test_runtime PRIVATE
        csrc/runtime
    )

    target_link_libraries(test_runtime PRIVATE
        GTest::gtest_main
    )

    # --------------------------------------------------
    # Sanitizers
    # --------------------------------------------------

    if(CROWDSERVE_ENABLE_SANITIZERS)

        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")

            foreach(target
                test_block_allocator
                test_prefix_cache
                test_cache_evictor
                test_kv_cache_manager
                test_runtime
            )

                target_compile_options(${target} PRIVATE
                    -fsanitize=address,undefined
                    -fno-omit-frame-pointer
                )

                target_link_options(${target} PRIVATE
                    -fsanitize=address,undefined
                )

            endforeach()

        else()

            message(FATAL_ERROR
                "Sanitizers are only configured for GCC and Clang"
            )

        endif()

    endif()

    # --------------------------------------------------
    # Register tests
    # --------------------------------------------------

    gtest_discover_tests(test_block_allocator)
    gtest_discover_tests(test_prefix_cache)
    gtest_discover_tests(test_cache_evictor)
    gtest_discover_tests(test_kv_cache_manager)
    gtest_discover_tests(test_runtime)

endif()
