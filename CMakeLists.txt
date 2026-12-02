
cmake_minimum_required(VERSION 3.18)

project(ServeLLMRuntime LANGUAGES CXX)

# Require C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Find Python and its extension-module development support
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# Find pybind11
find_package(pybind11 CONFIG REQUIRED)

# Build the Python extension

pybind11_add_module(_runtime MODULE
    csrc/bindings/module.cpp
    csrc/runtime/block_allocator.cpp
    csrc/runtime/prefix_cache.cpp
)

target_include_directories(_runtime PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/runtime
)

# Install the compiled extension into the servellm package
install(TARGETS _runtime
    LIBRARY DESTINATION servellm
    RUNTIME DESTINATION servellm
)

# --------------------------------------------------
# C++ Unit Tests
# --------------------------------------------------

option(SERVELLM_BUILD_TESTS "Build C++ unit tests" OFF)

if(SERVELLM_BUILD_TESTS)

    include(FetchContent)

    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    )

    FetchContent_MakeAvailable(googletest)

    enable_testing()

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


    option(SERVELLM_ENABLE_SANITIZERS
        "Enable AddressSanitizer and UndefinedBehaviorSanitizer"
        OFF
    )

    if(SERVELLM_ENABLE_SANITIZERS)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(test_block_allocator PRIVATE
                -fsanitize=address,undefined
                -fno-omit-frame-pointer
            )

            target_link_options(test_block_allocator PRIVATE
                -fsanitize=address,undefined
            )
        else()
            message(FATAL_ERROR
                "Sanitizers are only configured for GCC and Clang"
            )
        endif()
    endif()


    include(GoogleTest)
    gtest_discover_tests(test_block_allocator)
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

    if(SERVELLM_ENABLE_SANITIZERS)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(test_prefix_cache PRIVATE
                -fsanitize=address,undefined
                -fno-omit-frame-pointer
            )

            target_link_options(test_prefix_cache PRIVATE
                -fsanitize=address,undefined
            )
        else()
            message(FATAL_ERROR
                "Sanitizers are only configured for GCC and Clang"
            )
        endif()
    endif()

    gtest_discover_tests(test_prefix_cache)

    endif()
