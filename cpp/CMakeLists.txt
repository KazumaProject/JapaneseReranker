cmake_minimum_required(VERSION 3.18)
project(ime_fim_reranker LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Metal toggle: OFF by default (CPU 4-thread is the primary benchmark target);
# set -DIME_RERANKER_ENABLE_METAL=ON (or -DGGML_METAL=ON) to build with Metal acceleration on macOS.
option(IME_RERANKER_ENABLE_METAL "Enable Apple Metal backend in llama.cpp" OFF)
option(IME_RERANKER_ENABLE_BLAS "Enable external BLAS backend in llama.cpp (OFF avoids Accelerate threadpool contention on Apple Silicon)" OFF)
option(IME_RERANKER_ENABLE_KLEIDIAI "Enable Arm KleidiAI CPU kernels in llama.cpp" OFF)
if(DEFINED GGML_METAL)
    set(IME_RERANKER_ENABLE_METAL "${GGML_METAL}" CACHE BOOL "Enable Apple Metal backend in llama.cpp" FORCE)
endif()
if(DEFINED GGML_CPU_KLEIDIAI)
    set(IME_RERANKER_ENABLE_KLEIDIAI "${GGML_CPU_KLEIDIAI}" CACHE BOOL "Enable Arm KleidiAI CPU kernels in llama.cpp" FORCE)
endif()

# Locate llama.cpp (pinned in configs/llama_cpp.env, overridable via -DLLAMA_CPP_DIR or ENV{LLAMA_CPP_DIR})
if(NOT DEFINED LLAMA_CPP_DIR OR "${LLAMA_CPP_DIR}" STREQUAL "")
    if(DEFINED ENV{LLAMA_CPP_DIR} AND NOT "$ENV{LLAMA_CPP_DIR}" STREQUAL "")
        set(LLAMA_CPP_DIR "$ENV{LLAMA_CPP_DIR}")
    else()
        set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp")
    endif()
endif()
get_filename_component(LLAMA_CPP_DIR "${LLAMA_CPP_DIR}" ABSOLUTE)

if(NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "llama.cpp not found at '${LLAMA_CPP_DIR}'.\n"
        "Run './python/export/setup_llama_cpp.sh' (pinned in configs/llama_cpp.env) "
        "or pass -DLLAMA_CPP_DIR=/path/to/llama.cpp."
    )
endif()

message(STATUS "Using llama.cpp at: ${LLAMA_CPP_DIR}")
message(STATUS "GGML_METAL = ${IME_RERANKER_ENABLE_METAL}")

# Configure vendored llama.cpp (build only libllama + ggml statically for self-contained binaries)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BLAS "${IME_RERANKER_ENABLE_BLAS}" CACHE BOOL "" FORCE)
set(GGML_METAL "${IME_RERANKER_ENABLE_METAL}" CACHE BOOL "" FORCE)
set(GGML_METAL_EMBED_LIBRARY "${IME_RERANKER_ENABLE_METAL}" CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI "${IME_RERANKER_ENABLE_KLEIDIAI}" CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)

add_library(ime_reranker STATIC
    src/reranker.cpp
)
target_include_directories(ime_reranker
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(ime_reranker
    PUBLIC
        llama
)
target_compile_options(ime_reranker PRIVATE -Wall -Wextra)

add_executable(ime_reranker_cli
    src/main_cli.cpp
)
target_include_directories(ime_reranker_cli PRIVATE
    "${LLAMA_CPP_DIR}/vendor"
)
target_link_libraries(ime_reranker_cli PRIVATE ime_reranker)
target_compile_options(ime_reranker_cli PRIVATE -Wall -Wextra)

add_executable(test_reranker
    tests/test_reranker.cpp
)
target_link_libraries(test_reranker PRIVATE ime_reranker)
target_compile_options(test_reranker PRIVATE -Wall -Wextra)

add_executable(bench_reranker
    tests/bench_reranker.cpp
)
target_include_directories(bench_reranker PRIVATE
    "${LLAMA_CPP_DIR}/vendor"
)
target_link_libraries(bench_reranker PRIVATE ime_reranker)
target_compile_options(bench_reranker PRIVATE -Wall -Wextra)
