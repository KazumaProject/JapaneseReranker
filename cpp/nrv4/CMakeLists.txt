cmake_minimum_required(VERSION 3.18)
project(nazuna_nrv4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Strictly -fno-fast-math for cross-ABI numerical parity + 16KB Android 15 page alignment
add_compile_options(-O3 -fno-fast-math -fvisibility=hidden -DNDEBUG -Wall -Wextra)

set(NLOHMANN_INC "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/llama.cpp/vendor")

add_library(nrv4_ranker STATIC
    nrv4_ranker.cpp
    snlm_ranker.cpp
)
target_include_directories(nrv4_ranker PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(bench_nrv4 bench_nrv4.cpp)
target_include_directories(bench_nrv4 PRIVATE "${NLOHMANN_INC}")
target_link_libraries(bench_nrv4 PRIVATE nrv4_ranker)

add_executable(bench_snlm bench_snlm.cpp)
target_include_directories(bench_snlm PRIVATE "${NLOHMANN_INC}")
target_link_libraries(bench_snlm PRIVATE nrv4_ranker)

add_executable(test_nrv4_parity test_nrv4_parity.cpp)
target_include_directories(test_nrv4_parity PRIVATE "${NLOHMANN_INC}")
target_link_libraries(test_nrv4_parity PRIVATE nrv4_ranker)

if(ANDROID)
    target_link_options(bench_nrv4 PRIVATE "-Wl,-z,max-page-size=16384")
    target_link_options(bench_snlm PRIVATE "-Wl,-z,max-page-size=16384")
    target_link_options(test_nrv4_parity PRIVATE "-Wl,-z,max-page-size=16384")
else()
    find_package(Threads REQUIRED)
    target_link_libraries(nrv4_ranker PUBLIC Threads::Threads)
endif()
