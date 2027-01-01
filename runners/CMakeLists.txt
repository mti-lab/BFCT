# Runners of bfct-bench and the ground truth tool. Build from this directory:
#
#   cmake -S runners -B runners/build -DCMAKE_BUILD_TYPE=Release [-DBFCT_SOURCE_DIR="$PWD/BFCT"]
#   cmake --build runners/build -j
#
# nlohmann/json is fetched at configure time. Offline, pass
# -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=<local clone of the tag below>.
cmake_minimum_required(VERSION 3.18)
project(bfct_bench_runners LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
FetchContent_Declare(nlohmann_json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.12.0
  GIT_SHALLOW TRUE)
set(JSON_BuildTests OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(nlohmann_json)

# Header-only library shared by the runners: .npy and vector files, the
# problem directory, condition evaluation and the runner contract.
add_library(bfct_bench_headers INTERFACE)
target_include_directories(bfct_bench_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/common/include)
# dl: runner.h looks up the BLAS library the process has loaded (dlsym, dladdr).
target_link_libraries(bfct_bench_headers INTERFACE nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})

# The headers with the compile options of the programs that compute distances
# themselves (exact, ground_truth). The BFCT runner links bfct_bench_headers only: BFCT
# computes its distances inside the BFCT library, which selects its SIMD code
# at run time and is built with its own flags.
add_library(bfct_bench_common INTERFACE)
target_link_libraries(bfct_bench_common INTERFACE bfct_bench_headers)
# Distances must round exactly as written (no fused multiply-add), so that the
# exact runner and the evaluator compute the same values.
target_compile_options(bfct_bench_common INTERFACE -ffp-contract=off)

# Tune the programs that link bfct_bench_common for the CPU that builds them.
# Results do not depend on it: the distance code fixes the order of every
# floating-point addition, and FMA contraction is off. Turn it off to build a
# binary for another machine.
option(BFCT_BENCH_NATIVE "Compile the exact runner and the ground truth tool with -march=native" ON)
if(BFCT_BENCH_NATIVE)
  target_compile_options(bfct_bench_common INTERFACE -march=native)
endif()

# bfct_bench_target_hash and bfct_bench_build_identity: the compiler, flags
# and code target that every runner's index_version covers.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/BuildIdentity.cmake)
# bfct_bench_index_version: the index_version of a runner, and the revisions.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/IndexVersion.cmake)

add_subdirectory(exact)
add_subdirectory(ground_truth)

# The BFCT runner and the faiss (HNSW) runner are built only when the BFCT
# sources are given: the directory that holds BFCT's faiss fork (faiss/). Both
# link the fork's faiss library, which bfct/CMakeLists.txt configures; see
# bfct/CMakeLists.txt and faiss/CMakeLists.txt.
set(BFCT_SOURCE_DIR "" CACHE PATH "BFCT source tree (the directory holding faiss/); empty skips the BFCT and faiss runners")
if(NOT BFCT_SOURCE_DIR STREQUAL "")
  add_subdirectory(bfct)
  add_subdirectory(faiss)
endif()

# The ACORN runner is built only when the fetched ACORN sources are given
# (python -m bfct_bench.fetch acorn); see acorn/CMakeLists.txt.
set(ACORN_SOURCE_DIR "" CACHE PATH "ACORN source tree (the fetched upstream); empty skips the ACORN runner")
if(NOT ACORN_SOURCE_DIR STREQUAL "")
  add_subdirectory(acorn)
endif()

# The Curator runner is built only when the fetched Curator sources are given
# (python -m bfct_bench.fetch curator); see curator/CMakeLists.txt.
set(CURATOR_SOURCE_DIR "" CACHE PATH "Curator source tree (the fetched upstream); empty skips the Curator runner")
if(NOT CURATOR_SOURCE_DIR STREQUAL "")
  add_subdirectory(curator)
endif()

# The DIGRA runner is built only when the DIGRA sources are given: the clone
# that `python -m bfct_bench.fetch digra` makes (see digra/CMakeLists.txt).
set(DIGRA_SOURCE_DIR "" CACHE PATH "Patched DIGRA sources (third_party/digra); empty skips the DIGRA runner")
if(NOT DIGRA_SOURCE_DIR STREQUAL "")
  add_subdirectory(digra)
endif()

# The iRangeGraph runner is built only when the patched iRangeGraph sources are
# given (`python -m bfct_bench.fetch irangegraph`); see irangegraph/CMakeLists.txt.
set(IRANGEGRAPH_SOURCE_DIR "" CACHE PATH "Patched iRangeGraph sources (a bfct_bench.fetch clone); empty skips the iRangeGraph runner")
if(NOT IRANGEGRAPH_SOURCE_DIR STREQUAL "")
  add_subdirectory(irangegraph)
endif()

# The hnswlib (HNSW) runner is built only when the patched hnswlib sources are
# given (`python -m bfct_bench.fetch hnswlib`); see hnswlib/CMakeLists.txt.
set(HNSWLIB_SOURCE_DIR "" CACHE PATH "Patched hnswlib sources (a bfct_bench.fetch clone); empty skips the hnswlib runner")
if(NOT HNSWLIB_SOURCE_DIR STREQUAL "")
  add_subdirectory(hnswlib)
endif()

# The EMA runner is built only when the EMA sources are given: a clone of the
# pinned upstream with its patches (python -m bfct_bench.fetch ema). It also
# needs BFCT_SOURCE_DIR: its k-means level plan runs on the faiss library of
# the BFCT runner's configuration; see ema/CMakeLists.txt.
set(EMA_SOURCE_DIR "" CACHE PATH "EMA source tree (the directory holding hnswlib/); empty skips the EMA runner")
if(NOT EMA_SOURCE_DIR STREQUAL "")
  if(BFCT_SOURCE_DIR STREQUAL "")
    message(FATAL_ERROR "the EMA runner needs BFCT_SOURCE_DIR as well (it links faiss for its k-means)")
  endif()
  add_subdirectory(ema)
endif()
