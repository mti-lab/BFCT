# iRangeGraph runner.
#
# It compiles the patched iRangeGraph headers (a clone made by
# `python -m bfct_bench.fetch irangegraph`, given as IRANGEGRAPH_SOURCE_DIR)
# into one executable. The upstream CMakeLists.txt is not used; the flags
# below follow it (IRANGEGRAPH_FLAGS).
get_filename_component(IRANGEGRAPH_SOURCE_DIR_ABS "${IRANGEGRAPH_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
if(NOT EXISTS "${IRANGEGRAPH_SOURCE_DIR_ABS}/include/construction.h")
  message(FATAL_ERROR "IRANGEGRAPH_SOURCE_DIR does not hold the iRangeGraph sources (include/construction.h)")
endif()

# The build runs on std::thread.
find_package(Threads REQUIRED)

# The code-generation flags of the upstream CMakeLists.txt:
# -O3 -march=native -ftree-vectorize -fpic -DHAVE_CXX0X.
# hnswlib picks its distance code (SSE, AVX, AVX-512) at compile time from
# -march, so the binary is tuned for, and only runs on, CPUs like the one that
# built it. Left out: -fopenmp (the headers have no OpenMP code), -w (the
# upstream headers are included as system headers instead, which silences
# their warnings only), -lrt, and -std=c++11 (overridden by C++17 upstream too).
set(IRANGEGRAPH_FLAGS -O3 -march=native -ftree-vectorize -fpic -DHAVE_CXX0X)
string(TOUPPER "${CMAKE_BUILD_TYPE}" _irg_build_type_upper)
string(REPLACE ";" " " _irg_flags "${IRANGEGRAPH_FLAGS}")
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_irg_build_type_upper}} ${_irg_flags}" _irg_cxx_flags)
# The compiler, the flags and what -march=native resolves to on this machine
# (runners/cmake/BuildIdentity.cmake).
bfct_bench_build_identity(_irg_build "${_irg_cxx_flags}")

# ---------------------------------------------------------------------------
# index_version: the revision of this runner, its upstream.json and the
# build identity (cmake/IndexVersion.cmake).
# ---------------------------------------------------------------------------
bfct_bench_index_version(IRANGEGRAPH_RUNNER_INDEX_VERSION irangegraph "irangegraph" "${_irg_build}")
message(STATUS "iRangeGraph runner index_version: ${IRANGEGRAPH_RUNNER_INDEX_VERSION}")


add_executable(irangegraph_runner irangegraph_runner.cpp)
target_compile_features(irangegraph_runner PRIVATE cxx_std_17)
target_include_directories(irangegraph_runner SYSTEM PRIVATE "${IRANGEGRAPH_SOURCE_DIR_ABS}/include")
target_compile_options(irangegraph_runner PRIVATE -Wall -Wextra ${IRANGEGRAPH_FLAGS})
target_link_libraries(irangegraph_runner PRIVATE bfct_bench_headers Threads::Threads)

# Build facts reported by --version (_irg_cxx_flags is set above).
target_compile_definitions(irangegraph_runner PRIVATE
  "IRANGEGRAPH_RUNNER_INDEX_VERSION=\"${IRANGEGRAPH_RUNNER_INDEX_VERSION}\""
  "IRANGEGRAPH_RUNNER_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\""
  "IRANGEGRAPH_RUNNER_CXX_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
  "IRANGEGRAPH_RUNNER_CXX_FLAGS=\"${_irg_cxx_flags}\""
  "IRANGEGRAPH_RUNNER_TARGET_HASH=\"${_irg_build_TARGET_HASH}\"")
