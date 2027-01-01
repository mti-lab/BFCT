# hnswlib (HNSW) runner.
#
# hnswlib is not part of this project: fetch it with
# `python -m bfct_bench.fetch hnswlib` (the pinned commit with the patches of
# methods/hnswlib/) and pass the clone as HNSWLIB_SOURCE_DIR. hnswlib is
# header-only; its own CMakeLists.txt is not used.
get_filename_component(HNSWLIB_SOURCE_DIR_ABS "${HNSWLIB_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
if(NOT EXISTS "${HNSWLIB_SOURCE_DIR_ABS}/hnswlib/hnswlib.h")
  message(FATAL_ERROR "HNSWLIB_SOURCE_DIR=${HNSWLIB_SOURCE_DIR} does not hold hnswlib/hnswlib.h")
endif()

find_package(Threads REQUIRED)

# hnswlib picks its distance code at compile time (__AVX__ and __AVX512F__
# select USE_AVX and USE_AVX512 in hnswlib.h), so the flags decide which
# distance functions the graph is built and searched with. -O3 -march=native
# is what hnswlib's Python package compiles with (setup.py); its CMakeLists.txt
# builds the examples with -Ofast, which allows floating-point reassociation
# and is not used here.
set(_hnswlib_opt_flags -O3 -march=native)
string(TOUPPER "${CMAKE_BUILD_TYPE}" _hnswlib_build_type_upper)
string(REPLACE ";" " " _hnswlib_opt_flags_str "${_hnswlib_opt_flags}")
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_hnswlib_build_type_upper}} ${_hnswlib_opt_flags_str}" _hnswlib_cxx_flags)
# The compiler, the flags and what -march=native resolves to on this machine
# (runners/cmake/BuildIdentity.cmake).
bfct_bench_build_identity(_hnswlib_build "${_hnswlib_cxx_flags}")

# ---------------------------------------------------------------------------
# index_version: the revision of this runner, its upstream.json and the
# build identity (cmake/IndexVersion.cmake).
# ---------------------------------------------------------------------------
bfct_bench_index_version(HNSWLIB_RUNNER_INDEX_VERSION hnswlib "hnswlib" "${_hnswlib_build}")
message(STATUS "hnswlib runner index_version: ${HNSWLIB_RUNNER_INDEX_VERSION}")

add_executable(hnswlib_runner hnswlib_runner.cpp)
target_compile_features(hnswlib_runner PRIVATE cxx_std_17)
# hnswlib's headers are included as system headers, so that the warnings below
# apply to the runner's own code only.
target_include_directories(hnswlib_runner SYSTEM PRIVATE "${HNSWLIB_SOURCE_DIR_ABS}")
target_compile_options(hnswlib_runner PRIVATE ${_hnswlib_opt_flags} -Wall -Wextra)
target_link_libraries(hnswlib_runner PRIVATE bfct_bench_headers Threads::Threads)

# Build facts reported by --version.
target_compile_definitions(hnswlib_runner PRIVATE
  "HNSWLIB_RUNNER_INDEX_VERSION=\"${HNSWLIB_RUNNER_INDEX_VERSION}\""
  "HNSWLIB_RUNNER_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\""
  "HNSWLIB_RUNNER_CXX_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
  "HNSWLIB_RUNNER_CXX_FLAGS=\"${_hnswlib_cxx_flags}\""
  "HNSWLIB_RUNNER_TARGET_HASH=\"${_hnswlib_build_TARGET_HASH}\"")
