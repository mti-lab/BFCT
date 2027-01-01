# EMA runner.
#
# EMA is a header-only library (hnswlib/hnswlib/ of the upstream clone, given
# as EMA_SOURCE_DIR); upstream's own build files (setup.py, CMakeLists.txt,
# the pybind11 bindings) are not used. The runner includes the headers and is
# compiled with upstream's optimisation flags (-O3 -march=native, OpenMP).
# Upstream picks the upper layer of its graph with faiss's k-means in Python;
# the runner calls the same faiss code in C++, from the faiss library of the
# BFCT runner's configuration (one faiss build for the whole project).
#
# This directory is added after bfct/, which defines the faiss target.
if(NOT TARGET faiss)
  message(FATAL_ERROR "the EMA runner needs the faiss target of the BFCT runner's configuration")
endif()
get_filename_component(EMA_SOURCE_DIR_ABS "${EMA_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
get_filename_component(BFCT_SOURCE_DIR_ABS "${BFCT_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
if(NOT EXISTS "${EMA_SOURCE_DIR_ABS}/hnswlib/hnswlib/hnswalg.h")
  message(FATAL_ERROR "EMA_SOURCE_DIR=${EMA_SOURCE_DIR} does not hold hnswlib/hnswlib/hnswalg.h")
endif()

# AddressSanitizer build for checking upstream memory errors only; results
# measured with it are not benchmark results. -fsanitize-recover lets
# ASAN_OPTIONS=halt_on_error=0 list every report instead of stopping at the
# first one.
option(EMA_RUNNER_SANITIZE "Build the EMA runner with AddressSanitizer (checks only)" OFF)

# faiss links these PRIVATE, so link them explicitly.
find_package(OpenMP REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
# Upstream's parallel inserts use std::thread.
find_package(Threads REQUIRED)

# Upstream's flags (hnswlib/setup.py): -O3 -march=native. hnswlib.h picks its
# SSE / AVX / AVX-512 distance code from the compiler's predefined macros, so
# the runner must be built on the machine that runs it; --version reports
# which variant was compiled in.
set(_ema_opt_flags -O3 -march=native)
set(_ema_sanitize_flags "")
if(EMA_RUNNER_SANITIZE)
  set(_ema_sanitize_flags -fsanitize=address -fsanitize-recover=address -fno-omit-frame-pointer)
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" _ema_build_type_upper)
string(REPLACE ";" " " _ema_target_flags "${_ema_opt_flags};${OpenMP_CXX_FLAGS};${_ema_sanitize_flags}")
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_ema_build_type_upper}} ${_ema_target_flags}" _ema_cxx_flags)
# The compiler, the flags and what -march=native resolves to on this machine
# (runners/cmake/BuildIdentity.cmake).
bfct_bench_build_identity(_ema_build "${_ema_cxx_flags}")

# ---------------------------------------------------------------------------
# index_version: the revision of this runner, its upstream.json and the
# build identity (cmake/IndexVersion.cmake).
# ---------------------------------------------------------------------------
bfct_bench_index_version(EMA_RUNNER_INDEX_VERSION ema "ema" "${_ema_build}")
message(STATUS "EMA runner index_version: ${EMA_RUNNER_INDEX_VERSION}")

add_executable(ema_runner ema_runner.cpp)
target_compile_features(ema_runner PRIVATE cxx_std_17)
# btree_map.hpp includes <btree.hpp>, so the header directory is on the path.
# SYSTEM: the warnings of upstream's headers are not the runner's.
target_include_directories(ema_runner SYSTEM PRIVATE "${EMA_SOURCE_DIR_ABS}/hnswlib/hnswlib")
target_compile_options(ema_runner PRIVATE ${_ema_opt_flags} -Wall -Wextra)
if(EMA_RUNNER_SANITIZE)
  target_compile_options(ema_runner PRIVATE ${_ema_sanitize_flags})
  target_link_options(ema_runner PRIVATE ${_ema_sanitize_flags})
endif()
target_link_libraries(ema_runner PRIVATE
  bfct_bench_headers
  faiss
  OpenMP::OpenMP_CXX
  Threads::Threads
  ${LAPACK_LIBRARIES}
  ${BLAS_LIBRARIES})

# Build facts reported by --version.
string(REPLACE ";" " " _ema_blas "${BLAS_LIBRARIES}")
if(EMA_RUNNER_SANITIZE)
  set(_ema_sanitize_value true)
else()
  set(_ema_sanitize_value false)
endif()
target_compile_definitions(ema_runner PRIVATE
  "EMA_RUNNER_INDEX_VERSION=\"${EMA_RUNNER_INDEX_VERSION}\""
  "EMA_RUNNER_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\""
  "EMA_RUNNER_CXX_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
  "EMA_RUNNER_CXX_FLAGS=\"${_ema_cxx_flags}\""
  "EMA_RUNNER_TARGET_HASH=\"${_ema_build_TARGET_HASH}\""
  "EMA_RUNNER_FAISS_OPT_LEVEL=\"${FAISS_OPT_LEVEL}\""
  "EMA_RUNNER_BLAS=\"${_ema_blas}\""
  "EMA_RUNNER_SANITIZE=${_ema_sanitize_value}")
