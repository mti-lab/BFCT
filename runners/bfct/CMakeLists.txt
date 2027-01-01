# BFCT runner.
#
# BFCT lives inside a fork of faiss, because its SIMD kernels ride on faiss's
# per-file SIMD flags and dynamic dispatch. The project holds the fork in
# BFCT/faiss/: pass the directory that holds it (BFCT/ of the project) as
# BFCT_SOURCE_DIR. Every faiss build option is pinned here, so that one
# BFCT source tree always gives the same library.

# The faiss fork's top level requires 3.24; fail here before configuring it.
if(CMAKE_VERSION VERSION_LESS 3.24)
  message(FATAL_ERROR "The BFCT runner needs CMake 3.24 or later (the faiss fork requires it)")
endif()
get_filename_component(BFCT_SOURCE_DIR_ABS "${BFCT_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
if(NOT EXISTS "${BFCT_SOURCE_DIR_ABS}/faiss/faiss/IndexBFCT.h")
  message(FATAL_ERROR "BFCT_SOURCE_DIR=${BFCT_SOURCE_DIR} does not hold faiss/faiss/IndexBFCT.h")
endif()

# Override the fork's defaults (GPU / Python / extras ON) before including it.
set(FAISS_ENABLE_GPU OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_PYTHON OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_EXTRAS OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_SVS OFF CACHE BOOL "" FORCE)
set(FAISS_ENABLE_METAL OFF CACHE BOOL "" FORCE)
set(FAISS_USE_LTO OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
# Dynamic dispatch: the common files are compiled for the baseline ISA and the
# SIMD kernels per file for AVX2 / AVX-512, selected at run time on the CPU
# that runs the benchmark. BFCT's SIMD kernels assume this layout.
set(FAISS_OPT_LEVEL "dd" CACHE STRING "" FORCE)
# Never link MKL, so the k-means sgemm always comes from the system BLAS.
set(FAISS_ENABLE_MKL OFF CACHE BOOL "" FORCE)
set(CMAKE_SKIP_INSTALL_RULES ON)

# The tree of the inner product (faiss/impl/bfct/Thresholds.h, kBFCTIPTree),
# replaced for the ip_design study only (studies/ip_design/README.md), which
# builds its variants in build directories of their own. Empty keeps BFCT's tree
# (spherical k-means with norm steps at depth 1: the capped subtrees):
#   spherical  spherical k-means at every depth, never norm steps
#   l2         L2 k-means of the raw rows at every depth, never norm steps
# It changes the tree, so the index and the results of ip (never those of l2),
# and is part of index_version below. --version reports it (build.ip_tree).
# The definition is directory-wide so that it reaches the faiss sources included below.
set(BFCT_IP_TREE "" CACHE STRING
    "Replace BFCT's inner-product tree: spherical or l2 (ip_design study only; empty = BFCT's tree)")
if("${BFCT_IP_TREE}" STREQUAL "spherical")
  add_compile_definitions("BFCT_IP_TREE=1")
elseif("${BFCT_IP_TREE}" STREQUAL "l2")
  add_compile_definitions("BFCT_IP_TREE=2")
elseif(NOT "${BFCT_IP_TREE}" STREQUAL "")
  message(FATAL_ERROR "BFCT_IP_TREE=${BFCT_IP_TREE} is not empty, spherical or l2")
endif()
if(NOT "${BFCT_IP_TREE}" STREQUAL "")
  message(STATUS "BFCT runner: BFCT_IP_TREE=${BFCT_IP_TREE}")
endif()

# EXCLUDE_FROM_ALL keeps every faiss target out of the build unless the
# runner depends on it.
add_subdirectory("${BFCT_SOURCE_DIR_ABS}/faiss" bfct_faiss EXCLUDE_FROM_ALL)

# faiss links these PRIVATE, so link them explicitly.
find_package(OpenMP REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# ---------------------------------------------------------------------------
# index_version: the revision of this runner, no upstream (BFCT and its fork are covered by the revision) and the
# build identity (cmake/IndexVersion.cmake).
# The dispatch mode of the faiss library is part of the build lines. The SIMD
# level that dynamic dispatch picks and the BLAS library are chosen at run time
# and reported as index_env (runner.h).
# ---------------------------------------------------------------------------
string(TOUPPER "${CMAKE_BUILD_TYPE}" _bfct_build_type_upper)
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bfct_build_type_upper}}" _bfct_cxx_flags)
bfct_bench_build_identity(_bfct_build "${_bfct_cxx_flags}")
set(_bfct_build_lines "${_bfct_build}faiss_opt_level ${FAISS_OPT_LEVEL}\n")
# Another inner-product tree builds other indexes (of ip; l2 does not use it, but
# one key per build keeps the rule simple). Nothing is added when unset.
if(NOT "${BFCT_IP_TREE}" STREQUAL "")
  string(APPEND _bfct_build_lines "ip_tree ${BFCT_IP_TREE}\n")
endif()
bfct_bench_index_version(BFCT_RUNNER_INDEX_VERSION bfct "" "${_bfct_build_lines}")
message(STATUS "BFCT runner index_version: ${BFCT_RUNNER_INDEX_VERSION}")

add_executable(bfct_runner bfct_runner.cpp bfct_predicates.cpp)
target_compile_features(bfct_runner PRIVATE cxx_std_20)
target_compile_options(bfct_runner PRIVATE -Wall -Wextra)
target_link_libraries(bfct_runner PRIVATE
  bfct_bench_headers
  faiss
  OpenMP::OpenMP_CXX
  ${LAPACK_LIBRARIES}
  ${BLAS_LIBRARIES})

# Build facts reported by --version, so results can be traced to the
# toolchain and the sources that produced them.
string(REPLACE ";" " " _bfct_blas "${BLAS_LIBRARIES}")
target_compile_definitions(bfct_runner PRIVATE
  "BFCT_RUNNER_INDEX_VERSION=\"${BFCT_RUNNER_INDEX_VERSION}\""
  "BFCT_RUNNER_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\""
  "BFCT_RUNNER_CXX_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
  "BFCT_RUNNER_CXX_FLAGS=\"${_bfct_cxx_flags}\""
  "BFCT_RUNNER_FAISS_OPT_LEVEL=\"${FAISS_OPT_LEVEL}\""
  "BFCT_RUNNER_BLAS=\"${_bfct_blas}\""
  "BFCT_RUNNER_TARGET_HASH=\"${_bfct_build_TARGET_HASH}\"")
