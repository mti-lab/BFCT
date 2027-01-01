# faiss (HNSW) runner.
#
# It links the faiss library of BFCT's faiss fork, the same target the BFCT
# runner builds (bfct/CMakeLists.txt configures it with every faiss build
# option pinned), so that the HNSW baseline and BFCT share one faiss build:
# the same compiler, flags, dynamic dispatch and BLAS. The runner uses only
# upstream faiss classes; source_manifest.txt lists the fork's files it
# depends on.
#
# This directory is added after bfct/, which defines the faiss target.
if(NOT TARGET faiss)
  message(FATAL_ERROR "the faiss runner needs the faiss target of the BFCT runner's configuration")
endif()
get_filename_component(BFCT_SOURCE_DIR_ABS "${BFCT_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")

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
string(TOUPPER "${CMAKE_BUILD_TYPE}" _faiss_build_type_upper)
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_faiss_build_type_upper}}" _faiss_cxx_flags)
bfct_bench_build_identity(_faiss_build "${_faiss_cxx_flags}")
bfct_bench_index_version(FAISS_RUNNER_INDEX_VERSION faiss "" "${_faiss_build}faiss_opt_level ${FAISS_OPT_LEVEL}\n")
message(STATUS "faiss runner index_version: ${FAISS_RUNNER_INDEX_VERSION}")

add_executable(faiss_runner faiss_runner.cpp)
target_compile_features(faiss_runner PRIVATE cxx_std_17)
target_compile_options(faiss_runner PRIVATE -Wall -Wextra)
target_link_libraries(faiss_runner PRIVATE
  bfct_bench_headers
  faiss
  OpenMP::OpenMP_CXX
  ${LAPACK_LIBRARIES}
  ${BLAS_LIBRARIES})

# Build facts reported by --version.
string(REPLACE ";" " " _faiss_blas "${BLAS_LIBRARIES}")
target_compile_definitions(faiss_runner PRIVATE
  "FAISS_RUNNER_INDEX_VERSION=\"${FAISS_RUNNER_INDEX_VERSION}\""
  "FAISS_RUNNER_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\""
  "FAISS_RUNNER_CXX_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
  "FAISS_RUNNER_CXX_FLAGS=\"${_faiss_cxx_flags}\""
  "FAISS_RUNNER_FAISS_OPT_LEVEL=\"${FAISS_OPT_LEVEL}\""
  "FAISS_RUNNER_BLAS=\"${_faiss_blas}\""
  "FAISS_RUNNER_TARGET_HASH=\"${_faiss_build_TARGET_HASH}\"")
