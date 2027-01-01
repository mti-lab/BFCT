# ACORN runner.
#
# ACORN is a fork of faiss 1.7.3. Its sources are not part of this project:
# pass the fetched upstream tree (python -m bfct_bench.fetch acorn) as
# ACORN_SOURCE_DIR. Upstream's CMakeLists are not used. This file compiles the
# library sources of the fork into one static library, acorn_faiss, with the
# settings of upstream's faiss_avx2 target under FAISS_OPT_LEVEL=avx2:
# C++11 (GNU extensions), -O3 -DNDEBUG
# (Release), -mavx2 -mfma -mf16c -mpopcnt, position-independent code,
# FINTEGER=int, and no -march. The library must not be built with other
# settings when results are compared: a change of compiler flags can change how
# the distances are computed, and so the graph.
#
# The library gets its own target name, so it can be built next to the faiss
# library of the BFCT and faiss runners in one build tree.
get_filename_component(ACORN_SOURCE_DIR_ABS "${ACORN_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
if(NOT EXISTS "${ACORN_SOURCE_DIR_ABS}/faiss/IndexACORN.h")
  message(FATAL_ERROR "ACORN_SOURCE_DIR=${ACORN_SOURCE_DIR} does not hold faiss/IndexACORN.h")
endif()

find_package(OpenMP REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# The library sources of upstream's faiss/CMakeLists.txt (FAISS_SRC, with
# OnDiskInvertedLists.cpp as on every non-Windows build), relative to faiss/.
set(_acorn_faiss_src
  AutoTune.cpp
  Clustering.cpp
  IVFlib.cpp
  Index.cpp
  Index2Layer.cpp
  IndexAdditiveQuantizer.cpp
  IndexBinary.cpp
  IndexBinaryFlat.cpp
  IndexBinaryFromFloat.cpp
  IndexBinaryHNSW.cpp
  IndexBinaryHash.cpp
  IndexBinaryIVF.cpp
  IndexFlat.cpp
  IndexFlatCodes.cpp
  IndexHNSW.cpp
  IndexACORN.cpp
  IndexIDMap.cpp
  IndexIVF.cpp
  IndexIVFAdditiveQuantizer.cpp
  IndexIVFFlat.cpp
  IndexIVFPQ.cpp
  IndexIVFFastScan.cpp
  IndexIVFAdditiveQuantizerFastScan.cpp
  IndexIVFPQFastScan.cpp
  IndexIVFPQR.cpp
  IndexIVFSpectralHash.cpp
  IndexLSH.cpp
  IndexNNDescent.cpp
  IndexLattice.cpp
  IndexNSG.cpp
  IndexPQ.cpp
  IndexFastScan.cpp
  IndexAdditiveQuantizerFastScan.cpp
  IndexPQFastScan.cpp
  IndexPreTransform.cpp
  IndexRefine.cpp
  IndexReplicas.cpp
  IndexRowwiseMinMax.cpp
  IndexScalarQuantizer.cpp
  IndexShards.cpp
  MatrixStats.cpp
  MetaIndexes.cpp
  VectorTransform.cpp
  clone_index.cpp
  index_factory.cpp
  impl/AuxIndexStructures.cpp
  impl/IDSelector.cpp
  impl/FaissException.cpp
  impl/HNSW.cpp
  impl/ACORN.cpp
  impl/NSG.cpp
  impl/PolysemousTraining.cpp
  impl/ProductQuantizer.cpp
  impl/AdditiveQuantizer.cpp
  impl/ResidualQuantizer.cpp
  impl/LocalSearchQuantizer.cpp
  impl/ProductAdditiveQuantizer.cpp
  impl/ScalarQuantizer.cpp
  impl/index_read.cpp
  impl/index_write.cpp
  impl/io.cpp
  impl/kmeans1d.cpp
  impl/lattice_Zn.cpp
  impl/pq4_fast_scan.cpp
  impl/pq4_fast_scan_search_1.cpp
  impl/pq4_fast_scan_search_qbs.cpp
  impl/NNDescent.cpp
  invlists/BlockInvertedLists.cpp
  invlists/DirectMap.cpp
  invlists/InvertedLists.cpp
  invlists/InvertedListsIOHook.cpp
  invlists/OnDiskInvertedLists.cpp
  utils/Heap.cpp
  utils/WorkerThread.cpp
  utils/distances.cpp
  utils/distances_simd.cpp
  utils/extra_distances.cpp
  utils/hamming.cpp
  utils/partitioning.cpp
  utils/quantize_lut.cpp
  utils/random.cpp
  utils/sorting.cpp
  utils/utils.cpp
  utils/distances_fused/avx512.cpp
  utils/distances_fused/distances_fused.cpp
  utils/distances_fused/simdlib_based.cpp)
set(_acorn_faiss_abs "")
foreach(_rel IN LISTS _acorn_faiss_src)
  list(APPEND _acorn_faiss_abs "${ACORN_SOURCE_DIR_ABS}/faiss/${_rel}")
endforeach()

add_library(acorn_faiss STATIC ${_acorn_faiss_abs})
set_target_properties(acorn_faiss PROPERTIES
  CXX_STANDARD 11
  CXX_EXTENSIONS ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(acorn_faiss PRIVATE -mavx2 -mfma -mf16c -mpopcnt)
target_compile_definitions(acorn_faiss PRIVATE FINTEGER=int)
# `#include <faiss/...>`. impl/ACORN.h includes nlohmann/json. The runner
# sees the upstream headers as system headers, so that its -Wall -Wextra
# does not report upstream code.
target_include_directories(acorn_faiss PRIVATE "${ACORN_SOURCE_DIR_ABS}")
target_include_directories(acorn_faiss SYSTEM INTERFACE "${ACORN_SOURCE_DIR_ABS}")
target_link_libraries(acorn_faiss PUBLIC nlohmann_json::nlohmann_json OpenMP::OpenMP_CXX
  ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})

# ---------------------------------------------------------------------------
# index_version: the revision of this runner, its upstream.json and the
# build identity (cmake/IndexVersion.cmake).
# The BLAS library is reported at run time (index_env, runner.h).
# ---------------------------------------------------------------------------
string(TOUPPER "${CMAKE_BUILD_TYPE}" _acorn_build_type_upper)
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_acorn_build_type_upper}}" _acorn_cxx_flags)
bfct_bench_build_identity(_acorn_build "${_acorn_cxx_flags} -mavx2 -mfma -mf16c -mpopcnt")
bfct_bench_index_version(ACORN_RUNNER_INDEX_VERSION acorn "acorn" "${_acorn_build}")
message(STATUS "ACORN runner index_version: ${ACORN_RUNNER_INDEX_VERSION}")

add_executable(acorn_runner acorn_runner.cpp)
target_compile_features(acorn_runner PRIVATE cxx_std_17)
target_compile_options(acorn_runner PRIVATE -Wall -Wextra)
target_link_libraries(acorn_runner PRIVATE bfct_bench_headers acorn_faiss)

# Build facts reported by --version (_acorn_cxx_flags is set above).
string(REPLACE ";" " " _acorn_blas "${BLAS_LIBRARIES}")
target_compile_definitions(acorn_runner PRIVATE
  "ACORN_RUNNER_INDEX_VERSION=\"${ACORN_RUNNER_INDEX_VERSION}\""
  "ACORN_RUNNER_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\""
  "ACORN_RUNNER_CXX_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
  "ACORN_RUNNER_CXX_FLAGS=\"${_acorn_cxx_flags} -mavx2 -mfma -mf16c -mpopcnt\""
  "ACORN_RUNNER_BLAS=\"${_acorn_blas}\""
  "ACORN_RUNNER_TARGET_HASH=\"${_acorn_build_TARGET_HASH}\"")
