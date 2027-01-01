# Curator runner.
#
# Curator lives in a fork of faiss 1.7.4 (3rd_party/faiss of its repository).
# The sources are not part of this project: pass the fetched upstream tree
# (python -m bfct_bench.fetch curator) as CURATOR_SOURCE_DIR. Upstream's
# CMakeLists are not used. This file compiles the library sources of the fork
# into one static library, curator_faiss, with the settings of upstream's
# faiss_avx2 target under FAISS_OPT_LEVEL=avx2: C++17, -O3 -DNDEBUG (Release),
# -mavx2 -mfma -mf16c -mpopcnt for the C++ files (the one C file, roaring.c,
# gets none), position-independent code, FINTEGER=int, and no -march. The
# system BLAS is used, never MKL.
#
# The library gets its own target name, so it can be built next to the faiss
# libraries of the other runners in one build tree.
enable_language(C)
get_filename_component(CURATOR_SOURCE_DIR_ABS "${CURATOR_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
set(_curator_faiss_root "${CURATOR_SOURCE_DIR_ABS}/3rd_party/faiss")
if(NOT EXISTS "${_curator_faiss_root}/faiss/MultiTenantIndexIVFHierarchical.h")
  message(FATAL_ERROR "CURATOR_SOURCE_DIR=${CURATOR_SOURCE_DIR} does not hold 3rd_party/faiss/faiss/MultiTenantIndexIVFHierarchical.h")
endif()

find_package(OpenMP REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# The library sources of the fork's faiss/CMakeLists.txt (FAISS_SRC, with
# OnDiskInvertedLists.cpp as on every non-Windows build), relative to faiss/.
set(_curator_faiss_src
  roaring/roaring.c
  AutoTune.cpp
  Clustering.cpp
  IVFlib.cpp
  Index.cpp
  MultiTenantIndex.cpp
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
  MultiTenantIndexIVF.cpp
  IndexIVFAdditiveQuantizer.cpp
  IndexIVFFlat.cpp
  IndexIVFFlatPlus.cpp
  MultiTenantIndexIVFFlat.cpp
  MultiTenantIndexIVFFlatBF.cpp
  MultiTenantIndexIVFFlatSep.cpp
  complex_predicate.cpp
  MultiTenantIndexIVFHierarchical.cpp
  IndexHybridCurator.cpp
  MultiTenantIndexHNSW.cpp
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
  IndexIVFIndependentQuantizer.cpp
  IndexPQFastScan.cpp
  IndexPreTransform.cpp
  IndexRefine.cpp
  IndexReplicas.cpp
  IndexRowwiseMinMax.cpp
  IndexScalarQuantizer.cpp
  IndexShards.cpp
  IndexShardsIVF.cpp
  MatrixStats.cpp
  MetaIndexes.cpp
  VectorTransform.cpp
  clone_index.cpp
  index_factory.cpp
  impl/AuxIndexStructures.cpp
  impl/CodePacker.cpp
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
set(_curator_faiss_abs "")
foreach(_rel IN LISTS _curator_faiss_src)
  list(APPEND _curator_faiss_abs "${_curator_faiss_root}/faiss/${_rel}")
endforeach()

add_library(curator_faiss STATIC ${_curator_faiss_abs})
set_target_properties(curator_faiss PROPERTIES
  CXX_STANDARD 17
  CXX_EXTENSIONS ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(curator_faiss PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx2 -mfma -mf16c -mpopcnt>)
target_compile_definitions(curator_faiss PRIVATE FINTEGER=int)
# MultiTenantIndexIVFHierarchical.cpp uses std::function without including
# <functional>, which GCC 13's libstdc++ no longer pulls in transitively.
# Force-include the header for that one file instead of patching upstream.
set_source_files_properties("${_curator_faiss_root}/faiss/MultiTenantIndexIVFHierarchical.cpp"
  PROPERTIES COMPILE_OPTIONS "-include;functional")
# `#include <faiss/...>`. The runner sees the upstream headers as system
# headers, so that its -Wall -Wextra does not report upstream code.
target_include_directories(curator_faiss PRIVATE "${_curator_faiss_root}")
target_include_directories(curator_faiss SYSTEM INTERFACE "${_curator_faiss_root}")
target_link_libraries(curator_faiss PUBLIC OpenMP::OpenMP_CXX ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})

# ---------------------------------------------------------------------------
# index_version: the revision of this runner, its upstream.json and the
# build identity (cmake/IndexVersion.cmake).
# The BLAS library is reported at run time (index_env, runner.h).
# ---------------------------------------------------------------------------
string(TOUPPER "${CMAKE_BUILD_TYPE}" _curator_build_type_upper)
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_curator_build_type_upper}}" _curator_cxx_flags)
bfct_bench_build_identity(_curator_build "${_curator_cxx_flags} -mavx2 -mfma -mf16c -mpopcnt")
bfct_bench_index_version(CURATOR_RUNNER_INDEX_VERSION curator "curator" "${_curator_build}")
message(STATUS "Curator runner index_version: ${CURATOR_RUNNER_INDEX_VERSION}")

add_executable(curator_runner curator_runner.cpp)
target_compile_features(curator_runner PRIVATE cxx_std_17)
target_compile_options(curator_runner PRIVATE -Wall -Wextra)
target_link_libraries(curator_runner PRIVATE bfct_bench_headers curator_faiss)

# Build facts reported by --version (_curator_cxx_flags is set above).
string(REPLACE ";" " " _curator_blas "${BLAS_LIBRARIES}")
target_compile_definitions(curator_runner PRIVATE
  "CURATOR_RUNNER_INDEX_VERSION=\"${CURATOR_RUNNER_INDEX_VERSION}\""
  "CURATOR_RUNNER_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\""
  "CURATOR_RUNNER_CXX_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
  "CURATOR_RUNNER_CXX_FLAGS=\"${_curator_cxx_flags} -mavx2 -mfma -mf16c -mpopcnt\""
  "CURATOR_RUNNER_BLAS=\"${_curator_blas}\""
  "CURATOR_RUNNER_TARGET_HASH=\"${_curator_build_TARGET_HASH}\"")
