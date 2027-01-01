# DIGRA runner.
#
# DIGRA is not part of this project: fetch it with
# `python -m bfct_bench.fetch digra` (the pinned commit with the patches of
# methods/digra/) and pass the clone as DIGRA_SOURCE_DIR. DIGRA is
# header-only; its own CMakeLists.txt is not used.
get_filename_component(DIGRA_SOURCE_DIR_ABS "${DIGRA_SOURCE_DIR}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
if(NOT EXISTS "${DIGRA_SOURCE_DIR_ABS}/TreeHNSW.hpp")
  message(FATAL_ERROR "DIGRA_SOURCE_DIR=${DIGRA_SOURCE_DIR} does not hold TreeHNSW.hpp")
endif()

# The optimisation flags of DIGRA's own build, -O3 -march=native, without the
# -mavx -mavx512f its CMakeLists.txt adds (they would emit AVX-512 code on a
# machine without it). Its other flags do not change the code DIGRA compiles
# to: -ftree-vectorize is part of -O3, DIGRA has no OpenMP code (-fopenmp),
# nothing reads HAVE_CXX0X, and -w only silences warnings.
set(_digra_opt_flags -O3 -march=native)
string(TOUPPER "${CMAKE_BUILD_TYPE}" _digra_build_type_upper)
string(REPLACE ";" " " _digra_opt_flags_str "${_digra_opt_flags}")
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_digra_build_type_upper}} ${_digra_opt_flags_str}" _digra_cxx_flags)
# The compiler, the flags and what -march=native resolves to on this machine
# (runners/cmake/BuildIdentity.cmake).
bfct_bench_build_identity(_digra_build "${_digra_cxx_flags}")

# ---------------------------------------------------------------------------
# index_version: the revision of this runner, its upstream.json and the
# build identity (cmake/IndexVersion.cmake).
# ---------------------------------------------------------------------------
bfct_bench_index_version(DIGRA_RUNNER_INDEX_VERSION digra "digra" "${_digra_build}")
message(STATUS "DIGRA runner index_version: ${DIGRA_RUNNER_INDEX_VERSION}")

add_executable(digra_runner digra_runner.cpp)
target_compile_features(digra_runner PRIVATE cxx_std_17)
# DIGRA's headers are included as system headers, so that the warnings below
# apply to the runner's own code only.
target_include_directories(digra_runner SYSTEM PRIVATE "${DIGRA_SOURCE_DIR_ABS}")
target_compile_options(digra_runner PRIVATE ${_digra_opt_flags} -Wall -Wextra)
target_link_libraries(digra_runner PRIVATE bfct_bench_headers)

# Build facts reported by --version.
target_compile_definitions(digra_runner PRIVATE
  "DIGRA_RUNNER_INDEX_VERSION=\"${DIGRA_RUNNER_INDEX_VERSION}\""
  "DIGRA_RUNNER_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\""
  "DIGRA_RUNNER_CXX_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
  "DIGRA_RUNNER_CXX_FLAGS=\"${_digra_cxx_flags}\""
  "DIGRA_RUNNER_TARGET_HASH=\"${_digra_build_TARGET_HASH}\"")
