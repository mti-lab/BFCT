# How a runner's code is compiled, for its index_version
# (IndexVersion.cmake). Every runner that saves indexes appends the lines of
# bfct_bench_build_identity to the input of its index_version, so that an index
# is never reused across a change of compiler, flags or code target. What is
# chosen only when the runner runs (the BLAS library the dynamic linker loads,
# a SIMD level picked by run-time dispatch) is reported by the runner itself
# (index_env in --version, runner.h) and is part of the cache key too.

# The code target that a compile command selects: the SHA-256 of the macros the
# compiler predefines with `flags` (`-dM -E`), sorted. With -march=native they
# name the instruction sets of the machine that builds (__AVX2__, __AVX512F__,
# __FMA__, ...), which the flags as written do not: two machines give the same
# flags but can compile different distance code, and with it a different graph.
# Without -march they still name the compiler's default target. `flags` is one
# string, as passed to the compiler.
function(bfct_bench_target_hash out_var flags)
  separate_arguments(_flag_list UNIX_COMMAND "${flags}")
  execute_process(
    COMMAND ${CMAKE_CXX_COMPILER} ${_flag_list} -dM -E -x c++ -
    INPUT_FILE /dev/null
    OUTPUT_VARIABLE _macros
    ERROR_VARIABLE _error
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "cannot list the predefined macros of ${CMAKE_CXX_COMPILER} ${flags}: ${_error}")
  endif()
  string(REPLACE "\n" ";" _lines "${_macros}")
  list(SORT _lines)
  string(SHA256 _hash "${_lines}")
  set(${out_var} "${_hash}" PARENT_SCOPE)
endfunction()

# bfct_bench_build_identity(<out_var> <flags>)
#
# Sets <out_var> to the two lines
#
#   build <compiler id> <compiler version> <build type> <flags>
#   target <bfct_bench_target_hash of flags>
#
# and <out_var>_TARGET_HASH to the hash alone (for --version). `flags` are the
# flags the method's index-building code is compiled with, as one string: the
# CMAKE_CXX_FLAGS of the build type and the target's own code-generation flags.
function(bfct_bench_build_identity out_var flags)
  bfct_bench_target_hash(_hash "${flags}")
  set(${out_var}
    "build ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_BUILD_TYPE} ${flags}\ntarget ${_hash}\n"
    PARENT_SCOPE)
  set(${out_var}_TARGET_HASH "${_hash}" PARENT_SCOPE)
endfunction()
