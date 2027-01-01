# index_version of a runner: the tag
# that says which saved indexes a runner can load.
#
# Bump a runner's revision below whenever a change can alter what it saves or
# how it reads it back: the built graph (build parameters, insertion order,
# random draws, distance code), the saved format, the IDs or attributes the
# index is built from. This includes changes to BFCT or to its faiss fork, and
# to the common headers the build path uses. Do not bump it for anything else:
# comments, the search code, condition evaluation (inline_filter.h, condition.h)
# and the outputs leave saved indexes valid. If in doubt, bump: building the
# index again is the safe side.
set(BFCT_BENCH_INDEX_REVISION_acorn 1)
set(BFCT_BENCH_INDEX_REVISION_bfct 8)
set(BFCT_BENCH_INDEX_REVISION_curator 1)
set(BFCT_BENCH_INDEX_REVISION_digra 1)
set(BFCT_BENCH_INDEX_REVISION_ema 1)
set(BFCT_BENCH_INDEX_REVISION_faiss 2)
set(BFCT_BENCH_INDEX_REVISION_hnswlib 1)
set(BFCT_BENCH_INDEX_REVISION_irangegraph 1)

# bfct_bench_index_version(<out_var> <runner> <upstream> <build_lines>)
#
# Sets <out_var> to the first 16 hex digits of the SHA-256 of the lines
#
#   revision <the runner's revision above>
#   upstream <SHA-256 of methods/<upstream>/upstream.json>     (unless <upstream> is empty)
#   <build_lines>
#
# upstream.json pins the commit, the patches and the tree of the patched
# sources, which bfct_bench.fetch checks. <build_lines> come from
# bfct_bench_build_identity (the compiler, the flags and the code target), as
# they change how distances are computed and with them the graph.
function(bfct_bench_index_version out_var runner upstream build_lines)
  if(NOT DEFINED BFCT_BENCH_INDEX_REVISION_${runner})
    message(FATAL_ERROR "no index revision for runner ${runner}")
  endif()
  set(_input "revision ${BFCT_BENCH_INDEX_REVISION_${runner}}\n")
  if(NOT upstream STREQUAL "")
    set(_upstream_json "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../methods/${upstream}/upstream.json")
    file(SHA256 "${_upstream_json}" _upstream_hash)
    string(APPEND _input "upstream ${_upstream_hash}\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_upstream_json}")
  endif()
  string(APPEND _input "${build_lines}")
  string(SHA256 _hash "${_input}")
  string(SUBSTRING "${_hash}" 0 16 _version)
  set(${out_var} "${_version}" PARENT_SCOPE)
endfunction()
