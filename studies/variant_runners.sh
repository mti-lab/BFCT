# Build BFCT runners that differ from the machine's default build in CMake
# options only, for the studies that compare such builds (ip_design). Sourced
# by their run.sh, from the repository root:
#
#   source "$STUDY_DIR/../variant_runners.sh"
#   variant_runners_setup "$PATHS"        # reads the default build of PATHS
#   variant_runners_build "$STUDY" "$PATHS" "$dir" "$JOBS" -DOPTION=value ...
#
# variant_runners_build configures and builds bfct_runner and ground_truth in
# <dir> with the settings of the default build plus the given -D options, and
# writes <dir>/paths.yaml: the study's paths.yaml (studies/study_paths.py) with
# the runners of <dir>.

# One value of the default build's CMakeCache.txt (empty when it is not set).
_variant_cache_value() {
  sed -n "s/^$1:[A-Z]*=//p" "$VARIANT_DEFAULT_CACHE" | head -n1
}

# A source directory of the default build's cache, made absolute against its
# build directory, as runners/bfct/CMakeLists.txt resolves BFCT_SOURCE_DIR:
# the variants are built in other directories, where a relative path would
# point elsewhere. (FetchContent's source directories are resolved against the
# calling source directory, under runners/, which the variants share, so they
# are copied as they are.)
_variant_cache_dir_value() {
  local value
  value="$(_variant_cache_value "$1")"
  if [[ -n "$value" && "$value" != /* ]]; then value="$VARIANT_DEFAULT_BUILD/$value"; fi
  echo "$value"
}

# Read the default build of the paths.yaml $1 and set VARIANT_CMAKE_COMMON, the
# options every variant is configured with.
variant_runners_setup() {
  local paths="$1"
  VARIANT_DEFAULT_BUILD="$(uv run python -c "import sys; from pathlib import Path; from bfct_bench.config import load_paths; print(load_paths(Path(sys.argv[1])).runners)" "$paths")"
  VARIANT_DEFAULT_CACHE="$VARIANT_DEFAULT_BUILD/CMakeCache.txt"
  if [[ ! -f "$VARIANT_DEFAULT_CACHE" ]]; then
    echo "error: $VARIANT_DEFAULT_CACHE not found: build the runners of $paths first (./setup.sh)" >&2
    exit 1
  fi
  local source
  source="$(_variant_cache_dir_value BFCT_SOURCE_DIR)"
  if [[ -z "$source" ]]; then
    echo "error: the runners of $paths were built without BFCT (BFCT_SOURCE_DIR)" >&2
    exit 1
  fi
  # The settings that make up the build identity of the runner, so that the
  # variants differ from the default build only in their own options (the
  # plot.py of each study checks the compiler, flags and code target their
  # runners report).
  local build_type
  build_type="$(_variant_cache_value CMAKE_BUILD_TYPE)"
  VARIANT_CMAKE_COMMON=(-S runners -DCMAKE_BUILD_TYPE="$build_type" -DBFCT_SOURCE_DIR="$source"
                        -DCMAKE_CXX_COMPILER="$(_variant_cache_value CMAKE_CXX_COMPILER)"
                        -DCMAKE_CXX_FLAGS="$(_variant_cache_value CMAKE_CXX_FLAGS)")
  # The study option of runners/bfct/CMakeLists.txt starts empty (BFCT's
  # default), so that a build directory configured earlier matches the variant:
  # the options of the variant come later on the command line, and the last -D
  # of a variable wins.
  VARIANT_CMAKE_COMMON+=(-DBFCT_IP_TREE=)
  # Also the settings that setup.sh may take in EXTRA_CMAKE_ARGS and that
  # change the build or let it configure: the flags of the build type, -march,
  # the CMake policy floor, an offline build (FetchContent's source
  # directories, but not FETCHCONTENT_BASE_DIR, which is that of the default
  # build) and the BLAS. Each is copied only when the default build sets it.
  # Other settings given to setup.sh in EXTRA_CMAKE_ARGS are not copied.
  local var value
  local copied=(BLA_VENDOR BFCT_BENCH_NATIVE CMAKE_POLICY_VERSION_MINIMUM FETCHCONTENT_FULLY_DISCONNECTED)
  [[ -n "$build_type" ]] && copied+=("CMAKE_CXX_FLAGS_${build_type^^}")
  mapfile -t -O "${#copied[@]}" copied < <(sed -n 's/^\(FETCHCONTENT_SOURCE_DIR_[A-Za-z0-9_]*\):[A-Z]*=.\+$/\1/p' "$VARIANT_DEFAULT_CACHE")
  for var in "${copied[@]}"; do
    value="$(_variant_cache_value "$var")"
    if [[ -n "$value" ]]; then VARIANT_CMAKE_COMMON+=("-D$var=$value"); fi
  done
}

# Build one variant: $1 study name, $2 machine's paths.yaml, $3 build directory,
# $4 parallel jobs, the rest its -D options. Needs variant_runners_setup first.
variant_runners_build() {
  local study="$1" paths="$2" dir="$3" jobs="$4"
  shift 4
  echo "== building a $study runner in $dir ($*)"
  cmake "${VARIANT_CMAKE_COMMON[@]}" -B "$dir" "$@"
  cmake --build "$dir" -j "$jobs" --target bfct_runner ground_truth
  uv run python "$(dirname "${BASH_SOURCE[0]}")/study_paths.py" "$study" --paths "$paths" --runners "$dir" \
    --out "$dir/paths.yaml" >/dev/null
}
