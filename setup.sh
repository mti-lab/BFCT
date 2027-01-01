#!/usr/bin/env bash
# Set up bfct-bench in one step: the Python environment, the upstream sources of
# the compared methods (fetched at their pinned commits and patched), the
# runners and the ground truth tool, and paths.yaml.
#
#   ./setup.sh
#
# Edit the settings below before running it. The script can be run again at
# any time: finished steps are checked and skipped, and the build is
# incremental. See README.md ("Setup") for what each step does.

set -euo pipefail

# ---------------------------------------------------------------------------
# Settings. Edit these as needed.
# ---------------------------------------------------------------------------

# BFCT sources: the directory holding BFCT's faiss fork (faiss/), by default
# BFCT/ of this project. Needed for the BFCT, faiss and EMA runners; when
# empty, they are not built.
BFCT_SOURCE="BFCT"

# Compared methods to fetch and build. exact and the ground truth tool are
# always built, and BFCT and faiss whenever BFCT_SOURCE is set.
METHODS=(acorn curator digra ema hnswlib irangegraph)

# CMake build directory (paths.yaml points to it).
BUILD_DIR="runners/build"

# Parallel build jobs.
JOBS="$(nproc 2>/dev/null || echo 4)"

# BLAS library for CMake's FindBLAS (BLA_VENDOR), such as OpenBLAS; empty lets
# CMake pick the first one it finds.
BLAS_VENDOR=""

# Extra arguments for the CMake configure step.
EXTRA_CMAKE_ARGS=()

# ---------------------------------------------------------------------------

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# The CMake variable that enables the runner of each fetched method.
declare -A SOURCE_VAR=(
  [acorn]=ACORN_SOURCE_DIR
  [curator]=CURATOR_SOURCE_DIR
  [digra]=DIGRA_SOURCE_DIR
  [ema]=EMA_SOURCE_DIR
  [hnswlib]=HNSWLIB_SOURCE_DIR
  [irangegraph]=IRANGEGRAPH_SOURCE_DIR
)

log() { printf '\n==> %s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# True if version $1 is at least version $2 (dotted numbers).
version_at_least() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" == "$2" ]]; }

for method in "${METHODS[@]}"; do
  [[ -n "${SOURCE_VAR[$method]:-}" ]] || die "unknown method '$method' in METHODS (choose from ${!SOURCE_VAR[*]})"
done

if [[ -n "$BFCT_SOURCE" ]]; then
  [[ -d "$BFCT_SOURCE/faiss" ]] || die "BFCT_SOURCE=$BFCT_SOURCE does not hold BFCT's faiss fork (faiss/)"
  BFCT_SOURCE="$(cd "$BFCT_SOURCE" && pwd)"
else
  warn "BFCT_SOURCE is empty: the BFCT, faiss and EMA runners are not built"
  # EMA's runner links the faiss library of the BFCT build (for its k-means).
  kept=()
  for method in "${METHODS[@]}"; do
    [[ "$method" == ema ]] || kept+=("$method")
  done
  METHODS=("${kept[@]}")
fi

# ---------------------------------------------------------------------------
# 1. Required tools.
# ---------------------------------------------------------------------------
log "Checking the required tools"

for tool in git uv cmake; do
  command -v "$tool" >/dev/null || die "$tool is not installed (see README.md, Setup)"
done
command -v "${CXX:-c++}" >/dev/null || die "no C++ compiler (${CXX:-c++}) found"

cmake_version="$(cmake --version | head -n1 | awk '{print $3}')"
# The BFCT build (and the faiss and EMA runners on it) needs CMake 3.24.
cmake_required=3.18
[[ -n "$BFCT_SOURCE" ]] && cmake_required=3.24
version_at_least "$cmake_version" "$cmake_required" \
  || die "CMake $cmake_version is too old: $cmake_required or later is needed"
echo "git, uv, cmake $cmake_version and ${CXX:-c++} found"

# ---------------------------------------------------------------------------
# 2. Python environment.
# ---------------------------------------------------------------------------
log "Installing the Python environment (uv sync)"
uv sync

# ---------------------------------------------------------------------------
# 3. Upstream sources of the compared methods.
# ---------------------------------------------------------------------------
declare -A SOURCE_PATH=()
if [[ ${#METHODS[@]} -gt 0 ]]; then
  log "Fetching the upstream sources: ${METHODS[*]}"
  # fetch prints one absolute clone path per method, in the order given.
  fetch_out="$(uv run python -m bfct_bench.fetch "${METHODS[@]}")"
  mapfile -t fetched <<<"$fetch_out"
  [[ ${#fetched[@]} -eq ${#METHODS[@]} ]] || die "bfct_bench.fetch did not report every clone"
  for i in "${!METHODS[@]}"; do
    SOURCE_PATH[${METHODS[$i]}]="${fetched[$i]}"
  done
fi

# ---------------------------------------------------------------------------
# 4. Runners and the ground truth tool.
# ---------------------------------------------------------------------------
log "Configuring the runners in $BUILD_DIR"

# Every source variable is set on each run, to a path or to empty, so that a
# build directory configured earlier with other methods matches this run.
cmake_args=(-S runners -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release "-DBFCT_SOURCE_DIR=$BFCT_SOURCE")
for method in "${!SOURCE_VAR[@]}"; do
  cmake_args+=("-D${SOURCE_VAR[$method]}=${SOURCE_PATH[$method]:-}")
done
[[ -n "$BLAS_VENDOR" ]] && cmake_args+=("-DBLA_VENDOR=$BLAS_VENDOR")
cmake "${cmake_args[@]}" "${EXTRA_CMAKE_ARGS[@]}"

log "Building the runners ($JOBS jobs; the BFCT build takes several minutes)"
cmake --build "$BUILD_DIR" -j "$JOBS"

# The runners this configuration builds, by the directory name the pipeline
# looks up (<runners>/<runner>/<runner>_runner).
built=(exact)
[[ -n "$BFCT_SOURCE" ]] && built+=(bfct faiss)
built+=("${METHODS[@]}")
for runner in "${built[@]}"; do
  [[ -x "$BUILD_DIR/$runner/${runner}_runner" ]] || die "$BUILD_DIR/$runner/${runner}_runner was not built"
done
[[ -x "$BUILD_DIR/ground_truth/ground_truth" ]] || die "$BUILD_DIR/ground_truth/ground_truth was not built"

# ---------------------------------------------------------------------------
# 5. paths.yaml.
# ---------------------------------------------------------------------------
if [[ ! -f paths.yaml ]]; then
  log "Writing paths.yaml from paths.example.yaml"
  sed "s|^runners: .*|runners: $BUILD_DIR|" paths.example.yaml >paths.yaml
fi

log "Setup finished"
echo "Runners built in $BUILD_DIR: ${built[*]}"
echo
echo "Next, download the datasets (datasets/README.md), then:"
echo "  datasets/prepare.sh    # convert and check them, and set them in paths.yaml"
echo "  reproduce/smoke.sh     # check the whole chain on SIFT10K"
