#!/usr/bin/env bash
# Inner-product design: build the BFCT runner of each tree, run the
# experiments of this study one after another (the three trees on YouTube-RGB
# and on arXiv, and the L2 reference on arXiv), then draw the figures
# (README.md).
#
# Usage (from any directory):
#   studies/ip_design/run.sh [bfct-bench run options, e.g. --memory-budget 48 or --rerun --methods spread]
#
# --methods is narrowed for each experiment to the methods it has (the tree
# experiments have centroid and spread, the L2 reference has l2); an
# experiment with none of them is skipped, and a name that no experiment run
# has is an error.
#   studies/ip_design/run.sh --build-only      # build the tree runners only
#   studies/ip_design/run.sh --plot-only       # draw the figures of finished results only
#
# Environment:
#   PATHS       paths.yaml of the machine (default: paths.yaml in the repository root).
#               Its runners are the default build (tree capped); the other
#               trees copy that build's configuration
#               (studies/variant_runners.sh; other settings given to setup.sh
#               in EXTRA_CMAKE_ARGS are not copied). The experiments run with a
#               copy whose work is <work>/ablation/ip_design
#               (studies/study_paths.py), written to
#               <work>/ablation/ip_design/paths.yaml; give that copy to
#               bfct-bench status/report for the tree capped, and
#               <BUILD_ROOT>/<tree>/paths.yaml for the other trees.
#   BUILD_ROOT  directory of the tree builds (default: runners/build_ip_tree
#               in the repository root); tree <t> is built in <BUILD_ROOT>/<t>, with its
#               paths.yaml (that of the study with the runners of the build) next to it
#   JOBS        parallel jobs of the builds (default: nproc)
#   DATASETS    datasets whose experiments are run (default: youtube_rgb1m arxiv2m);
#               the figure always draws both
#   SKIP_YOUTUBE  1 leaves YouTube-RGB out of the study: arXiv alone is run and drawn
#   OUT         output directory of the figures (default: <work>/ablation/ip_design/paper)
set -euo pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "$STUDY_DIR/../.." && pwd)"
PATHS="${PATHS:-$BENCH_DIR/paths.yaml}"
# A relative PATHS, BUILD_ROOT or OUT is taken from the directory the script was started in.
PATHS="$(realpath "$PATHS")"
BUILD_ROOT="$(realpath -m "${BUILD_ROOT:-$BENCH_DIR/runners/build_ip_tree}")"
JOBS="${JOBS:-$(nproc)}"
OUT_ARGS=()
if [[ -n "${OUT:-}" ]]; then
  OUT_ARGS=(--out "$(realpath -m "$OUT")")
fi

cd "$BENCH_DIR"
# The study's paths.yaml: that of PATHS with its work moved to <work>/ablation/ip_design,
# so that the experiments and the figures are kept apart from those of experiments/.
STUDY="$(basename "$STUDY_DIR")"
STUDY_PATHS="$(uv run python "$STUDY_DIR/../study_paths.py" "$STUDY" --paths "$PATHS")"
mapfile -t TREES < <(uv run python "$STUDY_DIR/ip_trees.py" names)
DEFAULT_TREE=capped
# The datasets of the study, in the order of the figure's panels.
ALL_DATASETS=(youtube_rgb1m arxiv2m)
if [[ "${SKIP_YOUTUBE:-0}" != 0 ]]; then ALL_DATASETS=(arxiv2m); fi
read -r -a DATASETS <<< "${DATASETS:-${ALL_DATASETS[*]}}"

# The experiment of a dataset ($1) and tree ($2), and the dataset's L2
# reference (the problem solved as L2, run with the default build), if it has one.
experiment() { echo "$STUDY_DIR/$1_ip_design_$2.yaml"; }
reference() { echo "$STUDY_DIR/$1_ip_design_l2_metric.yaml"; }
variant_paths() {
  if [[ "$1" == "$DEFAULT_TREE" ]]; then echo "$STUDY_PATHS"; else echo "$BUILD_ROOT/$1/paths.yaml"; fi
}

# The tree builds copy the configuration of the default build (variant_runners.sh).
source "$STUDY_DIR/../variant_runners.sh"

build_trees() {
  variant_runners_setup "$PATHS"
  for tree in "${TREES[@]}"; do
    [[ "$tree" == "$DEFAULT_TREE" ]] && continue
    mapfile -t defs < <(uv run python "$STUDY_DIR/ip_trees.py" cmake-args "$tree")
    variant_runners_build "$STUDY" "$PATHS" "$BUILD_ROOT/$tree" "$JOBS" "${defs[@]}"
  done
}

case "${1:-}" in
  --plot-only|--build-only)
    mode="$1"
    shift
    if [[ $# -gt 0 ]]; then
      echo "error: $mode takes no other arguments" >&2
      exit 2
    fi
    ;;
  *) mode=run ;;
esac

if [[ "$mode" != --plot-only ]]; then
  build_trees
fi
[[ "$mode" == --build-only ]] && exit 0
if [[ "$mode" == run ]]; then
  # The options of bfct-bench run, with the names of --methods apart
  # (--methods <name> ... up to the next option, or --methods=<name>).
  OPTIONS=()
  METHODS=()
  HAS_METHODS=0
  args=("$@")
  i=0
  while (( i < ${#args[@]} )); do
    arg="${args[i]}"
    i=$((i + 1))
    if [[ "$arg" == --methods ]]; then
      HAS_METHODS=1
      while (( i < ${#args[@]} )) && [[ "${args[i]}" != -* ]]; do
        METHODS+=("${args[i]}")
        i=$((i + 1))
      done
    elif [[ "$arg" == --methods=* ]]; then
      HAS_METHODS=1
      METHODS+=("${arg#--methods=}")
    else
      OPTIONS+=("$arg")
    fi
  done
  # The experiments to run, in order (per dataset, the three trees, then the
  # L2 reference if the dataset has one), with the tree of each (whose
  # paths.yaml it runs with; the L2 reference runs with the default build) and its label.
  RUN_YAMLS=()
  RUN_TREES=()
  RUN_LABELS=()
  for dataset in "${DATASETS[@]}"; do
    for tree in "${TREES[@]}"; do
      RUN_YAMLS+=("$(experiment "$dataset" "$tree")")
      RUN_TREES+=("$tree")
      RUN_LABELS+=("$dataset, tree $tree")
    done
    if [[ -f "$(reference "$dataset")" ]]; then
      RUN_YAMLS+=("$(reference "$dataset")")
      RUN_TREES+=("$DEFAULT_TREE")
      RUN_LABELS+=("$dataset, L2 reference")
    fi
  done
  # The methods of each experiment, and a check that every name of --methods
  # is in one of them, before anything runs.
  RUN_METHODS=()
  if (( HAS_METHODS )); then
    if (( ${#METHODS[@]} == 0 )); then
      echo "error: --methods needs a method name" >&2
      exit 2
    fi
    declare -A FOUND=()
    for yaml in "${RUN_YAMLS[@]}"; do
      mapfile -t own < <(uv run bfct-bench methods "$yaml")
      mine=()
      for m in "${METHODS[@]}"; do
        for o in "${own[@]}"; do
          if [[ "$m" == "$o" ]]; then
            mine+=("$m")
            FOUND["$m"]=1
          fi
        done
      done
      RUN_METHODS+=("${mine[*]}")
    done
    for m in "${METHODS[@]}"; do
      if [[ -z "${FOUND[$m]:-}" ]]; then
        echo "error: --methods: $m is in none of the experiments run (DATASETS: ${DATASETS[*]})" >&2
        exit 2
      fi
    done
  fi
  # One experiment after another, after every build, so that the QPS is timed
  # on an otherwise idle machine. Each shares the problem of
  # experiments/<dataset>_ip_static_range.yaml, builds (or reuses) the index of
  # its tree, and tunes and runs both node scores.
  for k in "${!RUN_YAMLS[@]}"; do
    if (( HAS_METHODS )); then
      read -r -a mine <<< "${RUN_METHODS[k]}"
      if (( ${#mine[@]} == 0 )); then
        echo "== ${RUN_LABELS[k]}: skipped (none of --methods ${METHODS[*]})"
        continue
      fi
      echo "== ${RUN_LABELS[k]}"
      uv run bfct-bench run "${RUN_YAMLS[k]}" --paths "$(variant_paths "${RUN_TREES[k]}")" "${OPTIONS[@]}" --methods "${mine[@]}"
    else
      echo "== ${RUN_LABELS[k]}"
      uv run bfct-bench run "${RUN_YAMLS[k]}" --paths "$(variant_paths "${RUN_TREES[k]}")" "${OPTIONS[@]}"
    fi
  done
fi
experiments=()
for dataset in "${ALL_DATASETS[@]}"; do
  for tree in "${TREES[@]}"; do
    experiments+=("$(experiment "$dataset" "$tree")")
  done
  if [[ -f "$(reference "$dataset")" ]]; then experiments+=("$(reference "$dataset")"); fi
done
uv run python "$STUDY_DIR/plot.py" --experiment "${experiments[@]}" --paths "$STUDY_PATHS" "${OUT_ARGS[@]}"
