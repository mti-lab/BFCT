#!/usr/bin/env bash
# hnsw_l2_ip: generate the two problems (YouTube-RGB 1M range, L2 and IP) if they are
# not in the cache, build and probe the hnswlib graph of each, analyse the ground
# truth, the graphs and the searches, then draw the figures (README.md).
#
# Usage (from any directory):
#   studies/hnsw_l2_ip/run.sh [measure.py options, e.g. --queries 2000 or --threads 8]
#   studies/hnsw_l2_ip/run.sh --plot-only     # draw the figures of finished tables only
#
# Environment:
#   PATHS  paths.yaml of the machine (default: paths.yaml in the repository root). Its runner
#          build gives the hnswlib clone and compiler of the probe. The study writes to
#          <work>/ablation/hnsw_l2_ip (studies/study_paths.py) and reads the production
#          results of the two experiments from <work>/<experiment>/results, if any.
#   OUT    output directory of the figures (default: <work>/ablation/hnsw_l2_ip/paper)
set -euo pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "$STUDY_DIR/../.." && pwd)"
# The experiments whose problems the study measures (measure.py's EXPERIMENTS).
EXPERIMENTS=(
  "$BENCH_DIR/experiments/youtube_rgb1m_static_range.yaml"
  "$BENCH_DIR/experiments/youtube_rgb1m_ip_static_range.yaml"
)
PATHS="${PATHS:-$BENCH_DIR/paths.yaml}"
# A relative PATHS or OUT is taken from the directory the script was started in.
PATHS="$(realpath "$PATHS")"
OUT_ARGS=()
if [[ -n "${OUT:-}" ]]; then
  OUT_ARGS=(--out "$(realpath -m "$OUT")")
fi

cd "$BENCH_DIR"
STUDY_PATHS="$(uv run python "$STUDY_DIR/../study_paths.py" "$(basename "$STUDY_DIR")" --paths "$PATHS")"
if [[ "${1:-}" == "--plot-only" ]]; then
  shift
  if [[ $# -gt 0 ]]; then
    echo "error: --plot-only takes no other arguments" >&2
    exit 2
  fi
else
  # The problems are those of the experiments (shared with experiments/ through the cache).
  for experiment in "${EXPERIMENTS[@]}"; do
    uv run bfct-bench generate "$experiment" --paths "$STUDY_PATHS"
  done
  uv run python "$STUDY_DIR/measure.py" --paths "$STUDY_PATHS" "$@"
fi
uv run python "$STUDY_DIR/plot.py" --paths "$STUDY_PATHS" "${OUT_ARGS[@]}"
