#!/usr/bin/env bash
# Leaf scan: run the three experiments of this study (SIFT1M with L2, YouTube-RGB with L2 and with the
# inner product), then draw its figures (README.md).
#
# Usage (from any directory):
#   studies/leaf_scan/run.sh [bfct-bench run options, e.g. --memory-budget 48 or --methods sq8 --rerun]
#   studies/leaf_scan/run.sh --plot-only        # draw the figures of finished results only
#
# Environment:
#   PATHS  paths.yaml of the machine (default: paths.yaml in the repository root). The experiments run
#          with a copy whose work is <work>/ablation/leaf_scan (studies/study_paths.py), written to
#          <work>/ablation/leaf_scan/paths.yaml; give that copy to bfct-bench status/report.
#   OUT    output directory of the figures (default: <work>/ablation/leaf_scan/paper)
#   SKIP_YOUTUBE  1 leaves the YouTube-RGB experiments out of the runs and the figures
set -euo pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "$STUDY_DIR/../.." && pwd)"
# The experiments in the order of the panels; plot.py takes the same order when given none.
EXPERIMENTS=(
  "$STUDY_DIR/sift1m_leaf_scan.yaml"
  "$STUDY_DIR/youtube_rgb1m_leaf_scan.yaml"
  "$STUDY_DIR/youtube_rgb1m_ip_leaf_scan.yaml"
)
if [[ "${SKIP_YOUTUBE:-0}" != 0 ]]; then
  EXPERIMENTS=("$STUDY_DIR/sift1m_leaf_scan.yaml")
fi
PATHS="${PATHS:-$BENCH_DIR/paths.yaml}"
# A relative PATHS or OUT is taken from the directory the script was started in.
PATHS="$(realpath "$PATHS")"
OUT_ARGS=()
if [[ -n "${OUT:-}" ]]; then
  OUT_ARGS=(--out "$(realpath -m "$OUT")")
fi

cd "$BENCH_DIR"
# The study's paths.yaml: that of PATHS with its work moved to <work>/ablation/<study>,
# so that the experiments and the figures are kept apart from those of experiments/.
STUDY_PATHS="$(uv run python "$STUDY_DIR/../study_paths.py" "$(basename "$STUDY_DIR")" --paths "$PATHS")"
if [[ "${1:-}" == "--plot-only" ]]; then
  shift
  if [[ $# -gt 0 ]]; then
    echo "error: --plot-only takes no other arguments" >&2
    exit 2
  fi
else
  # Each experiment shares the problem and the ground truth of its experiments/*_static_range.yaml
  # (and, for a variant whose build is written as that of the BFCT, its cached index: README.md),
  # tunes and runs the four leaf scans, and writes results/ and the pipeline's figures. One after the
  # other: the QPS is timed on an otherwise idle machine.
  for experiment in "${EXPERIMENTS[@]}"; do
    uv run bfct-bench run "$experiment" --paths "$STUDY_PATHS" "$@"
  done
fi
uv run python "$STUDY_DIR/plot.py" --experiment "${EXPERIMENTS[@]}" --paths "$STUDY_PATHS" "${OUT_ARGS[@]}"
