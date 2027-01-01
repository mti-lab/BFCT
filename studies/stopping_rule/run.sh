#!/usr/bin/env bash
# Stopping rule: run the SIFT1M and SIFT10M experiments, then draw their figures (README.md).
#
# Usage (from any directory):
#   studies/stopping_rule/run.sh [bfct-bench run options, e.g. --memory-budget 48 or --methods patience --rerun]
#   studies/stopping_rule/run.sh --plot-only        # draw the figures of finished results only
#
# Environment:
#   PATHS  paths.yaml of the machine (default: paths.yaml in the repository root). The experiments run
#          with a copy whose work is <work>/ablation/stopping_rule (studies/study_paths.py), written to
#          <work>/ablation/stopping_rule/paths.yaml; give that copy to bfct-bench status/report.
#   OUT    output directory of the figures (default: <work>/ablation/stopping_rule/paper)
set -euo pipefail

STUDY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "$STUDY_DIR/../.." && pwd)"
# The experiments in the order of the figure's panels.
EXPERIMENTS=(
  "$STUDY_DIR/sift1m_stopping_rule.yaml"
  "$STUDY_DIR/sift10m_stopping_rule.yaml"
)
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
  # Each experiment shares the problem, ground truth and BFCT index of its *_static_range experiment.
  # Run one after the other so that the QPS is timed on an otherwise idle machine.
  for experiment in "${EXPERIMENTS[@]}"; do
    uv run bfct-bench run "$experiment" --paths "$STUDY_PATHS" "$@"
  done
fi
uv run python "$STUDY_DIR/plot.py" --experiment "${EXPERIMENTS[@]}" --paths "$STUDY_PATHS" "${OUT_ARGS[@]}"
