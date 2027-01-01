#!/usr/bin/env bash
# Check the whole chain on SIFT10K in a few minutes: every method on the static
# and the three drift experiments, their results, and figures in the paper's
# layout. The numbers mean nothing for the paper.
#
# Usage (after setup.sh and datasets/prepare.sh):
#   reproduce/smoke.sh
#   reproduce/smoke.sh --help
#   PATHS=/data/paths.yaml reproduce/smoke.sh
#
# Stops at the first failure, a method that does not end ok included (except the
# unsupported ones: iRangeGraph on the drift experiments, DIGRA on attribute drift).
# Run it again after a stop: finished methods are skipped. A method that did not
# end ok must first be run again with the command that the script prints.
# Writes <work>/sift10k_*/ and the figures of <work>/smoke_figures/.
#
# Environment variables (relative paths start from the current directory):
#   BENCH_DIR  Benchmark project; default: the parent of this script's directory.
#   PATHS      Machine paths; default: <BENCH_DIR>/paths.yaml.
set -euo pipefail

case "${1:-}" in
    --help|-h)
        echo "Usage: $0"
        echo "Environment: BENCH_DIR, PATHS."
        exit 0
        ;;
    "") ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="${BENCH_DIR:-${SCRIPT_DIR}/..}"
BENCH_DIR="$(cd -- "$BENCH_DIR" && pwd)"
BENCH="${BENCH_DIR}/.venv/bin/bfct-bench"
PYTHON="${BENCH_DIR}/.venv/bin/python"
PATHS="${PATHS:-${BENCH_DIR}/paths.yaml}"
[[ -x "$BENCH" && -x "$PYTHON" && -f "$PATHS" ]] || {
    echo "Missing $BENCH, $PYTHON or $PATHS (run setup.sh first)." >&2
    exit 1
}

readonly DRIFTS=(attr vector_insert vector_delete)

# The drift experiments start from the values chosen in the static one (tuned_on).
for experiment in sift10k_static_range "${DRIFTS[@]/#/sift10k_drift_}"; do
    echo "[smoke] ${experiment}"
    yaml="${BENCH_DIR}/experiments/${experiment}.yaml"
    "$BENCH" run "$yaml" --paths "$PATHS"
    # The run exits with 0 even if a runner reported an error: look at the recorded statuses.
    allowed=()
    [[ "$experiment" != sift10k_drift_* ]] || allowed=(--allow-unsupported iRangeGraph)
    [[ "$experiment" != sift10k_drift_attr ]] || allowed+=(--allow-unsupported DIGRA)
    "$PYTHON" "${SCRIPT_DIR}/check_results.py" "$yaml" --paths "$PATHS" "${allowed[@]}"
done

WORK_DIR="$("$PYTHON" -c '
import sys
from pathlib import Path
from bfct_bench.config import load_paths
print(load_paths(Path(sys.argv[1])).work)
' "$PATHS")"
OUT_DIR="${WORK_DIR}/smoke_figures"
STATIC_RESULTS="${WORK_DIR}/sift10k_static_range/results"
TARGET="$("$PYTHON" -c '
import json
import sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["target"])
' "${STATIC_RESULTS}/selection.json")"

# One figure of each kind that plot_figures.sh draws.
plot() {
    local module="$1" name="$2"
    shift 2
    echo "[smoke] ${name} (${module})"
    "$PYTHON" -m "bfct_bench.paper.${module}" --out "$OUT_DIR" --name "$name" "$@"
}
plot panels static_range --panel "SIFT10K (L2)=${STATIC_RESULTS}"
plot costs static_range --panel "SIFT10K=${STATIC_RESULTS}"
for drift in "${DRIFTS[@]}"; do
    plot drift "drift_${drift}" --target "$TARGET" \
        --points "${WORK_DIR}/sift10k_drift_${drift}/figures/sift10k_drift_${drift}_drift_points.csv"
done
plot update_time drift_update_time \
    --panel "Insert=${WORK_DIR}/sift10k_drift_vector_insert/results/update_times.csv" \
    --panel "Delete=${WORK_DIR}/sift10k_drift_vector_delete/results/update_times.csv" \
    --panel "Attribute update=${WORK_DIR}/sift10k_drift_attr/results/update_times.csv"

echo "[smoke] passed; figures: ${OUT_DIR}"
