#!/usr/bin/env bash
# Run every measurement of the paper: the 13 experiments (run_experiments.sh),
# then the four studies (studies/<study>/run.sh), one after the other.
#
# Usage (after setup.sh and datasets/prepare.sh; it takes days, see reproduce/README.md):
#   reproduce/run_all.sh
#   SKIP_YOUTUBE=1 reproduce/run_all.sh   # without the YouTube-RGB dataset
#   reproduce/run_all.sh --help
#
# Stops at once if a dataset file is missing. After that, a failed experiment or
# study does not stop the others; the exit code is 1 if any failed or a method did
# not end ok (its runner reported an error or returned invalid results). Run it
# again after a stop or a failure: finished methods are skipped and stopped ones
# resume. A method that did not end ok counts as finished: run it again with the
# command that the script prints at the end. A method that exceeded a time limit
# is a result, not a failure: the script names it but does not exit with 1 for it.
#
# Environment variables (relative paths start from the current directory):
#   BENCH_DIR     Benchmark project; default: the parent of this script's directory.
#   PATHS         Machine paths; default: <BENCH_DIR>/paths.yaml.
#   SKIP_YOUTUBE  1 leaves out every measurement on YouTube-RGB: four experiments,
#                 the study hnsw_l2_ip, and parts of leaf_scan and ip_design.
set -euo pipefail

case "${1:-}" in
    --help|-h)
        echo "Usage: $0"
        echo "Environment: BENCH_DIR, PATHS, SKIP_YOUTUBE."
        exit 0
        ;;
    "") ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="${BENCH_DIR:-${SCRIPT_DIR}/..}"
BENCH_DIR="$(cd -- "$BENCH_DIR" && pwd)"
PYTHON="${BENCH_DIR}/.venv/bin/python"
PATHS="${PATHS:-${BENCH_DIR}/paths.yaml}"
[[ -x "$PYTHON" && -f "$PATHS" ]] || {
    echo "Missing $PYTHON or $PATHS (run setup.sh first)." >&2
    exit 1
}
export BENCH_DIR PATHS SKIP_YOUTUBE="${SKIP_YOUTUBE:-0}"

datasets=(sift1m sift10m arxiv2m)
# hnsw_l2_ip comes after the experiments, whose results it reads.
studies=(stopping_rule leaf_scan ip_design)
if [[ "$SKIP_YOUTUBE" == 0 ]]; then
    datasets+=(youtube_rgb1m)
    studies+=(hnsw_l2_ip)
fi

# Find a missing dataset now, not after the days that the others take.
"$PYTHON" - "$PATHS" "${datasets[@]}" <<'PY'
import sys
from pathlib import Path
from bfct_bench.config import load_paths

datasets = load_paths(Path(sys.argv[1])).datasets
missing = [f"{name}: not in {sys.argv[1]}" for name in sys.argv[2:] if name not in datasets]
missing += [f"{name}: {path} does not exist" for name in sys.argv[2:]
            for path in datasets.get(name, {}).values() if not path.exists()]
if missing:
    print("Missing datasets:", *missing, sep="\n  ", file=sys.stderr)
    print("Prepare them with datasets/prepare.sh (SKIP_YOUTUBE=1 leaves out YouTube-RGB).", file=sys.stderr)
    sys.exit(1)
PY

# End on Ctrl-C even if the interrupted command reports it as an ordinary failure.
trap 'exit 130' INT

failed=()
"${SCRIPT_DIR}/run_experiments.sh" || failed+=(run_experiments.sh)
for study in "${studies[@]}"; do
    echo "[$(date -Is)] Starting study ${study}"
    # These variables are settings of single studies: do not pass on the caller's.
    if (unset OUT BUILD_ROOT DATASETS; exec bash "${BENCH_DIR}/studies/${study}/run.sh"); then
        echo "[$(date -Is)] Finished study ${study}"
    else
        rc=$?
        echo "[$(date -Is)] Study ${study} failed (exit=${rc}); continuing."
        failed+=("studies/${study}")
    fi
done

# The exit codes do not cover the runners that reported an error or returned invalid
# results: look at the recorded statuses of what this run covers. Timeouts are only listed.
shopt -s nullglob  # hnsw_l2_ip has no experiment of its own
yamls=()
for yaml in "${BENCH_DIR}"/experiments/*.yaml "${BENCH_DIR}"/studies/*/*.yaml; do
    case "$(basename -- "$yaml")" in
        sift10k_*) continue ;;  # those of smoke.sh
        youtube_rgb1m_*) [[ "$SKIP_YOUTUBE" == 0 ]] || continue ;;
    esac
    yamls+=("$yaml")
done
exit_code=0
"$PYTHON" "${SCRIPT_DIR}/check_results.py" "${yamls[@]}" --paths "$PATHS" --allow-timeout || exit_code=1
if ((${#failed[@]})); then
    echo "Failed: ${failed[*]}. Fix the errors in the log above and run $0 again." >&2
    exit_code=1
fi
((exit_code == 0)) || exit "$exit_code"
echo "Every experiment and study finished. Draw the figures with reproduce/plot_all.sh."
