#!/usr/bin/env bash
# Run the experiments of the paper's figures, one after the other.
#
# Usage (after setup.sh, with the datasets in paths.yaml; see reproduce/README.md):
#   reproduce/run_experiments.sh
#   reproduce/run_experiments.sh --help
#   PATHS=/data/paths.yaml reproduce/run_experiments.sh
#   SKIP_YOUTUBE=1 reproduce/run_experiments.sh  # without the YouTube-RGB dataset
#
# Each experiment runs with `bfct-bench run`, which skips finished methods and
# resumes a stopped one, so the script can be run again after a stop. A failed
# experiment does not stop the others; the exit code is 1 if any failed.
# The drift experiments start from the values chosen by sift1m_static_range
# (their tuned_on), which therefore runs first. If an experiment named in a
# tuned_on failed, the dependent experiment still runs, but each of its dynamic
# methods whose method there did not end ok has no value to start from and is
# skipped; the script then prints a warning that names the dependency, before
# the run and again at the end.
#
# Environment variables (relative paths start from the current directory):
#   BENCH_DIR  Benchmark project; default: the parent of this script's directory.
#   PATHS      Machine paths; default: <BENCH_DIR>/paths.yaml.
#   SKIP_YOUTUBE  1 leaves out the four experiments on YouTube-RGB.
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
if (($# > 0)); then
    echo "Expected no arguments." >&2
    exit 2
fi

# In execution order (without .yaml).
readonly EXPERIMENTS=(
    sift1m_static_range
    sift1m_static_multipredicate
    sift10m_static_range
    sift10m_static_multipredicate
    youtube_rgb1m_static_range
    youtube_rgb1m_static_multipredicate
    youtube_rgb1m_ip_static_range
    youtube_rgb1m_ip_static_multipredicate
    arxiv2m_ip_static_range
    arxiv2m_ip_static_multipredicate

    sift1m_drift_attr
    sift1m_drift_vector_insert
    sift1m_drift_vector_delete
)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="${BENCH_DIR:-${SCRIPT_DIR}/..}"
BENCH_DIR="$(cd -- "$BENCH_DIR" && pwd)"
BENCH="${BENCH_DIR}/.venv/bin/bfct-bench"
PATHS="${PATHS:-${BENCH_DIR}/paths.yaml}"
[[ -x "$BENCH" && -f "$PATHS" ]] || {
    echo "Missing $BENCH or $PATHS (run setup.sh first)." >&2
    exit 1
}

# Print the experiment named in the tuned_on of an experiment YAML (without
# .yaml), or nothing if it has none.
tuned_on_of() {
    sed -n -E 's/^tuned_on:[[:space:]]*["'\'']?([^"'\''[:space:]#]+)["'\'']?.*$/\1/p' "$1" |
        sed -E 's/\.yaml$//'
}

exit_code=0
declare -A failed=()   # experiments that failed in this run
dependency_warnings=() # repeated at the end so they are not lost in the logs
for experiment in "${EXPERIMENTS[@]}"; do
    if [[ "${SKIP_YOUTUBE:-0}" != 0 && "$experiment" == youtube_rgb1m_* ]]; then
        echo "[$(date -Is)] Skipping ${experiment} (SKIP_YOUTUBE)"
        continue
    fi
    yaml="${BENCH_DIR}/experiments/${experiment}.yaml"
    tuned_on="$(tuned_on_of "$yaml")"
    if [[ -n "$tuned_on" && -n "${failed[$tuned_on]:-}" ]]; then
        warning="WARNING: ${experiment} depends on ${tuned_on} (tuned_on), which failed;"
        warning+=" its dynamic methods whose method there did not end ok are skipped."
        warning+=" Fix and rerun ${tuned_on}, then rerun ${experiment}."
        echo "[$(date -Is)] ${warning}" >&2
        dependency_warnings+=("$warning")
    fi
    echo "[$(date -Is)] Starting ${experiment}"
    if "$BENCH" run "$yaml" --paths "$PATHS"; then
        echo "[$(date -Is)] Finished ${experiment}"
    else
        rc=$?
        echo "[$(date -Is)] ${experiment} failed (exit=${rc}); continuing."
        failed[$experiment]=1
        exit_code=1
    fi
done
for warning in "${dependency_warnings[@]}"; do
    echo "$warning" >&2
done
exit "$exit_code"
