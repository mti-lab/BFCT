#!/usr/bin/env bash
# Draw every figure of the paper from the results of run_all.sh:
# plot_figures.sh (the experiments), then plot_ablation_figures.sh (the ablation
# studies). Stops when the first one fails.
#
# Usage:
#   reproduce/plot_all.sh
#   reproduce/plot_all.sh --dry-run       # Check inputs and print commands only.
#   SKIP_YOUTUBE=1 reproduce/plot_all.sh  # After run_all.sh with SKIP_YOUTUBE=1.
#   reproduce/plot_all.sh --help
#
# The environment variables of the two scripts apply to both: BENCH_DIR, PATHS,
# WORK_DIR, OUT_DIR, SKIP_YOUTUBE, and CHECK_STALE (plot_figures.sh only).
set -euo pipefail

case "${1:-}" in
    --help|-h)
        echo "Usage: $0 [--dry-run]"
        echo "Environment: BENCH_DIR, PATHS, WORK_DIR, OUT_DIR, SKIP_YOUTUBE, CHECK_STALE."
        exit 0
        ;;
    ""|--dry-run) ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
"${SCRIPT_DIR}/plot_figures.sh" "$@"
"${SCRIPT_DIR}/plot_ablation_figures.sh" "$@"
