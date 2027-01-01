#!/usr/bin/env bash
# Draw the paper figures from the experiments of run_experiments.sh.
#
# Usage (after the experiments finish):
#   reproduce/plot_figures.sh
#   reproduce/plot_figures.sh --dry-run  # Check inputs and print commands only.
#   reproduce/plot_figures.sh --help
#
# To use another input workspace or output directory:
#   WORK_DIR=/data/work OUT_DIR=/data/paper_figures reproduce/plot_figures.sh
# To use other machine paths:
#   PATHS=/data/paths.yaml reproduce/plot_figures.sh
#
# Environment variables (relative paths start from the current directory):
#   BENCH_DIR  Benchmark project; default: the parent of this script's directory.
#              Its .venv/bin/python must have bfct-bench installed (setup.sh).
#   PATHS      Machine paths; default: <BENCH_DIR>/paths.yaml.
#              The work entry is resolved relative to this YAML's directory.
#   WORK_DIR   Parent of experiment directories; overrides work and skips PATHS.
#   OUT_DIR    Output directory; default: <WORK_DIR>/paper_figures.
#   CHECK_STALE  0 skips the check that the reports match the current YAMLs
#              (for a copied workspace without paths.yaml's cache, runners and datasets).
#   SKIP_YOUTUBE  1 draws without YouTube-RGB: the static figures lose its panel, and
#              static_youtube_l2_ip and static_youtube_l2 are not drawn.
#
# Requires finished results/ and figures/; use bfct-bench report if reports are missing.
# Refuses to draw when a method is not done with the current YAML or results/ is older.
# Writes 15 PDFs (13 with SKIP_YOUTUBE=1) and matching PNGs, plus points/costs/stats CSVs; existing files are overwritten.
# See reproduce/README.md for the figures and their experiments.
set -euo pipefail

dry_run=0
case "${1:-}" in
    --dry-run) dry_run=1 ;;
    --help|-h)
        echo "Usage: $0 [--dry-run]"
        echo "Environment: BENCH_DIR, PATHS, WORK_DIR, OUT_DIR, CHECK_STALE, SKIP_YOUTUBE."
        exit 0
        ;;
    "") ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac
if (($# > 1)); then
    echo "Expected at most one argument." >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="${BENCH_DIR:-${SCRIPT_DIR}/..}"
BENCH_DIR="$(cd -- "$BENCH_DIR" && pwd)"
PYTHON="${BENCH_DIR}/.venv/bin/python"
PATHS="${PATHS:-${BENCH_DIR}/paths.yaml}"
[[ -x "$PYTHON" ]] || {
    echo "Benchmark Python is missing: $PYTHON (run setup.sh first)." >&2
    exit 1
}

# Use the pipeline's resolver: relative work paths belong to paths.yaml's directory.
# WORK_DIR also accepts a copied workspace without datasets, runners or paths.yaml.
if [[ -z "${WORK_DIR:-}" ]]; then
    WORK_DIR="$("$PYTHON" -c '
import sys
from pathlib import Path
from bfct_bench.config import load_paths
print(load_paths(Path(sys.argv[1])).work)
' "$PATHS")"
fi
OUT_DIR="${OUT_DIR:-${WORK_DIR}/paper_figures}"

DATASETS=(SIFT1M SIFT10M YouTube-RGB arXiv)
RANGE_EXPERIMENTS=(
    sift1m_static_range
    sift10m_static_range
    youtube_rgb1m_ip_static_range
    arxiv2m_ip_static_range
)
MULTIPREDICATE_EXPERIMENTS=(
    sift1m_static_multipredicate
    sift10m_static_multipredicate
    youtube_rgb1m_ip_static_multipredicate
    arxiv2m_ip_static_multipredicate
)
# The L2 experiment of the YouTube-RGB figures.
YOUTUBE_L2_EXPERIMENTS=(youtube_rgb1m_static_range)
if [[ "${SKIP_YOUTUBE:-0}" != 0 ]]; then
    DATASETS=(SIFT1M SIFT10M arXiv)
    RANGE_EXPERIMENTS=(sift1m_static_range sift10m_static_range arxiv2m_ip_static_range)
    MULTIPREDICATE_EXPERIMENTS=(sift1m_static_multipredicate sift10m_static_multipredicate
                                arxiv2m_ip_static_multipredicate)
    YOUTUBE_L2_EXPERIMENTS=()
fi
readonly DATASETS RANGE_EXPERIMENTS MULTIPREDICATE_EXPERIMENTS YOUTUBE_L2_EXPERIMENTS
readonly DRIFTS=(attr vector_insert vector_delete)

# Check every input before drawing, including the CSVs that report writes for drift.
missing=0
require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Missing input: $1" >&2
        missing=1
    fi
}
for experiment in "${RANGE_EXPERIMENTS[@]}" "${MULTIPREDICATE_EXPERIMENTS[@]}" "${YOUTUBE_L2_EXPERIMENTS[@]}"; do
    require_file "${WORK_DIR}/${experiment}/results/results.csv"
    require_file "${WORK_DIR}/${experiment}/results/selection.json"
done
for drift in "${DRIFTS[@]}"; do
    experiment="sift1m_drift_${drift}"
    require_file "${WORK_DIR}/${experiment}/figures/${experiment}_drift_points.csv"
    require_file "${WORK_DIR}/${experiment}/results/update_times.csv"
done
if ((missing)); then
    echo "Finish the experiments (reproduce/run_experiments.sh) and run bfct-bench report for missing reports." >&2
    exit 1
fi

# Check that the reports match the current experiment YAMLs. Every method must
# be done with its current fingerprint (bfct-bench status), and results/ must
# hold exactly the done methods and be written after their last selection.json.
# This catches a figure drawn from old settings (a stale method that report
# silently leaves out, or a report written before a --rerun finished).
# The fingerprints need paths.yaml's cache, runners and datasets; set
# CHECK_STALE=0 for a copied workspace without them.
EXPERIMENTS_DIR="${BENCH_DIR}/experiments"
if [[ "${CHECK_STALE:-1}" != 0 ]]; then
    [[ -f "$PATHS" ]] || {
        echo "Freshness check needs machine paths: $PATHS (set PATHS, or CHECK_STALE=0 to skip)." >&2
        exit 1
    }
    "$PYTHON" -I - "$PATHS" "$WORK_DIR" "$EXPERIMENTS_DIR" \
        "${RANGE_EXPERIMENTS[@]}" "${MULTIPREDICATE_EXPERIMENTS[@]}" "${YOUTUBE_L2_EXPERIMENTS[@]}" \
        "${DRIFTS[@]/#/sift1m_drift_}" <<'EOF'
import dataclasses
import json
import sys
from pathlib import Path

from bfct_bench.config import load_experiment, load_paths
from bfct_bench.pipeline import Pipeline

paths_file, work, experiments_dir, *names = sys.argv[1:]
# The fingerprints use the cache, runners and datasets of paths.yaml; the
# outputs are read from WORK_DIR, which may differ from paths.yaml's work.
paths = dataclasses.replace(load_paths(Path(paths_file)), work=Path(work).resolve())
problems = []
for name in names:
    pipeline = Pipeline(load_experiment(Path(experiments_dir) / f"{name}.yaml"), paths)
    done = set()
    for method, state, detail in pipeline.status():
        if state == "done":
            done.add(method)
        elif state != "skipped":  # skipped: a dynamic method without a tuned_on value
            problems.append(f"{name}: {method} is {state}" + (f" ({detail})" if detail else ""))
    selection_file = pipeline.work / "results" / "selection.json"
    reported = {e["method_name"] for e in json.loads(selection_file.read_text(encoding="utf-8"))["methods"]}
    if reported != done:
        problems.append(f"{name}: results/ reports {sorted(reported)}, but the done methods are {sorted(done)}")
    newest = max((pipeline.method_dir(m) / "selection.json").stat().st_mtime for m in done) if done else 0.0
    if selection_file.stat().st_mtime < newest:
        problems.append(f"{name}: results/ is older than a method's selection.json")
for p in problems:
    print(f"Stale input: {p}", file=sys.stderr)
if problems:
    print("Run the stale methods with bfct-bench run, then bfct-bench report.", file=sys.stderr)
    sys.exit(1)
EOF
fi

# The methods left out of the delete and attribute-update panels are each
# experiment's own plot.skip_update_time, so that this figure matches the
# pipeline's figures.
skip_update_time() {
    "$PYTHON" -I -c '
import sys
from pathlib import Path
from bfct_bench.config import load_experiment
print(",".join(load_experiment(Path(sys.argv[1])).skip_update_time))
' "${EXPERIMENTS_DIR}/$1.yaml"
}
DELETE_SKIP="$(skip_update_time sift1m_drift_vector_delete)"
ATTR_SKIP="$(skip_update_time sift1m_drift_attr)"

# Read the recall target recorded with the plotted results, rather than a live config.
TARGET="$("$PYTHON" -c '
import json
import sys
from pathlib import Path
selection = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(selection["target"])
' "${WORK_DIR}/sift1m_static_range/results/selection.json")"

# The metric of an experiment, as the QPS panels name it after the dataset: (L2) or (IP).
# Read from its YAML, as the copied results/ do not record it.
metric_label() {
    "$PYTHON" -I -c '
import sys
from pathlib import Path
from bfct_bench.config import load_experiment
print(load_experiment(Path(sys.argv[1])).problem["dataset"]["metric"].upper())
' "${EXPERIMENTS_DIR}/$1.yaml"
}

# The QPS panels are titled "<dataset> (<metric>)"; the cost groups by the dataset only.
range_panels=()
multipredicate_panels=()
cost_panels=()
for i in "${!DATASETS[@]}"; do
    range_panels+=(--panel "${DATASETS[$i]} ($(metric_label "${RANGE_EXPERIMENTS[$i]}"))=${WORK_DIR}/${RANGE_EXPERIMENTS[$i]}/results")
    multipredicate_panels+=(--panel "${DATASETS[$i]} ($(metric_label "${MULTIPREDICATE_EXPERIMENTS[$i]}"))=${WORK_DIR}/${MULTIPREDICATE_EXPERIMENTS[$i]}/results")
    cost_panels+=(--panel "${DATASETS[$i]}=${WORK_DIR}/${RANGE_EXPERIMENTS[$i]}/results")
done

plot() {
    local module="$1" name="$2"
    shift 2
    local command=("$PYTHON" -m "bfct_bench.paper.${module}" --out "$OUT_DIR" --name "$name" "$@")
    if ((dry_run)); then
        printf '%q ' "${command[@]}"
        printf '\n'
    else
        echo "[paper] ${name} (${module})"
        "${command[@]}"
    fi
}

# The QPS figures draw only the points that reach the recall target, which their y label states.
# The rows of panels of QPS or recall have plot areas wider than tall (ASPECT), to keep the
# figures low; the update times keep the panel widths of their methods.
readonly ASPECT=0.75
plot panels static_range --aspect "$ASPECT" "${range_panels[@]}"
# Seven legend entries (no iRangeGraph, no DIGRA) fit in one row.
plot panels static_multipredicate --legend-rows 1 --aspect "$ASPECT" "${multipredicate_panels[@]}"
plot costs static_range "${cost_panels[@]}"
for drift in "${DRIFTS[@]}"; do
    experiment="sift1m_drift_${drift}"
    plot drift "drift_${drift}" --target "$TARGET" --aspect "$ASPECT" \
        --points "${WORK_DIR}/${experiment}/figures/${experiment}_drift_points.csv"
done
# The three drift experiments side by side at a selectivity of 1%. Three panels are wider than
# four, so a lower aspect (SEL_ASPECT) gives them about the height of the rows of four panels.
readonly SEL_ASPECT=0.55
plot drift_selectivity drift_sel_1pct --selectivity 0.01 --target "$TARGET" --aspect "$SEL_ASPECT" \
    --panel "Insert=${WORK_DIR}/sift1m_drift_vector_insert/figures/sift1m_drift_vector_insert_drift_points.csv" \
    --panel "Delete=${WORK_DIR}/sift1m_drift_vector_delete/figures/sift1m_drift_vector_delete_drift_points.csv" \
    --panel "Attribute update=${WORK_DIR}/sift1m_drift_attr/figures/sift1m_drift_attr_drift_points.csv"
update_time_panels=(
    --panel "Insert=${WORK_DIR}/sift1m_drift_vector_insert/results/update_times.csv"
    --panel "Delete=${WORK_DIR}/sift1m_drift_vector_delete/results/update_times.csv"
    --panel "Attribute update=${WORK_DIR}/sift1m_drift_attr/results/update_times.csv"
    ${DELETE_SKIP:+--panel-skip "Delete=${DELETE_SKIP}"}
    ${ATTR_SKIP:+--panel-skip "Attribute update=${ATTR_SKIP}"}
)
# Whiskers at the 1st and 99th percentiles with dots further out in both tails (the
# smallest sample, p0.01, p0.1, p99.9, p99.99 and the largest).
plot update_time drift_update_time "${update_time_panels[@]}" --tails 0 0.01 0.1 99.9 99.99 100
if ((${#YOUTUBE_L2_EXPERIMENTS[@]})); then
    # With L2, some methods (EMA, faiss-hnsw) reach the target nowhere, so both figures also draw the
    # points below it, by recall class (--recall-classes).
    # One column of the page (3.3 inches): the nine methods in three rows, the recall classes below them.
    plot panels static_youtube_l2_ip --width 3.3 --legend-rows 3 --aspect "$ASPECT" --recall-classes \
        --panel "YouTube-RGB (L2)=${WORK_DIR}/youtube_rgb1m_static_range/results" \
        --panel "YouTube-RGB (IP)=${WORK_DIR}/youtube_rgb1m_ip_static_range/results"
    # Its L2 panel alone, one column wide, with the legend in one column on the right.
    plot panels static_youtube_l2 --width 3.3 --legend-right --recall-classes \
        --panel "YouTube-RGB (L2)=${WORK_DIR}/youtube_rgb1m_static_range/results"
fi

if ((!dry_run)); then
    echo "Paper figures: $OUT_DIR"
fi
