#!/usr/bin/env bash
# Draw the paper figures of the ablation studies (studies/stopping_rule, studies/ip_design,
# studies/leaf_scan).
#
# Usage (after the studies' run.sh finish):
#   reproduce/plot_ablation_figures.sh                      # Every study.
#   reproduce/plot_ablation_figures.sh leaf_scan ip_design  # These studies only.
#   reproduce/plot_ablation_figures.sh --dry-run [study ...]  # Check inputs and print commands only.
#   reproduce/plot_ablation_figures.sh --help
#
# To use another input workspace or output directory:
#   WORK_DIR=/data/work OUT_DIR=/data/paper_figures reproduce/plot_ablation_figures.sh
#
# Environment variables (relative paths start from the current directory):
#   BENCH_DIR  Benchmark project; default: the parent of this script's directory.
#              Its .venv/bin/python must have bfct-bench installed (setup.sh).
#   PATHS      Machine paths; default: <BENCH_DIR>/paths.yaml.
#              The work entry is resolved relative to this YAML's directory.
#   WORK_DIR   Workspace whose ablation/<study>/ holds the studies' experiment
#              directories and paper/ figures (studies/README.md); overrides work and skips PATHS.
#   OUT_DIR    Output directory; default: <WORK_DIR>/paper_figures.
#   SKIP_YOUTUBE  1 draws without YouTube-RGB: ip_design with its arXiv panel only, and not
#              leaf_scan, whose panels are both YouTube-RGB (naming it is an error).
#
# The input of each figure is the points CSV that the study's plot.py writes
# (<WORK_DIR>/ablation/<study>/paper/<study>_points.csv; the study's run.sh runs
# plot.py), and the recall target recorded in the selection.json of its experiments
# (every experiment of the figure; the script stops when their targets differ).
# bfct_bench.paper.ablation draws them in the layout of the other paper figures,
# one column wide, with plot areas wider than tall (ASPECT). Only the points that reach the
# target are drawn, and the y axis is labelled QPS@Recall>=<target>. A line that reaches the
# target nowhere in a panel stops the script; in the leaf_scan figure it is left out and named
# there (--note-unreached).
# Only the inputs of the studies drawn are checked.
# Writes one PDF and matching PNG per study, plus points CSVs; existing files are overwritten.
# See reproduce/README.md for the figures.
set -euo pipefail

readonly ALL_STUDIES=(stopping_rule ip_design leaf_scan)
dry_run=0
studies=()
for arg in "$@"; do
    case "$arg" in
        --dry-run) dry_run=1 ;;
        --help|-h)
            echo "Usage: $0 [--dry-run] [study ...]"
            echo "Studies: ${ALL_STUDIES[*]} (default: all)."
            echo "Environment: BENCH_DIR, PATHS, WORK_DIR, OUT_DIR, SKIP_YOUTUBE."
            exit 0
            ;;
        stopping_rule|ip_design|leaf_scan) studies+=("$arg") ;;
        *) echo "Unknown argument: $arg (studies: ${ALL_STUDIES[*]})" >&2; exit 2 ;;
    esac
done
skip_youtube=0
[[ "${SKIP_YOUTUBE:-0}" == 0 ]] || skip_youtube=1
if ((skip_youtube)); then
    if [[ " ${studies[*]} " == *" leaf_scan "* ]]; then
        echo "The leaf_scan figure shows YouTube-RGB only: it cannot be drawn with SKIP_YOUTUBE." >&2
        exit 2
    fi
    ((${#studies[@]})) || studies=(stopping_rule ip_design)
fi
((${#studies[@]})) || studies=("${ALL_STUDIES[@]}")
# Whether a study is drawn.
drawn() {
    local study
    for study in "${studies[@]}"; do
        [[ "$study" == "$1" ]] && return 0
    done
    return 1
}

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
if [[ -z "${WORK_DIR:-}" ]]; then
    WORK_DIR="$("$PYTHON" -c '
import sys
from pathlib import Path
from bfct_bench.config import load_paths
print(load_paths(Path(sys.argv[1])).work)
' "$PATHS")"
fi
OUT_DIR="${OUT_DIR:-${WORK_DIR}/paper_figures}"
ABLATION_DIR="${WORK_DIR}/ablation"
# One column of a two-column page (bfct_bench.paper.common.COLUMN_WIDTH).
readonly WIDTH=3.3
# Height over width of the plot area of every panel: wider than tall, to keep the figures low.
readonly ASPECT=0.75

STOPPING_RULE_POINTS="${ABLATION_DIR}/stopping_rule/paper/stopping_rule_points.csv"
# The experiments drawn in the stopping_rule figure: SIFT1M and SIFT10M.
STOPPING_RULE_SELECTIONS=()
for experiment in sift1m_stopping_rule sift10m_stopping_rule; do
    STOPPING_RULE_SELECTIONS+=("${ABLATION_DIR}/stopping_rule/${experiment}/results/selection.json")
done
IP_DESIGN_POINTS="${ABLATION_DIR}/ip_design/paper/ip_design_points.csv"
# Every experiment drawn in the ip_design figure: both datasets' steps and arXiv's L2 reference.
IP_DESIGN_SELECTIONS=()
ip_design_experiments=(arxiv2m_ip_design_{l2,spherical,capped,l2_metric})
ip_design_panels=(--panel "arxiv2m=arXiv (IP)")
if ((!skip_youtube)); then
    ip_design_experiments=(youtube_rgb1m_ip_design_{l2,spherical,capped} "${ip_design_experiments[@]}")
    ip_design_panels=(--panel "youtube_rgb1m=YouTube-RGB (IP)" "${ip_design_panels[@]}")
fi
for experiment in "${ip_design_experiments[@]}"; do
    IP_DESIGN_SELECTIONS+=("${ABLATION_DIR}/ip_design/${experiment}/results/selection.json")
done
LEAF_SCAN_POINTS="${ABLATION_DIR}/leaf_scan/paper/leaf_scan_points.csv"
# The experiments drawn in the leaf_scan figure: YouTube-RGB with L2 and with the inner product.
LEAF_SCAN_SELECTIONS=()
for experiment in youtube_rgb1m_leaf_scan youtube_rgb1m_ip_leaf_scan; do
    LEAF_SCAN_SELECTIONS+=("${ABLATION_DIR}/leaf_scan/${experiment}/results/selection.json")
done

# Check every input of the studies drawn before drawing.
inputs=()
drawn stopping_rule && inputs+=("$STOPPING_RULE_POINTS" "${STOPPING_RULE_SELECTIONS[@]}")
drawn ip_design && inputs+=("$IP_DESIGN_POINTS" "${IP_DESIGN_SELECTIONS[@]}")
drawn leaf_scan && inputs+=("$LEAF_SCAN_POINTS" "${LEAF_SCAN_SELECTIONS[@]}")
missing=0
for file in "${inputs[@]}"; do
    if [[ ! -f "$file" ]]; then
        echo "Missing input: $file" >&2
        missing=1
    fi
done
if ((missing)); then
    echo "Run the studies (studies/<study>/run.sh), which also write their points CSVs, first." >&2
    exit 1
fi

# The recall target recorded with the plotted results, rather than a live config. Given the
# selection.json of every experiment of a figure, it stops when their targets differ, since
# the figure's y label states one target for all of them.
target_of() {
    "$PYTHON" -I -c '
import json
import sys
from pathlib import Path
targets = {path: json.loads(Path(path).read_text(encoding="utf-8"))["target"] for path in sys.argv[1:]}
if len(set(targets.values())) != 1:
    sys.exit("Different recall targets: " + ", ".join(f"{p}: {t}" for p, t in targets.items()))
print(next(iter(targets.values())))
' "$@"
}


plot() {
    local name="$1"
    shift
    local command=("$PYTHON" -m bfct_bench.paper.ablation --out "$OUT_DIR" --name "$name" --width "$WIDTH" --aspect "$ASPECT" "$@")
    if ((dry_run)); then
        printf '%q ' "${command[@]}"
        printf '\n'
    else
        echo "[ablation] ${name}"
        "${command[@]}"
    fi
}

# The legends name the lines A, B, ...; a line that adds a part to another names it: "C: (B) + <part>".
# Each target is assigned on its own line, so that set -e stops the script when target_of fails.
# The stopping rules, in the order the parts are added (studies/stopping_rule/plot.py RULES);
# SIFT1M and SIFT10M (both with L2, named in the panel titles), the four lines in two rows below.
# On SIFT10M, the original rule (ef) does not reach the target from a selectivity of 1%, so
# its line ends before it.
if drawn stopping_rule; then
    STOPPING_RULE_TARGET="$(target_of "${STOPPING_RULE_SELECTIONS[@]}")"
    plot ablation_stopping_rule --points "$STOPPING_RULE_POINTS" --target "$STOPPING_RULE_TARGET" \
        --legend-rows 2 --series-column rule \
        --series "ef_search=A: ef" \
        --series "patience=B: patience" \
        --series "stop_gamma=C: (B) + distance cap" \
        --series "row_weight=D: (C) + weighted patience" \
        --panel-column dataset \
        --panel "sift1m=SIFT1M (L2)" \
        --panel "sift10m=SIFT10M (L2)"
fi
# The steps of the inner-product design (studies/ip_design/plot.py STAGES) and arXiv's L2
# reference; YouTube-RGB and arXiv (both with the inner product, named in the panel titles; the
# reference line alone is solved as L2), the legend below in three rows:
# the steps in two by two (A and B, C and D), and the reference under D (--reference-below).
if drawn ip_design; then
    IP_DESIGN_TARGET="$(target_of "${IP_DESIGN_SELECTIONS[@]}")"
    plot ablation_ip_design --points "$IP_DESIGN_POINTS" --target "$IP_DESIGN_TARGET" \
        --legend-rows 3 --reference-below --series-column stage \
        --series "l2+centroid=A: L2 k-means tree" \
        --series "spherical+centroid=B: spherical k-means tree" \
        --series "spherical+spread=C: (B) + spread term" \
        --series "capped+spread=D: (C) + log-norm partitioning" \
        --reference "l2_metric=Solved as L2 (reference)" \
        --panel-column dataset "${ip_design_panels[@]}"
fi
# The leaf scans, in the order the parts are added (studies/leaf_scan/plot.py VARIANTS);
# YouTube-RGB with L2 and with the inner product (SIFT1M is left out), the four lines in two
# rows below. With L2 the rejection without a rotation stays below the target at the cap of
# its patience, so --note-unreached leaves it out of that panel and names it there.
if drawn leaf_scan; then
    LEAF_SCAN_TARGET="$(target_of "${LEAF_SCAN_SELECTIONS[@]}")"
    plot ablation_leaf_scan --points "$LEAF_SCAN_POINTS" --target "$LEAF_SCAN_TARGET" \
        --legend-rows 2 --series-column variant --note-unreached \
        --series "float32=A: float32 vectors" \
        --series "sq8=B: SQ8 vectors & reranking" \
        --series "partial=C: (B) + early rejection" \
        --series "rotation=D: (C) + rotation" \
        --where dataset=youtube_rgb1m --panel-column metric \
        --panel "l2=YouTube-RGB (L2)" \
        --panel "ip=YouTube-RGB (IP)"
fi

if ((!dry_run)); then
    echo "Ablation figures: $OUT_DIR"
fi
