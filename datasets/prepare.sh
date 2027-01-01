#!/usr/bin/env bash
# Prepare the downloaded datasets: convert them where needed, check their
# SHA-256 and set them in paths.yaml.
#
# Usage (after setup.sh, from any directory):
#   datasets/prepare.sh                  # every dataset that has been downloaded
#   datasets/prepare.sh sift1m arxiv2m   # these only; one that is not downloaded is an error
#   DATA_DIR=/mnt/data datasets/prepare.sh
#   datasets/prepare.sh --help
#
# The script downloads nothing. Download and extract the datasets first, into
# the directories that datasets/README.md uses under DATA_DIR:
#
#   dataset        downloaded                      converted into
#   sift10k        siftsmall/                      (used as it is)
#   sift1m         sift/                           (used as it is)
#   sift10m        bigann/                         sift10m/
#   youtube_rgb1m  youtube_rgb/work/ (fetch step)  youtube_rgb1m/
#   arxiv2m        arxiv/                          arxiv/2m/
#
# Run it again at any time: a converted dataset is not converted again, and the
# SHA-256 of an unchanged vector file is remembered. A dataset that fails does
# not stop the others; the exit code is 1 if any failed or none is ready.
#
# Environment variables (relative paths start from the current directory):
#   DATA_DIR  Directory that holds every dataset; default: data/ in the repository root.
#   PATHS     Machine paths to edit; default: paths.yaml in the repository root.
set -euo pipefail

readonly ALL_DATASETS=(sift10k sift1m sift10m youtube_rgb1m arxiv2m)
datasets=()
for arg in "$@"; do
    case "$arg" in
        --help|-h)
            echo "Usage: $0 [dataset ...]"
            echo "Datasets: ${ALL_DATASETS[*]} (default: every downloaded one)."
            echo "Environment: DATA_DIR, PATHS."
            exit 0
            ;;
        sift10k|sift1m|sift10m|youtube_rgb1m|arxiv2m) datasets+=("$arg") ;;
        *) echo "Unknown argument: $arg (datasets: ${ALL_DATASETS[*]})" >&2; exit 2 ;;
    esac
done
named=${#datasets[@]}
((named)) || datasets=("${ALL_DATASETS[@]}")

DATASETS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(dirname -- "$DATASETS_DIR")"
PYTHON="${BENCH_DIR}/.venv/bin/python"
PATHS="${PATHS:-${BENCH_DIR}/paths.yaml}"
DATA_DIR="${DATA_DIR:-${BENCH_DIR}/data}"
[[ -x "$PYTHON" && -f "$PATHS" ]] || {
    echo "Missing $PYTHON or $PATHS (run setup.sh first)." >&2
    exit 1
}
[[ -d "$DATA_DIR" ]] || {
    echo "No directory $DATA_DIR: download the datasets first (datasets/README.md), or set DATA_DIR." >&2
    exit 1
}
DATA_DIR="$(cd -- "$DATA_DIR" && pwd)"

# Whether every file given, relative to DATA_DIR, exists.
have() {
    local file
    for file in "$@"; do
        [[ -e "${DATA_DIR}/${file}" ]] || return 1
    done
}

# Return codes of convert.
readonly NOT_DOWNLOADED=3

# Convert the dataset $1 unless that is done. The conversion scripts publish
# their outputs only when complete, so an output that exists is a finished one.
convert() {
    case "$1" in
        sift10k) have siftsmall/siftsmall_base.fvecs siftsmall/siftsmall_query.fvecs || return "$NOT_DOWNLOADED" ;;
        sift1m) have sift/sift_base.fvecs sift/sift_query.fvecs || return "$NOT_DOWNLOADED" ;;
        sift10m)
            have sift10m/sift10m_base.bvecs sift10m/sift10m_query.bvecs && return 0
            have bigann/base.1B.u8bin bigann/query.public.10K.u8bin || return "$NOT_DOWNLOADED"
            echo "sift10m: converting"
            "$PYTHON" "${DATASETS_DIR}/prepare_sift10m.py" --source-dir "${DATA_DIR}/bigann" \
                --output-dir "${DATA_DIR}/sift10m" || return 1
            ;;
        youtube_rgb1m)
            have youtube_rgb1m && return 0
            # Written at the end of the fetch, which takes days: the caches exist long before.
            have youtube_rgb/work/fetched.json || {
                ! have youtube_rgb/work/cache || echo "youtube_rgb1m: the fetch step has not finished;" \
                    "run it again until it ends without an error (datasets/README.md)"
                return "$NOT_DOWNLOADED"
            }
            echo "youtube_rgb1m: building from the fetched files"
            "$PYTHON" "${DATASETS_DIR}/prepare_youtube_rgb.py" build --work "${DATA_DIR}/youtube_rgb/work" \
                --out "${DATA_DIR}/youtube_rgb1m" || return 1
            ;;
        arxiv2m)
            have arxiv/vectors.npy || return "$NOT_DOWNLOADED"
            have arxiv/2m && return 0
            have arxiv/payloads.jsonl arxiv/tests.jsonl || return "$NOT_DOWNLOADED"
            echo "arxiv2m: writing the query file and the attributes"
            "$PYTHON" "${DATASETS_DIR}/prepare_arxiv.py" --dataset "${DATA_DIR}/arxiv" \
                --out "${DATA_DIR}/arxiv/2m" || return 1
            ;;
    esac
}

ready=()
missing=()
failed=()
for dataset in "${datasets[@]}"; do
    rc=0
    convert "$dataset" || rc=$?
    if ((rc == NOT_DOWNLOADED)); then
        missing+=("$dataset")
    elif ((rc == 0)) && "$PYTHON" "${DATASETS_DIR}/register_dataset.py" "$dataset" \
        --data-dir "$DATA_DIR" --paths "$PATHS"; then
        ready+=("$dataset")
    else
        failed+=("$dataset")
    fi
done

echo
echo "Ready: ${ready[*]:-none}"
((${#missing[@]} == 0)) || echo "Not downloaded in ${DATA_DIR} (datasets/README.md): ${missing[*]}"
((${#failed[@]} == 0)) || echo "Failed (see the errors above): ${failed[*]}" >&2
((${#failed[@]} == 0 && ${#ready[@]} > 0)) || exit 1
((named == 0 || ${#missing[@]} == 0)) || exit 1
