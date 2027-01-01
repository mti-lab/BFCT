# Datasets

None of the five datasets is distributed with this repository. Download the raw files into `data/` in the repository root (Step 1), then run `datasets/prepare.sh` (Step 2) to prepare them for the benchmark pipeline.

| Name | Dataset | Base × dim | Queries | Metric | Used for |
|---|---|---|---|---|---|
| `sift10k` | SIFT10K (TEXMEX `siftsmall`) | 10,000 × 128 (`float32`) | 100 | L2 | Smoke test only |
| `sift1m` | SIFT1M (TEXMEX `sift`) | 1,000,000 × 128 (`float32`) | 10,000 | L2 | Paper (static, drift, ablations) |
| `sift10m` | SIFT10M (first 10M of BIGANN) | 10,000,000 × 128 (`uint8`) | 10,000 | L2 | Paper (static) |
| `arxiv2m` | arXiv (Qdrant benchmark) | 2,138,591 × 384 (`float32`) | 10,000 | IP | Paper (static, ablations) |
| `youtube_rgb1m` | YouTube-RGB (YouTube-8M + API) | 1,000,000 × 1024 (`float32`) | 10,000 | L2, IP | Paper (static, studies; can be skipped with `SKIP_YOUTUBE=1`) |

## 1. Download

The commands below place every dataset under `DATA_DIR`. Set it first, from the repository root (and again in every new shell):

```bash
export DATA_DIR="$PWD/data"
```

`data/` is ignored by git and is the default of Step 2. To keep the datasets elsewhere, such as on a larger disk, either set `DATA_DIR` to the absolute path of that directory in both steps, or make `data` a symbolic link to it (`ln -s /path/to/data data`).

### SIFT10K and SIFT1M

`siftsmall` and `sift` from the [TEXMEX corpus](http://corpus-texmex.irisa.fr/) (H. Jégou, M. Douze and C. Schmid, IEEE TPAMI 2011). Only the base and query `.fvecs` files are used. If you only want to run the smoke test, `siftsmall.tar.gz` alone is enough.

```bash
(
  mkdir -p "$DATA_DIR" && cd "$DATA_DIR" &&
  curl -fLO ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz &&
  curl -fLO ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz &&
  tar xzf siftsmall.tar.gz &&
  tar xzf sift.tar.gz
)
```

### SIFT10M

The first 10,000,000 base vectors and 10,000 public queries of BIGANN (SIFT1B; H. Jégou et al., ICASSP 2011), distributed in `u8bin` format by [Big ANN Benchmarks](https://big-ann-benchmarks.com/neurips21.html) (NeurIPS'21).

The ranged download below fetches only the header and first 10M vectors (~1.3 GB instead of the full 128 GB file); a full `base.1B.u8bin` works as well. Step 2 converts the files to `bvecs` format under `sift10m/`.

```bash
(
  URL=https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann
  mkdir -p "$DATA_DIR/bigann" && cd "$DATA_DIR/bigann" &&
  curl -fL -o query.public.10K.u8bin "$URL/query.public.10K.u8bin" &&
  curl -fL -r 0-1280000007 -o base.1B.u8bin "$URL/base.1B.u8bin"
)
```

### arXiv

Listed as "all-MiniLM-L6-v2 ArXiv titles" in Qdrant's [filtered-search benchmark datasets](https://github.com/qdrant/ann-filtering-benchmark-datasets) (~4 GB archive, ~7 GB extracted). Step 2 extracts the queries and attributes into `arxiv/2m/`.

```bash
(
  mkdir -p "$DATA_DIR/arxiv" && cd "$DATA_DIR/arxiv" &&
  curl -fLO https://storage.googleapis.com/ann-filtered-benchmark/datasets/arxiv.tar.gz &&
  echo "e6d653facbac88ddab28e7f5d315b197  arxiv.tar.gz" | md5sum -c &&
  tar xzf arxiv.tar.gz --no-same-owner
)
```

### YouTube-RGB

This dataset combines the `mean_rgb` vectors of [YouTube-8M](https://research.google.com/youtube8m/) (May 2018 release, CC BY 4.0) with video metadata (such as publish times) fetched from the [YouTube Data API v3](https://developers.google.com/youtube/v3).

**Note on reproducibility and fetch time:** Fetching metadata takes several days under the default daily API quota, and video availability changes over time (deleted or private videos can no longer be retrieved via the API), so a newly fetched dataset cannot match the paper's snapshot identically. You may skip it for now and reproduce all other experiments by passing `SKIP_YOUTUBE=1` to `reproduce/run_all.sh` and `reproduce/plot_all.sh` ([details](../reproduce/README.md#without-youtube-rgb)).

To fetch the dataset, obtain a YouTube Data API v3 key and run the fetch step from the repository root (after `./setup.sh`):

```bash
YOUTUBE_API_KEY=... uv run python datasets/prepare_youtube_rgb.py fetch --work "$DATA_DIR/youtube_rgb/work"
```

When the daily API quota runs out, the script exits with code 3; re-run the same command after the quota resets to resume. Once complete, it writes `youtube_rgb/work/fetched.json`, and Step 2 builds `youtube_rgb1m/` offline from the cache. Pass `--help` to the script for options such as `--mirror` and `--jobs`.

## 2. Prepare and register

After `./setup.sh` has finished, run this from the repository root:

```bash
datasets/prepare.sh
```

This prepares SIFT10M, arXiv and (if fetched) YouTube-RGB in the benchmark's input format, verifies every file's SHA-256 checksum, and updates `paths.yaml`.

- To use a directory other than `data/` (not needed if `DATA_DIR` is still exported from Step 1):
  ```bash
  DATA_DIR=/path/to/data datasets/prepare.sh
  ```
- To prepare only specific datasets:
  ```bash
  datasets/prepare.sh sift1m arxiv2m
  ```
- Datasets not yet downloaded are skipped, and already converted datasets are not converted again.
- If verification reports a wrong or missing file inside a converted directory (`sift10m/`, `arxiv/2m/` or `youtube_rgb1m/`), delete that entire output directory and run `datasets/prepare.sh` again.

## Expected SHA-256 checksums

`datasets/prepare.sh` checks every prepared file against the checksums from the paper's experiments below. For YouTube-RGB, only `youtube_rgb_query.npy` is fixed across fetches (queries do not use the API); `youtube_rgb_base.npy` and its attributes are verified against the build's own manifest, and `prepare.sh` prints a note when the base differs from the paper's snapshot.

| File (under `DATA_DIR`) | SHA-256 |
|---|---|
| `siftsmall/siftsmall_base.fvecs` | `1e90414a3254361aba48a0d58e461f7661fb135dabb3da985290e94de8f60fe0` |
| `siftsmall/siftsmall_query.fvecs` | `095af38bda2741be721447ba97e9286fa918ece946be92a9ae133276eddc1a10` |
| `sift/sift_base.fvecs` | `21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816` |
| `sift/sift_query.fvecs` | `f7fc9be140accdfd64116c2fa2365ecdb69b8f084970c6b0532db5ff79ac8fdc` |
| `sift10m/sift10m_base.bvecs` | `8b2ab2f6a65e5c21c067b7267059cb7a9dfa3212bdc6d0462872d1403497d3ef` |
| `sift10m/sift10m_query.bvecs` | `d3a86cad074451910b072155330c16fe142425daed2d398d79da4335059f663e` |
| `arxiv/vectors.npy` | `08810e787851b00aebd2a295c57a1f20af517ebb9ab5bb8f22b1d3166d9b2308` |
| `arxiv/2m/arxiv_query.npy` | `d694bf323315f60af66951b393746c55507f83c1bac8ba4ce43849d6aa0eebaa` |
| `arxiv/2m/attributes/category.offsets.npy` | `d69f68f8ec3bf6aa1b29dc6b41ea8c120de2d183f785f8ad14e24879192b2fdf` |
| `arxiv/2m/attributes/category.labels.npy` | `b5429c69d79a900a840700365332fcace05b463746c1d97618397cdd77037f85` |
| `arxiv/2m/attributes/archive.offsets.npy` | `1852e22bb16829aeb6347437ff5d97fdab948e39b1fff77f56f1fd3c67baa3c3` |
| `arxiv/2m/attributes/archive.labels.npy` | `1efa8c857797c935bb853ee60b9d41d48054cd56ab18b6bdaf393e86cb6acce9` |
| `arxiv/2m/attributes/submitted_at.npy` | `644bb7dc63dde0939c37d2b3b896c0be1ce11c4f4105eda2ac1f1ac7d6f71cae` |
| `youtube_rgb1m/youtube_rgb_query.npy` | `6648d171adc1373501af7ad9975e597503e7977900736cadb379c870f65e0259` |
| `youtube_rgb1m/youtube_rgb_base.npy` (paper snapshot) | `daf2b86f60e72dd3943e018ccb5b9b509d86db00d71e05f89bc63964bbaa99b5` |
