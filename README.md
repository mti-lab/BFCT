# BFCT

The Bitmap-Filtered Clustering Tree (BFCT) index for filtered approximate nearest neighbor search (in `BFCT/`), and `bfct-bench`, the benchmark suite for reproducing the experiments of the BFCT paper.

Run all commands below from this directory. Each step can be re-run after an interruption or failure: finished work is skipped.

## 1. Setup

Requirements: an x86-64 CPU with AVX2 or AVX-512, Python 3.10+, [uv](https://docs.astral.sh/uv/), git, CMake 3.24+, a C++20 compiler with OpenMP, and a BLAS/LAPACK library (such as OpenBLAS). On Ubuntu 24.04:

```bash
sudo apt install build-essential cmake git curl libopenblas-dev
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Next, install the Python environment, fetch and patch the baseline methods at pinned commits, build all runners into `runners/build/`, and create `paths.yaml`:

```bash
./setup.sh
```

This takes several minutes. The settings at the top of `setup.sh` configure the methods, build directory and BLAS library.

## 2. Prepare the datasets

First, download and extract the datasets manually by following [datasets/README.md](datasets/README.md) (SIFT10K alone is enough for the smoke test in Step 3).

Then prepare the downloaded datasets for the benchmark pipeline (converting file formats, verifying SHA-256 checksums, and registering their paths in `paths.yaml`) by running the following command:

```bash
datasets/prepare.sh
```

By default, this reads datasets from `data/` in the repository root; pass `DATA_DIR=/path/to/data` to use another directory. Datasets that have not been downloaded yet are skipped, so you can re-run this command as you add more datasets.

## 3. Run the smoke test

Verify the full pipeline (all methods on static and drift workloads, plus paper-layout figures) on SIFT10K:

```bash
reproduce/smoke.sh
```

This finishes in a few minutes and writes figures to `work/smoke_figures/`. Its numbers are only a sanity check and are not used in the paper.

## 4. Run the paper's experiments

Run all 13 main experiments and 4 studies:

```bash
reproduce/run_all.sh
```

This takes about 3 to 4 days on the paper's machine (16 vCPUs, 128 GB RAM).

**Without YouTube-RGB:** YouTube-RGB requires a YouTube Data API key and days of fetching, and because videos that are deleted or made private can no longer be retrieved via the API, it cannot be rebuilt identically to the paper's snapshot. You may skip it for now and run all other experiments and studies with:

```bash
SKIP_YOUTUBE=1 reproduce/run_all.sh
```

## 5. Generate the figures

Draw all figures and their plotted CSVs into `work/paper_figures/`:

```bash
reproduce/plot_all.sh
```

If you skipped YouTube-RGB in Step 4, pass `SKIP_YOUTUBE=1` here as well:

```bash
SKIP_YOUTUBE=1 reproduce/plot_all.sh
```

## Running a single experiment

To run or inspect an individual experiment instead of the full suite:

```bash
uv run bfct-bench run experiments/sift1m_static_range.yaml
uv run bfct-bench status experiments/sift1m_static_range.yaml
uv run bfct-bench run experiments/sift1m_static_range.yaml --methods BFCT --rerun
```

Results and figures are written to `work/<experiment>/`. Drift experiments (such as `experiments/sift1m_drift_attr.yaml`) reuse the search parameters tuned by `experiments/sift1m_static_range.yaml`, so run that static experiment first.

## Documentation

- [BFCT](BFCT/README.md): the BFCT implementation and C++ build instructions
- [Datasets](datasets/README.md): dataset download, preparation and SHA-256 verification
- [Reproducing the paper](reproduce/README.md): figure-to-experiment mapping, machine requirements and `SKIP_YOUTUBE=1` details
- [Experiments, tuning and metrics](docs/benchmark.md): YAML format, CLI commands, tuning protocol and metrics
- [Compared methods](docs/methods.md): supported features, patches and per-method notes
- [Studies](studies/README.md): BFCT ablations and the HNSW L2/IP analysis

## License

MIT ([LICENSE](LICENSE)). `BFCT/faiss/` is a fork of faiss, whose files keep their copyright notices and [license](BFCT/faiss/LICENSE). The compared methods are not distributed here: `setup.sh` fetches them from their authors' repositories, under the [licenses listed for each method](docs/methods.md).
