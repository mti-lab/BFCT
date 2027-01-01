# Reproducing the paper

The scripts of this directory run every experiment of the paper and draw its figures. The [README](../README.md) gives the step-by-step order of the commands; this page says what to expect from them, and which experiment gives which figure.

| Script | What it does |
|---|---|
| `smoke.sh` | Every method on the static and the three drift experiments of SIFT10K, with figures in `<work>/smoke_figures/`. Its numbers mean nothing for the paper |
| `run_all.sh` | The 13 experiments (`run_experiments.sh`), then the four [studies](../studies/README.md) |
| `plot_all.sh` | The figures of the experiments (`plot_figures.sh`), then those of the ablation studies (`plot_ablation_figures.sh`), into `<work>/paper_figures/` |

- The scripts read the machine paths from `paths.yaml`; `PATHS` gives another file. The comment at the top of each script lists its options.
- `run_all.sh` goes on after a failure and names what failed at the end. Run it again to resume.
- A method that ran out of memory or returned invalid results counts as finished. `run_all.sh` names it at the end, with the command that runs it again, and exits with 1.
- A method that exceeded a time limit also counts as finished, and this is a result, not a failure: `run_all.sh` names it at the end without exiting with 1, and the figures leave it out. DIGRA, which builds on one thread, is expected to exceed the build limit of 10 hours on SIFT10M.
- iRangeGraph supports no updates and DIGRA no attribute update, so `smoke.sh` reports iRangeGraph as `unsupported` on the drift experiments and DIGRA on the attribute drift. This is expected.
- The drift experiments use the search parameters tuned in `sift1m_static_range`. If a method fails there, rerun it, then the drift experiments.
- `plot_all.sh` stops when an experiment is not finished or its YAML has changed since. To draw from results copied from another machine, set `WORK_DIR` and `CHECK_STALE=0`.

## Machine and time

The paper's results were measured on an AWS `r8i.4xlarge` instance: Intel Xeon 6975P-C, 16 vCPUs, 128 GB of memory. `run_all.sh` takes about 3 to 4 days on it. QPS and build times on another machine differ.

- **CPU**: x86-64 with AVX2 or AVX-512. AVX-512 is recommended, as the paper's machine has it ([use per method](../docs/methods.md#simd)). The builds use 16 threads (`build_threads` in the YAMLs), except DIGRA, which uses one; the searches use one.
- **Memory**: up to 61 GiB for one runner (EMA on SIFT10M, multipredicate) and 46 GiB for iRangeGraph on SIFT10M; every other one stays below 18 GiB. More memory shortens the tuning, which runs several runners at once.
- **Disk**: about 19 GB for the datasets with their downloads, 6 GB more to fetch YouTube-RGB, and about 230 GiB for the indexes of the 13 experiments.
- **Time**: the builds dominate. The longest are DIGRA on arXiv and YouTube-RGB (about 7 hours each), iRangeGraph on SIFT10M (6 hours) and ACORN on SIFT10M (2.5 hours); BFCT builds in at most 25 seconds. A build longer than 10 hours is stopped, which is expected for DIGRA on SIFT10M and adds up to 10 hours.

## Without YouTube-RGB

YouTube-RGB needs a YouTube Data API key and days of fetching, and a dataset built at another time holds other videos than the paper's ([datasets](../datasets/README.md#youtube-rgb)). `SKIP_YOUTUBE=1` leaves it out:

```bash
SKIP_YOUTUBE=1 reproduce/run_all.sh
SKIP_YOUTUBE=1 reproduce/plot_all.sh
```

| | Left out |
|---|---|
| Experiments | the four `youtube_rgb1m_*` |
| Studies | `hnsw_l2_ip`; the YouTube-RGB experiments of `leaf_scan` and `ip_design` |
| Figures | `static_youtube_l2_ip`, `static_youtube_l2`, `ablation_leaf_scan`; the YouTube-RGB panel of the static figures and of `ablation_ip_design` |

## Figures and experiments

| Figure (`<work>/paper_figures/`) | Content | Experiments (`experiments/`) |
|---|---|---|
| `static_range` | QPS against selectivity, one range predicate | `sift1m_static_range`, `sift10m_static_range`, `youtube_rgb1m_ip_static_range`, `arxiv2m_ip_static_range` |
| `static_multipredicate` | QPS against selectivity, a label and a range predicate | `sift1m_static_multipredicate`, `sift10m_static_multipredicate`, `youtube_rgb1m_ip_static_multipredicate`, `arxiv2m_ip_static_multipredicate` |
| `static_range_index` | build time and index size | the four range experiments |
| `static_range_memory` | search and peak memory | the four range experiments |
| `static_youtube_l2_ip` | QPS on YouTube-RGB with L2 and with the inner product | `youtube_rgb1m_static_range`, `youtube_rgb1m_ip_static_range` |
| `static_youtube_l2` | the L2 panel of `static_youtube_l2_ip` alone | `youtube_rgb1m_static_range` |
| `drift_vector_insert_recall`, `_qps` | recall and QPS per stage of insertions | `sift1m_drift_vector_insert` |
| `drift_vector_delete_recall`, `_qps` | the same for deletions | `sift1m_drift_vector_delete` |
| `drift_attr_recall`, `_qps` | the same for attribute updates | `sift1m_drift_attr` |
| `drift_sel_1pct_recall`, `_qps` | the three kinds of updates at a selectivity of 1% | the three drift experiments |
| `drift_update_time` | time per insertion, deletion and attribute update. The dots outside a box are the minimum, the 0.01th, 0.1th, 99.9th and 99.99th percentiles and the maximum | the three drift experiments |
| `ablation_stopping_rule` | QPS of BFCT's stopping rules | the study [stopping_rule](../studies/stopping_rule/README.md) |
| `ablation_ip_design` | QPS of BFCT's inner-product tree and score | the study [ip_design](../studies/ip_design/README.md) |
| `ablation_leaf_scan` | QPS of BFCT's leaf scans on YouTube-RGB | the study [leaf_scan](../studies/leaf_scan/README.md) |

Each figure is a `.pdf` and a `.png`, with the plotted values in a CSV next to it. How to read the points is in [figures](../docs/benchmark.md#figures).
The study [hnsw_l2_ip](../studies/hnsw_l2_ip/README.md) draws its own figures when it runs.
`youtube_rgb1m_static_multipredicate` appears in no figure.
