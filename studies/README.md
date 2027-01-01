# Studies

A study is one experiment of the paper beyond the comparison of methods. Each directory holds its experiments (`*.yaml`), `run.sh`, which runs them and draws the figure, and `plot.py`.

| Study | Question |
|---|---|
| [stopping_rule](stopping_rule/README.md) | What does each part of BFCT's stopping rule add? |
| [leaf_scan](leaf_scan/README.md) | What do the 8-bit codes, the early rejection and the rotation of BFCT's leaf scan add, in low and high dimensions? |
| [ip_design](ip_design/README.md) | What do the tree and the node score that BFCT uses for the inner product add? |
| [hnsw_l2_ip](hnsw_l2_ip/README.md) | Why do graph methods lose more on YouTube-RGB with L2 than with the inner product? |

[`reproduce/run_all.sh`](../reproduce/README.md) runs all of them. To run one:

```bash
studies/stopping_rule/run.sh                      # options are passed to bfct-bench run
studies/stopping_rule/run.sh --methods patience --rerun
studies/stopping_rule/run.sh --plot-only          # draw the figures of finished results
```

- **Outputs** go to `<work>/ablation/<study>/`: a directory per experiment, and `paper/` with the figures and `<study>_points.csv`, which holds every plotted value and BFCT's search counters.
- The experiments are ordinary ones, run with the `paths.yaml` that `run.sh` writes there. Give it to `bfct-bench` to look at one: `uv run bfct-bench status studies/stopping_rule/sift1m_stopping_rule.yaml --paths work/ablation/stopping_rule/paths.yaml`.
- The three ablations use the problems, the tuning and the BFCT parameters of the `*_static_range` experiments of the same datasets, and share their ground truth. Every variant is tuned on its own to `recall_tie` 0.95 ([tuning](../docs/benchmark.md#tuning)). `plot.py` stops if the variants differ in anything but what the study compares.
- QPS varies by several percent between runs of the same index and value. Read a difference within about 5% as none, and check it against the counters, which do not vary. `data_dists_count` counts the distances computed in the leaves, without the reranking.
