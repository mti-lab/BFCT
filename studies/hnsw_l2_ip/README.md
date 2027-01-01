# HNSW with L2 and with the inner product

Why does a graph method lose so much more on YouTube-RGB with L2 than with the inner product (IP)? In the experiments, hnswlib needs `ef_search` 400 with L2 and 60 with IP to reach recall 0.95, and with L2 some selectivities do not reach it even at 1000.
The vectors of YouTube-RGB have norms from 3 to 46, and the norm enters the two metrics in opposite ways. The study measures, for hnswlib with one range predicate:

1. **the ground truth**: which norms it has among the matching vectors;
2. **the graphs**: the degrees in layer 0, by norm, and the points that a search cannot reach;
3. **the recall ceiling**: the share of the ground truth that a layer-0 search can reach at all, whatever its `ef`;
4. **the searches**: the recall against the number of distance computations, which does not depend on the machine.

## Run

```bash
studies/hnsw_l2_ip/run.sh                    # options are passed to measure.py
studies/hnsw_l2_ip/run.sh --plot-only        # draw the figures of finished tables
```

It takes about two hours on 16 threads: 20 minutes to build and 25 minutes to search each graph, and 20 minutes for the ground truth.
It is not a pipeline experiment, since the runners report neither the graph nor the distance computations: `measure.py` compiles `probe.cpp`, which builds the graphs as the hnswlib runner does, and runs it on the problems of `youtube_rgb1m_static_range` and `youtube_rgb1m_ip_static_range`.

- With 16 threads the links differ from build to build, so the graphs are not those of the experiments. `production.csv` compares the two at the `ef_search` of the experiments, when their results are in `<work>`.
- The searches use a sample of 500 queries (`--queries`), and the ground truth and the graphs all 2000. The figures compare the recall with the ceiling of the same 500 queries.
- A finished step is skipped. Delete `graphs/<metric>/index.hnswlib` to build a graph again, and `search/` to search again with other options.
- A layer-0 search starts at a point of a higher level, so the ceiling counts what can be reached from any such point. The condition does not matter for it: hnswlib walks through points that do not match.

## Outputs

`<work>/ablation/hnsw_l2_ip/analysis/` holds the tables, whose columns `measure.py` defines, and `paper/` the figures:

| Figure | Content |
|---|---|
| `hnsw_l2_ip_gt_norm` | The norm percentile of the ground truth among the matching vectors, against the selectivity (median and interquartile range) |
| `hnsw_l2_ip_outdegree` | The share of the points with at least a given out-degree in layer 0 |
| `hnsw_l2_ip_indegree` | The mean in-degree in layer 0 per norm decile |
| `hnsw_l2_ip_ceiling` | The recall ceiling (solid) and the recall at the largest `ef` (dashed), against the selectivity |
| `hnsw_l2_ip_norms` | The norm distribution of the base vectors |
| `hnsw_l2_ip_search` | The recall against the distance computations, at four selectivities, with the ceiling (dashed) |
