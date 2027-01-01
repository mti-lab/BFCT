# Experiments, tuning and metrics

How to write and run an experiment, how the search parameter of each method is chosen, and what the results measure.
Details that this page leaves out are in the docstrings of [`src/bfct_bench/`](../src/bfct_bench): the problem directory format in `problem.py`, the generator in `generate.py`, the output files in `pipeline.py`. The contract of the runners is at the top of [`runner.h`](../runners/common/include/bfct_bench/runner.h).

## Commands

```bash
uv run bfct-bench run      experiments/sift1m_static_range.yaml   # generate the problem, tune, run, evaluate, plot
uv run bfct-bench status   experiments/sift1m_static_range.yaml   # the state of every method
uv run bfct-bench report   experiments/sift1m_static_range.yaml   # evaluate the runs again and redraw the figures
uv run bfct-bench generate experiments/sift1m_static_range.yaml   # the problem only
```

`run` skips finished methods and resumes a stopped one from its last finished run.

- `run --methods BFCT` runs only the methods named; `--methods BFCT --rerun` moves their outputs to `trash/` and runs them again. The index stays in the cache, with the build time recorded when it was built.
- A method is *stale* when its definition, the runner executable, the problem or the experiment it was tuned on has changed since it ran. `run` refuses a stale method until it is given `--rerun`, and `report` leaves it out. `report --include-stale` shows stale methods of the same problem in `reports/include_stale/`, for inspection only.
- `timeout`, `unsupported`, `failed` and `invalid` are results, not errors: the method counts as finished, is not drawn, and is listed in `results/failures.csv`. Run it again with `--rerun`. The exception is a tuning run after the first that ends `unsupported` or `failed`: it is an error, written to the method's `error.txt`, and the next `run` resumes the method.
- Production runs go one at a time. Run nothing else on the machine while they measure QPS.

## Machine paths

`setup.sh` creates `paths.yaml` from [`paths.example.yaml`](../paths.example.yaml), which documents its keys: the cache, the work directory, the runners and the dataset files. `datasets/prepare.sh` fills in the datasets.
**Keep the cache and the work directory on one file system.** The tuning hard-links the problem's files into its subsets; across file systems it copies them, gigabytes on the large datasets.

An experiment writes to `<work>/<experiment>/`: `results/results.csv` (one row per search), `results/update_times.csv`, `results/selection.json` (the chosen values), `results/failures.csv` and `figures/`.

## Experiment YAML

A static experiment:

```yaml
problem:
  seed: 42
  dataset: {name: sift1m, metric: l2}      # a name in paths.yaml; l2 or ip
  queries: 2000                            # the first rows of the query file (default: all)
  top_k: 10
  attributes:
    - {name: num, kind: numeric, dtype: int32, distribution: uniform, min: 0, max: 99999}
  predicates:                              # combined with "and"
    - {id: A, attribute: num}
  selectivities: [0.001, 0.01, 0.1, 1.0]   # one workload each

tuning: {target: 0.95, metric: recall_tie, step: 10}
timeout: {build_hours: 10, update_hours: 2}   # the defaults; searches have no limit

methods:
  hnswlib:                                 # a free name, used in the results and figures
    runner: hnswlib                        # runners/<runner>/
    build: {M: 40, ef_construction: 400, build_threads: 16}
    search: {}                             # the fixed search parameters
    param: ef_search                       # the tuned one, an integer in [min, max]
    min: 10
    max: 1000
```

A dynamic experiment has no `tuning`. It takes the values chosen in the static experiment `tuned_on`, whose methods must be defined identically:

```yaml
problem:
  # ... as above, and:
  dynamic: {operation: insert, steps: 5, final_ratio: 0.5, query_mode: full}   # insert, delete or update_attr
tuned_on: sift1m_static_range.yaml
plot: {skip_update_time: [ACORN]}          # methods left out of the update-time figures only
methods:
  BFCT: {..., update: [{execution: single}, {execution: batch}]}   # one run per setting (default: single)
```

- Attributes are drawn from a distribution (`uniform`, `normal`, `frequency_groups`, `zipf`) or, with `distribution: file`, read from the dataset's attribute directory. The same YAML, seed and dataset files always give the same problem.
- A runner fails on a parameter it does not know. `<runner> --version` prints what a runner supports and how it was built, and `parse_build` and `parse_search` in its source list its parameters.
- The keys and their defaults are checked in `config.py` and `generate.py`.

### Conditions

Each query has a condition of its own, drawn at the workload's target selectivity `s` (the fraction of the vectors that match).

- **One range predicate**: an interval that holds about `s` of the vectors, at a uniformly drawn position in the attribute's sorted order.
- **A label and a range predicate** (`condition_generation: {label_mode: single}`, the multipredicate experiments on synthetic attributes): the label is drawn first, among those of the smallest frequency of at least `sqrt(s)`. The interval is then drawn among the vectors that hold the label, so that the whole condition matches about `s` of all vectors. Both predicates thus filter at every selectivity, whatever the correlation of the attributes.
- `label_mode: multiple` (with `match: any`) names a set of labels and matches the vectors that hold any of them. The set is drawn so that its union has about that frequency. The multipredicate experiments on YouTube-RGB and arXiv use it, whose single labels are too rare.

A draw is accepted when its realized selectivity is within 0.05 and within 50% of the target; otherwise it is repeated.

### Dynamic problems

After the build, stage 0 searches every workload. Each of the `steps` stages then applies an equal part of the updates and searches again.

- `insert` builds the index from a random part of the vectors and adds the rest; `delete` and `update_attr` pick random targets. `final_ratio` is the fraction of the vectors inserted, deleted or updated in the end.
- With `query_mode: full`, every stage searches the same queries, so that a change between stages comes from the updates.
- `single` applies one item per call, and `batch` one call per stage. The SIFT1M experiments measure `batch` only where a method's algorithm differs: BFCT and EMA on attribute updates, EMA on deletions, and ACORN on insertions (`batch` only).

## Tuning

The paper compares methods at **one search parameter value per method and problem: the smallest value, in steps of `step`, whose `recall_tie` reaches the target (0.95) at every selectivity that the method can serve.** So the QPS at a selectivity is that of the value that the hardest selectivity needs.

- The tuning evaluates the very queries of the production run. Every runner searches on one thread and returns the same IDs whatever runs beside it, so the production run at the chosen value gives the recall the tuning measured.
- **A selectivity that misses the target at `max` is excluded from the choice**, so that it does not push the value of the others up to `max`. It is still measured at the chosen value and drawn by its recall. Only when every selectivity misses the target is `max` used, marked `capped`.
- The recall is assumed to grow with the parameter.
- The tuning runs go in parallel within a memory budget (`run --memory-budget <GB>`, default 80% of the available memory); only the production run measures QPS. The build always runs alone.
- `p_star` in `tuning.json` is the threshold of a selectivity only for a *leader* (a selectivity the tuning searched) and an upper bound for the others. `tune.py` describes the search.
- A dynamic experiment measures the value of its `tuned_on` experiment at every stage and never raises it. Its conditions are drawn anew, so the recall can miss the target even at stage 0.

`tuning.remeasure: true` tunes on a sample of the queries instead (`queries`, `seed`) and then measures larger values until one reaches the target on all of them. A dynamic experiment tuned on such an experiment also measures a few larger values; its figures use the smallest one that reaches the target at stage 0, at every stage. No experiment of the paper uses `remeasure`.

## Metrics

For one search over `q` queries, with `k = top_k`:

| Metric | Definition |
|---|---|
| `recall` | The mean over the queries of `\|P ∩ G\| / \|G\|`, for the returned IDs `P` and the ground truth IDs `G`. A query that nothing matches counts 1 if nothing was returned |
| `recall_tie` | The same, but a returned vector at the distance of the farthest ground truth entry also counts. With `C` the entries of `G` strictly closer than that distance and `E` every matching vector at it: `(\|P ∩ C\| + min(k - \|C\|, \|P ∩ E\|)) / \|G\|`. The tuning and the figures use it |
| `qps` | `q` divided by the sum of the query latencies, on one thread |
| `p95_ms` | The 95th percentile of the latencies |
| `search_only_qps` | QPS without the evaluation of the condition, where a runner measures the two apart (Curator on its bitmap path). The figures draw it as "Oracle" |
| `selectivity_checkpoint` | The mean fraction of the live vectors that match, at that stage |

The ground truth is exact: a brute-force search over the vectors that match and are live at that point. Distances are computed in integers for `uint8` vectors and in `float64` for `float32` vectors.
A run that returns a deleted or non-matching ID is `invalid` as a whole.

### What the times cover

- **Query latency**: from the parsed condition to the ordered IDs, that is, converting the condition into the method's terms, evaluating it and searching. There is no warm-up.
- **Build time**: every step of the method, attributes included, but not reading the files. For a cached index it is the time recorded at the build, and it is empty when another machine built the index. Builds use `build_threads` threads.
- **Update time**: per item (`single`), or per call divided by its items (`batch`), on one thread. The two are different statistics and are not pooled. It includes the upkeep of the attributes, both in the method's own structures and in the store that the benchmark keeps for the [graph methods](methods.md#attributes-of-the-graph-methods). Only rebuilding the index of the benchmark's shared condition evaluator (Curator's search for an arbitrary set of IDs, and `filter: bitmap`) is not included; `condition_index_seconds` in `update_times.csv` gives it. The figures leave out the methods for which an update only changes the benchmark's own data (`plot.skip_update_time`).

### Sizes and memory

| Column | Content |
|---|---|
| `index_size_bytes` | The method's own index, without the base vectors |
| `aux_size_bytes` | What the benchmark adds so that the method can evaluate conditions; not part of `index_size_bytes` |
| `search_rss_bytes` | The peak memory during the searches of a static problem. Compare the memory of methods with this |
| `peak_rss_bytes` | The peak of the whole run: the build or the load of a cached index, the searches and the updates. A run that built the index also counts what only the build needed |

## Figures

In the QPS figures, a point is drawn by its `recall_tie`: a filled marker at or above the target, a hollow one from 0.9, and nothing below 0.9. The plus (iRangeGraph) and the cross (DIGRA) are drawn larger than the other markers, filled ones without an edge and hollow ones with a thinner edge, because the usual edge would blur the shape of their thin arms. The hollow triangles (ACORN, EMA) also have a thinner edge, at the same outer size, because the usual edge would leave little white inside. A line is solid next to a filled point and dotted next to a hollow one. The recall figures of the dynamic experiments draw every point filled, whatever its recall.
The paper's QPS figures draw only the points at or above the target, which their y label states (`QPS@Recall≥0.95`). The exceptions are `static_youtube_l2_ip` and `static_youtube_l2`, drawn as above, because with L2 some methods hardly reach the target.
In the paper's QPS figures that draw only those points (except the ablations), a method that reaches the target nowhere in a panel is missing from that panel although the legend lists it, and the script warns, naming the panel and the method. A panel where no method reaches the target is an error. In the ablation figures, a line that reaches the target nowhere in a panel is an error too, except in `ablation_leaf_scan`, which leaves it out and names it in the panel.
In the update-time figures, a box spans the quartiles of the `single` samples with whiskers at the 1st and 99th percentiles, and a diamond is one `batch` call.
The `*_points.csv` and `*_costs.csv` next to a figure list its values, including the points not drawn for their recall. For the update times, `*_update_time.csv` (`*_stats.csv` for the paper's figure) lists the statistics of each box and the `batch` points; the samples are in `results/update_times.csv`.

## Index cache

Built indexes are kept in `<cache>/indexes/` and shared by all runs with the same input, build parameters, runner revision, compiler, flags, CPU features and BLAS.
**After a change to a runner or to BFCT that can alter the index, bump the runner's revision in [`IndexVersion.cmake`](../runners/cmake/IndexVersion.cmake);** nothing detects such a change by itself. With several build threads, the graph methods build a different graph each time, and all runs share the cached one.
