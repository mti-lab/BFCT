# Compared methods

What each method can run, how its runner uses it, and what this project changes in its sources.
The runners are in [`runners/`](../runners); the comment at the top of each `<runner>_runner.cpp` describes it in more detail.

## Support

| Runner | Method | Conditions | Metric | Updates |
|---|---|---|---|---|
| `bfct` | BFCT | any, up to 16 terms in disjunctive normal form | L2, IP | insert, delete, attribute |
| `hnswlib` | HNSW (hnswlib) | any | L2, IP | insert, delete, attribute |
| `faiss` | HNSW (faiss), `faiss-hnsw` in the results | any | L2, IP | insert, delete, attribute |
| `acorn` | ACORN | any | L2, IP | insert, delete, attribute |
| `curator` | Curator | any | L2 | insert, delete, attribute |
| `ema` | EMA | any, up to 16 terms; numeric attributes must be `int32` | L2, IP | insert, delete, attribute |
| `digra` | DIGRA | one range predicate on an `int32` attribute | L2, IP | insert, delete |
| `irangegraph` | iRangeGraph | one range predicate | L2, IP | none |
| `exact` | brute force | any | L2, IP | insert, delete, attribute |

An experiment leaves out the methods that cannot run it. A runner given a problem it does not support ends `unsupported`.
Every method but `exact` works on `float32` vectors, so the `uint8` vectors of SIFT10M are converted.

## Notes per method

### Attributes of the graph methods

HNSW and ACORN indexes hold no attributes. Their runners store the attribute values next to the graph and evaluate the condition on each vector that the search visits, inside the timed search.
The size of this store is `aux_size_bytes`, and filling it is part of the build time. (`filter: bitmap` marks the matching vectors before the search instead. It returns the same IDs; the paper does not use it.)

- An attribute update only changes a stored value. Its time says nothing about the method, so the figures leave it out.
- faiss-hnsw and ACORN cannot delete a vector: a delete only clears a bit in the benchmark's list of live vectors, and the figures leave its time out as well. hnswlib marks the vector as deleted in its graph. In all three, deleted vectors still route searches.
- `hnswlib` stops a filtered search once it holds `ef` *matching* vectors and the next candidate is farther than all of them. `faiss` stops once its `ef` best *visited* vectors no longer improve. The two therefore differ in recall and QPS at the same `ef_search`, most of all at low selectivities.

### BFCT

BFCT is built from the faiss fork in [`BFCT/`](../BFCT/README.md), and the `faiss` runner and EMA's k-means use the same library.
A config needs only `patience`, the parameter that sets the recall; every other key has BFCT's default, which `bfct_runner --version` prints. Keys under `experimental` belong to the ablation studies.

- **Stopping rule.** The search stops after `patience` leaves with matching rows in a row that leave the top `k` unchanged. `stop_gamma` adds a distance cap (L2 only), and `patience_row_ref` counts a stale leaf that took many distance computations as more than one leaf.
- **Leaf scan.** With `leaf_codec: sq8`, leaves are scored on 8-bit codes and the best `rerank_k` rows are reranked with exact distances. From 256 dimensions on, `auto` also rotates the vectors at random and drops a row when an estimate from its first dimensions (a quarter of them), with a margin, puts it outside the result. The estimate is not a bound, so it can drop a row that belongs in the result.
- **Inner product.** The tree uses spherical k-means and splits the nodes just below the root by vector norm, and the score of a node adds a term for the spread of its rows (`ip_score_coef`).
- **Label storage.** The leaves hold a label attribute as bitmaps up to 64 labels and as inverted lists above.

### Curator

An expression that is a single label predicate uses Curator's own label index. Any other condition, including every one of the paper's experiments, takes its search for an arbitrary set of IDs: the runner evaluates the condition, and Curator builds a temporary index over the matching vectors.
`search_only_qps` ("Oracle" in the figures) leaves out the evaluation of the condition, as Curator's own benchmark does.
Curator cannot delete a vector, so on this path a delete or an attribute update is only the benchmark's bookkeeping, and the figures leave its time out.
A leaf of more than 1024 vectors would silently corrupt the index upstream; the runner fails instead.

### DIGRA

DIGRA builds and updates on one thread. Its API has no attribute update, so it is left out of the paper's attribute drift experiment and ends `unsupported` in that of the smoke test. The index is created with room for the built vectors only and grows inside the timed insert.

### iRangeGraph

It indexes the vectors in the order of the attribute. The runner maps the interval of a query to a range of positions, inside the timed search; the sorted values and IDs are its `aux_size_bytes`.

### EMA

`single` and `batch` updates are different algorithms:

- a `single` delete only marks the vector, and a `batch` delete also repairs the graph;
- a `single` attribute update refreshes only the incoming edges found from the vector's own neighbours, and a `batch` update refreshes all of them.

### SIMD

On a CPU with AVX-512, such as the paper's machine, the methods use these instruction sets:

| Methods | Instruction set | Chosen by |
|---|---|---|
| BFCT, faiss-hnsw | AVX-512 | the CPU, at run time |
| hnswlib, EMA, DIGRA, iRangeGraph | AVX-512 | `-march=native`, at compile time |
| ACORN, Curator | AVX2 | fixed compiler flags |

ACORN and Curator are forks of older faiss versions, whose highest `FAISS_OPT_LEVEL` on x86-64 is `avx2`. Their runners use the flags of that level.

### Determinism

With one build thread, the same input and seed give the same index. With several, the links of hnswlib, faiss-hnsw, ACORN and EMA can change from build to build; the index cache keeps one build for all runs. Every search is deterministic.
DIGRA, iRangeGraph, EMA and hnswlib are compiled with `-march=native`, so their distances, and with them their graphs, depend on the CPU that compiles them.

## Upstream sources and patches

Except for BFCT, the sources are not part of this project. `setup.sh` fetches them into `third_party/` (`BFCT_BENCH_THIRD_PARTY` moves it) with [`bfct_bench.fetch`](../src/bfct_bench/fetch.py), at the commits pinned in `methods/<method>/upstream.json`. It applies the patches in `methods/<method>/patches/` and checks the result by its git tree hash.

| Method | Upstream | License |
|---|---|---|
| `acorn` | [stanford-futuredata/ACORN](https://github.com/stanford-futuredata/ACORN) | MIT |
| `curator` | [hatsu3/curator-v2](https://github.com/hatsu3/curator-v2) | MIT |
| `digra` | [CUHK-DBGroup/DIGRA](https://github.com/CUHK-DBGroup/DIGRA) | no LICENSE file upstream |
| `ema` | [lmccccc/EMA](https://github.com/lmccccc/EMA) | no LICENSE file upstream |
| `hnswlib` | [nmslib/hnswlib](https://github.com/nmslib/hnswlib) `v0.9.0` | Apache-2.0 |
| `irangegraph` | [YuexuanXu7/iRangeGraph](https://github.com/YuexuanXu7/iRangeGraph) | Apache-2.0 |

A patch changes only what a runner cannot do through the upstream API, and starts with a description of what it changes and why. Curator needs none. The patches of DIGRA and EMA, whose upstreams have no license, are line edits: they give the line numbers to replace and the new lines, without the removed or surrounding upstream lines ([`bfct_bench.fetch`](../src/bfct_bench/fetch.py) describes the format).

| Patch | Why | Changes the results |
|---|---|---|
| `acorn` 0001 | The graph construction wrote out of bounds, and inserts crashed | **Yes**: the graph differs from the unpatched one |
| `acorn` 0002 | Evaluates the condition on the visited vectors instead of reading a precomputed byte map | No |
| `acorn` 0003 | The entry point was returned without checking the condition | Removes invalid results |
| `digra` 0001, 0004, 0005 | Save and load an index, without its vectors, and detect a failed write | No |
| `digra` 0002 | Seeds the random generator and clears the state that a search leaves behind | Makes them reproducible |
| `digra` 0003 | Inserting beyond the initial capacity wrote out of bounds | No |
| `digra` 0006 | Deleted vectors, and vectors outside the interval, were returned | Removes invalid results |
| `digra` 0007, `irangegraph` 0002 | Adds the inner product | No, with L2 |
| `ema` 0001 | The label check tested only labels 0 to 31 | Yes, with more than 32 labels |
| `ema` 0002, 0003, `hnswlib` 0001 | Save an index without its vectors, and (`ema` 0003) detect a failed write | No |
| `hnswlib` 0002 | Uses the levels the runner draws on one thread, so that they do not depend on the number of build threads | No, with one build thread |
| `irangegraph` 0001 | Seeds the random entry points, which came from the clock | Makes them reproducible |

To build one runner by hand, pass its sources to CMake (`BFCT_SOURCE_DIR`, `ACORN_SOURCE_DIR`, `CURATOR_SOURCE_DIR`, `DIGRA_SOURCE_DIR`, `EMA_SOURCE_DIR` (needs `BFCT_SOURCE_DIR` too), `HNSWLIB_SOURCE_DIR`, `IRANGEGRAPH_SOURCE_DIR`); a runner without its sources is not built:

```bash
uv run python -m bfct_bench.fetch hnswlib
cmake -S runners -B runners/build -DCMAKE_BUILD_TYPE=Release -DHNSWLIB_SOURCE_DIR="$PWD/third_party/hnswlib"
cmake --build runners/build -j --target hnswlib_runner
```
