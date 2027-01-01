# Leaf scan

What each part of BFCT's leaf scan adds, with one range predicate, on SIFT1M with L2 (128 dimensions) and on YouTube-RGB with L2 and with the inner product (1024 dimensions) ([how to run](../README.md)).
At high selectivities, most of BFCT's search time goes into the distances to the rows of the leaves.

| Method | Leaf scan |
|---|---|
| `float32` | Exact distances on the `float32` rows |
| `sq8` | Distances on 8-bit codes, then exact distances for the best 20 rows (`rerank_k`) |
| `partial-reject` | `sq8`, which first scores a row on its first `partial_dims` dimensions and drops it when an estimate from them, with a margin set by `partial_z`, puts it outside the result. The estimate is not a bound, so it can drop a row that belongs in the result |
| `rotation` | `partial-reject` with a random rotation of all vectors, which spreads their energy evenly over the dimensions, as the rejection assumes |

- BFCT chooses the scan by the dimension: `rotation` from 256 dimensions on, so for YouTube-RGB, and `sq8` below, so for SIFT1M.
- `partial_dims` is 256 on YouTube-RGB (BFCT's rule, a quarter of the dimension) and 64 on SIFT1M. The rule would give 32 there.
- `partial_z` is BFCT's default: 2 with L2 and 3 with the inner product.
- `index_size_bytes` holds no base vectors, which `float32` reads and the other scans rerank with. Compare the memory by `search_rss_bytes`.

`leaf_scan` is the QPS against the selectivity, and `leaf_scan_speedup` the same over `float32`. `full_dists_share` in the CSV is the share of the rows scored on every dimension. A variant that stays below recall 0.9 in a panel is named in a note.
