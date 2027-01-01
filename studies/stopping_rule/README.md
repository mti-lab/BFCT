# Stopping rule

What each part of BFCT's stopping rule adds, on SIFT1M and SIFT10M with one range predicate ([how to run](../README.md)).

| Method | Rule | Tuned parameter |
|---|---|---|
| `ef-search` | Keeps the `ef_search` best candidates and stops once a leaf with matching rows leaves them unchanged | `ef_search` |
| `patience` | Keeps the top `k` only and stops after `patience` leaves with matching rows in a row that leave it unchanged | `patience` |
| `stop-gamma` | `patience` with a distance cap (`stop_gamma: 1.75`) | `patience` |
| `row-weight` | `stop-gamma`, where a stale leaf that took many distance computations counts as more than one (`patience_row_ref: 16`, `patience_row_exp: 0.3`). This is the BFCT of the other experiments | `patience` |

The original rule, `ef-search`, stops after about `ef_search` matching rows, so it visits about `ef_search / selectivity` rows. A value large enough for the recall at high selectivities thus scans far more leaves than needed at low ones.
It reranks all of its `ef_search` candidates, and the patience rules 20 (`rerank_k`).

`stopping_rule` is the QPS against the selectivity, and `stopping_rule_leaf_dists` the leaf distances per query.
