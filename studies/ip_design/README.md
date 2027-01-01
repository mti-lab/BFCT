# Inner-product design

What each part of BFCT's design for the inner product adds, starting from the tree and score of L2, with one range predicate ([how to run](../README.md)). It uses YouTube-RGB (vectors that are not normalized, norms from 3.2 to 45.9) and arXiv (normalized).

With the inner product, a subtree whose centroid scores low can still hold the best row, when that row has a large norm or lies along a direction in which the subtree is wide. BFCT handles both, with its tree and with the score of a node:

| Step | Tree | Node score |
|---|---|---|
| 1. L2 k-means tree | L2 k-means of the rows | the inner product with the centroid |
| 2. + spherical k-means | spherical k-means | the same |
| 3. + spread term | spherical k-means | adds a term for the spread of the node's rows (`ip_score_coef: 0.7`) |
| 4. + norm steps (BFCT) | also splits the nodes at depth 1 by norm, which keeps the rows of large norm apart in small subtrees | the same |

- The norm steps come last because they pay only with the spread term; with the centroid score alone they slow BFCT down. The CSV also holds the two combinations that are not steps.
- On arXiv every norm is 1, so the last step changes nothing there.
- **L2 reference** (gray line): on normalized vectors, L2 and the inner product have the same nearest neighbors. `arxiv2m_ip_design_l2_metric.yaml` solves the arXiv problem as L2, with BFCT's L2 configuration.

The tree is fixed at compile time. `run.sh` builds a BFCT runner for each of the other two trees into `runners/build_ip_tree/` (CMake variable `BFCT_IP_TREE`), and each experiment `<dataset>_ip_design_<tree>.yaml` runs with the runner of its tree. To look at one with `bfct-bench`, give it `runners/build_ip_tree/<tree>/paths.yaml`, or the study's `paths.yaml` for the tree `capped` (BFCT's) and the L2 reference.
`DATASETS=arxiv2m` runs one dataset only, and `--build-only` only builds the runners. `--rerun --methods centroid spread l2` measures everything again.
