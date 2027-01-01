"""Write small synthetic problem directories in the format of ``bfct_bench.problem``.

Vectors have few distinct integer values, so many vectors lie at the same
distance from a query; the tests rely on these ties.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bfct_bench.problem import canonical_json, sha256_file


@dataclass
class Synthetic:
    root: Path
    base_path: Path
    query_path: Path
    base: np.ndarray  # rows of the base file
    queries: np.ndarray
    id_to_row: np.ndarray | None
    price: np.ndarray  # numeric attribute (int32), by ID
    score: np.ndarray  # numeric attribute (float32, or int32 with score_dtype="int32"), by ID
    tags: list[list[int]]  # label attribute, by ID
    conditions: dict[str, list[dict]]  # workload -> condition per query row
    gt: dict[str, np.ndarray]  # checkpoint -> ground truth
    ties: dict[str, list[np.ndarray]]  # checkpoint -> ties of each ground truth row
    boundary: dict[str, np.ndarray]  # checkpoint -> gt_boundary.npy
    top_k: int
    label_any: bool = False  # predicate B is label_any (any of its labels) instead of label (all)


def write_vectors(path: Path, data: np.ndarray, fmt: str) -> None:
    n, d = data.shape
    if fmt in ("fvecs", "bvecs"):
        dtype = "<f4" if fmt == "fvecs" else np.uint8
        with path.open("wb") as f:
            for row in data:
                f.write(np.int32(d).tobytes())
                f.write(np.asarray(row, dtype=dtype).tobytes())
    elif fmt in ("fbin", "u8bin"):
        dtype = "<f4" if fmt == "fbin" else np.uint8
        with path.open("wb") as f:
            f.write(np.array([n, d], dtype="<u4").tobytes())
            f.write(np.ascontiguousarray(data, dtype=dtype).tobytes())
    elif fmt == "npy":
        np.save(path, data)
    else:
        raise ValueError(fmt)


def exact_distances(rows: np.ndarray, query: np.ndarray, metric: str = "l2") -> np.ndarray:
    """The distances of integer-valued rows from the query, exact in int64."""

    a, q = rows.astype(np.int64), query.astype(np.int64)
    if metric == "ip":
        return -np.sum(a * q, axis=1)
    diff = a - q
    return np.sum(diff * diff, axis=1)


def brute_force(base_by_id: np.ndarray, query: np.ndarray, mask: np.ndarray, top_k: int,
                metric: str = "l2") -> np.ndarray:
    """Top-k matching IDs by (distance, ID), distances exact in int64."""

    ids = np.flatnonzero(mask)
    dist = exact_distances(base_by_id[ids], query, metric)
    order = np.lexsort((ids, dist))[:top_k]
    out = np.full(top_k, -1, dtype=np.int64)
    out[: order.size] = ids[order]
    return out


def brute_force_ties(base_by_id: np.ndarray, query: np.ndarray, mask: np.ndarray, gt_row: np.ndarray,
                     metric: str = "l2") -> np.ndarray:
    """The ties of a ground truth row, distances exact in int64."""

    g = gt_row[gt_row >= 0]
    if g.size < gt_row.size:
        return np.zeros(0, dtype=np.int64)
    ids = np.flatnonzero(mask)
    dist = exact_distances(base_by_id[ids], query, metric)
    t = dist[np.isin(ids, g)].max()
    return np.setdiff1d(ids[dist == t], g).astype(np.int64)


def brute_force_boundary(base_by_id: np.ndarray, query: np.ndarray, gt_row: np.ndarray, metric: str = "l2") -> int:
    """The entries of a ground truth row at the distance of its farthest one (0 if it is not full)."""

    if np.any(gt_row < 0):
        return 0
    dist = exact_distances(base_by_id[gt_row], query, metric)
    return int(np.count_nonzero(dist == dist.max()))


def put_ties(root: Path, checkpoint: str, ties: list[np.ndarray]) -> dict[str, int]:
    """Write the tie files of a checkpoint; return its ``manifest.ground_truth`` entry."""

    counts = np.array([t.size for t in ties], dtype=np.int64)
    offsets = np.zeros(len(ties) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    ids = np.concatenate(ties).astype(np.int64) if ties else np.zeros(0, dtype=np.int64)
    np.save(root / f"checkpoints/{checkpoint}/gt_ties.offsets.npy", offsets)
    np.save(root / f"checkpoints/{checkpoint}/gt_ties.ids.npy", ids)
    return {"ties_max": int(counts.max(initial=0)), "ties_total": int(counts.sum())}


def condition_mask(cond: dict, price: np.ndarray, score: np.ndarray, tags: list[list[int]],
                   label_any: bool = False) -> np.ndarray:
    """Reference evaluation of the expression ``A and (B or C)``; with ``label_any``, B is a label_any predicate."""

    def in_intervals(x: np.ndarray, intervals: list) -> np.ndarray:
        m = np.zeros(x.shape[0], dtype=bool)
        for low, high in intervals:
            m |= (x.astype(np.float64) >= low) & (x.astype(np.float64) <= high)
        return m

    a = in_intervals(price, cond["A"]["intervals"])
    test = any if label_any else all
    b = np.array([test(label in t for label in cond["B"]["labels"]) for t in tags])
    c = in_intervals(score, cond["C"]["intervals"])
    return a & (b | c)


EXPRESSION = "A and (B or C)"


def make_problem(
    root: Path,
    *,
    fmt: str = "fvecs",
    n: int = 400,
    nq: int = 12,
    dim: int = 4,
    top_k: int = 5,
    permute: bool = False,
    seed: int = 0,
    extra_ops: list[dict] | None = None,
    edge: bool = False,
    score_dtype: str = "float32",
    label_any: bool = False,
    price_offset: int = 0,
    metric: str = "l2",
) -> Synthetic:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True)
    dtype = "uint8" if fmt in ("bvecs", "u8bin") else "float32"
    base = rng.integers(0, 3, size=(n, dim)).astype(dtype)
    queries = rng.integers(0, 3, size=(nq, dim)).astype(dtype)
    if metric == "ip" and dtype == "float32":
        # Inner products of both signs, and vectors of different norms.
        base, queries = base - 1, queries - 1
    ext = {"fvecs": "fvecs", "bvecs": "bvecs", "fbin": "fbin", "u8bin": "u8bin", "npy": "npy"}[fmt]
    base_path = root.parent / f"{root.name}_base.{ext}"
    query_path = root.parent / f"{root.name}_query.{ext}"
    write_vectors(base_path, base, fmt)
    write_vectors(query_path, queries, fmt)

    id_to_row = rng.permutation(n).astype(np.int64) if permute else None
    rows = np.arange(n) if id_to_row is None else id_to_row
    base_by_id = base[rows]

    # price_offset moves price and the intervals of A, e.g. beyond 2^24 where
    # float32 can no longer tell neighboring integers apart.
    price = (rng.integers(0, 100, size=n) + price_offset).astype(np.int32)
    score = (rng.random(n) * 10).astype(np.float32)
    if score_dtype == "int32":  # for methods with integer attributes only (EMA)
        score = np.floor(score).astype(np.int32)
    tags = [sorted(rng.choice(6, size=rng.integers(0, 4), replace=False).tolist()) for _ in range(n)]
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(t) for t in tags])
    labels = np.array([x for t in tags for x in t], dtype=np.int32)

    files: dict[str, bytes] = {}

    def put_npy(rel: str, arr: np.ndarray) -> None:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, arr)

    put_npy("attributes/price.npy", price)
    put_npy("attributes/score.npy", score)
    put_npy("attributes/tag.offsets.npy", offsets)
    put_npy("attributes/tag.labels.npy", labels)
    if id_to_row is not None:
        put_npy("id_to_row.npy", id_to_row)

    conditions: dict[str, list[dict]] = {}
    gt: dict[str, np.ndarray] = {}
    ties: dict[str, list[np.ndarray]] = {}
    boundary: dict[str, np.ndarray] = {}
    tie_stats: dict[str, dict[str, int]] = {}
    ops = []
    workloads = []

    def _write_workload(w: str, conds: list[dict], target: float) -> None:
        (root / f"workloads/{w}").mkdir(parents=True)
        (root / f"workloads/{w}/filters.jsonl").write_text(
            "".join(json.dumps(c) + "\n" for c in conds), encoding="utf-8")
        cp = f"s00_{w}"
        masks = [condition_mask(c, price, score, tags, label_any) for c in conds]
        g = np.stack([brute_force(base_by_id, queries[i], masks[i], top_k, metric) for i in range(nq)])
        gt[cp] = g
        put_npy(f"checkpoints/{cp}/gt.npy", g)
        ties[cp] = [brute_force_ties(base_by_id, queries[i], masks[i], g[i], metric) for i in range(nq)]
        tie_stats[cp] = put_ties(root, cp, ties[cp])
        boundary[cp] = np.array([brute_force_boundary(base_by_id, queries[i], g[i], metric) for i in range(nq)],
                                dtype=np.int64)
        put_npy(f"checkpoints/{cp}/gt_boundary.npy", boundary[cp])
        put_npy(f"checkpoints/{cp}/matches.npy", np.array([m.sum() for m in masks], dtype=np.int64))
        realized = float(np.mean([condition_mask(c, price, score, tags, label_any).mean() for c in conds]))
        workloads.append({"workload_id": w, "selectivity_target": target,
                          "selectivity_realized": realized})
        ops.append({"op": "search", "op_id": f"search_{cp}", "stage": 0, "checkpoint": cp, "workload": w})

    # "point" pairs a very narrow C with a wide A, so that a condition evaluator
    # that adapts to predicate sizes takes its per-ID path as well.
    for w, width, c_width, target in (("wide", 60, 1.5, 0.5), ("narrow", 15, 1.5, 0.1), ("point", 95, 0.02, 0.01)):
        conds = []
        for _ in range(nq):
            lo = int(rng.integers(0, 100 - width))
            s = float(rng.random() * 8)
            conds.append({
                "A": {"intervals": [[lo + price_offset, lo + width + price_offset]]},
                "B": {"labels": sorted(rng.choice(6, size=rng.integers(1, 3), replace=False).tolist())},
                "C": {"intervals": [[s, s + c_width]]},
            })
        conditions[w] = conds
        _write_workload(w, conds, target)

    if edge:
        # Edge cases of the format, query by query: no label required (B
        # matches every ID), an empty interval list (A matches nothing), and
        # A with two intervals.
        conds = []
        for i in range(nq):
            lo = int(rng.integers(0, 50))
            s = float(rng.random() * 8)
            a = [[[0, 99]], [], [[lo, lo + 10], [lo + 30, lo + 40]]][i % 3]
            a = [[x + price_offset, y + price_offset] for x, y in a]
            b = [] if i % 3 == 0 else [int(rng.integers(0, 6))]
            conds.append({"A": {"intervals": a}, "B": {"labels": b}, "C": {"intervals": [[s, s + 1.5]]}})
        conditions["edge"] = conds
        _write_workload("edge", conds, 0.1)

    attributes = [
        {"name": "price", "kind": "numeric", "dtype": "int32", "min": price_offset, "max": price_offset + 99},
        {"name": "score", "kind": "numeric", "dtype": "float32", "min": 0.0, "max": 10.0} if score_dtype == "float32"
        else {"name": "score", "kind": "numeric", "dtype": "int32", "min": 0, "max": 9},
        {"name": "tag", "kind": "label", "cardinality": 6},
    ]
    attr_digests = []
    for d in attributes:
        if d["name"] == "tag":
            raw = offsets.tobytes() + labels.tobytes()
        else:
            raw = (price if d["name"] == "price" else score).tobytes()
        attr_digests.append({"declaration": d, "values": hashlib.sha256(raw).hexdigest()})
    input_digest = hashlib.sha256(canonical_json({
        "base_sha256": sha256_file(base_path),
        "metric": metric,
        "count": n,
        "id_to_row": "identity" if id_to_row is None else hashlib.sha256(id_to_row.tobytes()).hexdigest(),
        "attributes": attr_digests,
    }).encode("ascii")).hexdigest()
    ops.insert(0, {"op": "build", "op_id": "build", "stage": 0, "count": n, "input_digest": input_digest})
    ops.extend(extra_ops or [])
    (root / "ops.jsonl").write_text("".join(json.dumps(op) + "\n" for op in ops), encoding="utf-8")

    files = {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}
    manifest = {
        "format_version": 1,
        "name": f"synthetic_{fmt}",
        "dataset": {
            "name": "synthetic",
            "metric": metric,
            "base": {"format": fmt, "dtype": dtype, "count": n, "dim": dim, "sha256": sha256_file(base_path)},
            "query": {"format": fmt, "dtype": dtype, "count": nq, "dim": dim, "sha256": sha256_file(query_path)},
            "normalized": False,
        },
        "top_k": top_k,
        "attributes": attributes,
        "predicates": {
            "A": {"attribute": "price", "kind": "range"},
            "B": {"attribute": "tag", "kind": "label_any" if label_any else "label"},
            "C": {"attribute": "score", "kind": "range"},
        },
        "expression": EXPRESSION,
        "workloads": workloads,
        "dynamic": None,
        "stages": [],
        "ground_truth": tie_stats,
        "generator": {"name": "synthetic", "version": "0", "seed": seed, "params": {}},
        "files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return Synthetic(root, base_path, query_path, base, queries, id_to_row, price, score, tags,
                     conditions, gt, ties, boundary, top_k, label_any)


def put_label_outside(exp: Synthetic, label: int) -> None:
    """Make predicate B of the first query of every workload name ``label``, e.g. one outside the label space.

    Runners must reject such a condition.
    """

    for path in (exp.root / "workloads").glob("*/filters.jsonl"):
        lines = path.read_text(encoding="utf-8").splitlines()
        cond = json.loads(lines[0])
        cond["B"]["labels"] = [label]
        path.write_text("\n".join([json.dumps(cond), *lines[1:]]) + "\n", encoding="utf-8")


def write_run_output(exp: Synthetic, out: Path, ids_by_checkpoint: dict[str, np.ndarray], *,
                     latency_ms: float = 1.0, status: str = "ok") -> Path:
    """Write a runner output directory by hand (one search-parameter set)."""

    out.mkdir(parents=True)
    manifest_sha = sha256_file(exp.root / "manifest.json")
    summary = {
        "status": status, "error": None if status == "ok" else "boom",
        "runner": {"name": "hand", "version": "0"},
        "config": {"name": "hand", "build": {}, "search": [{}]},
        "manifest_sha256": manifest_sha, "index_source": "built", "build_time_sec": 0.5,
        "load_time_sec": None, "index_size_bytes": 10, "aux_size_bytes": 4,
        "peak_rss_bytes": 20, "post_build_rss_bytes": 12, "search_rss_bytes": 15,
        "vector_mode": "native",
        "environment": {},
    }
    (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    for cp, ids in ids_by_checkpoint.items():
        d = out / f"search/{cp}/0"
        d.mkdir(parents=True)
        np.save(d / "ids.npy", ids.astype(np.int64))
        np.save(d / "latency_ms.npy", np.full(ids.shape[0], latency_ms, dtype=np.float64))
    return out
