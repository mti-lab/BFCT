"""hnsw_l2_ip: measure the ground truth, the hnswlib graphs and their searches under L2 and IP (README.md).

Usage (from the repository root; run.sh calls it):

    uv run python studies/hnsw_l2_ip/measure.py --paths <study paths.yaml>
        [--queries 500] [--efs 10,20,...] [--threads 16] [--production-work <dir>]

The two problems are those of ``EXPERIMENTS`` (the static range experiments
of YouTube-RGB 1M with L2 and with the inner product, which share the queries
and the filters and differ in the ground truth); ``bfct-bench generate`` must
have put them in the cache. Everything is written under the study's work
directory ``<work>`` (``<machine work>/ablation/hnsw_l2_ip``):

    probe                      the probe (probe.cpp), compiled as the hnswlib runner
    graphs/<metric>/           index.hnswlib and build.json (probe build), the layer-0
                               dumps adj0.npy, levels.npy, reach0.npy, graph.json (probe graph)
    search/queries.txt         the evaluated query positions searched (a sample)
    search/<metric>.csv        one row per query, workload and ef (probe search)
    analysis/*.csv             the tables plot.py draws (OUTPUTS)

A step whose output exists is skipped (delete the file to redo it); the
analysis is always written again. Building a graph again deletes what was
measured on the old one: its dumps and its search CSV. ``search/search.json``
holds the query count and the ef grid, written before the first search, so a
rerun with others is refused until ``search/`` is deleted. The graphs are built with the build
parameters of the experiments' hnswlib method and its thread count, so the
graph is one the runner could have built; with more than one thread the links
change from build to build (docs/methods.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from bfct_bench.config import Experiment, Paths, load_experiment, load_paths
from bfct_bench.pipeline import Pipeline

STUDY_DIR = Path(__file__).resolve().parent
BENCH_DIR = STUDY_DIR.parent.parent
# The experiments whose problems the study measures, by metric.
EXPERIMENTS = {"l2": "youtube_rgb1m_static_range.yaml", "ip": "youtube_rgb1m_ip_static_range.yaml"}
METRICS = tuple(EXPERIMENTS)
# The method of the experiments whose build parameters the graphs take.
METHOD = "hnswlib"
# The runner's default seed of the level generator (kDefaultSeed in runners/hnswlib/hnswlib_runner.cpp).
DEFAULT_SEED = 100
# The ef grid of the searches. It holds the values that the tuning of the experiments
# chose (400 with L2, 60 with IP), to compare with their results.
DEFAULT_EFS = (10, 20, 40, 60, 80, 160, 320, 400, 640, 1000)
# The evaluated queries searched by default: a sample drawn with SAMPLE_SEED.
DEFAULT_QUERIES = 500
SAMPLE_SEED = 0
# Recall targets of search_at_target.csv.
TARGETS = (0.9, 0.95)
# Norm deciles of graph_by_norm.csv.
DECILES = 10
# Equal-width bins of norms.csv, from the smallest to the largest norm of the base.
NORM_BINS = 200
# Rows of the base read at once (to bound the float64 temporaries).
CHUNK_ROWS = 100_000
# Queries scored against the whole base at once in the ground-truth analysis.
QUERY_CHUNK = 64

# The analysis tables, written to <work>/analysis/.
OUTPUTS = {
    "norms.csv": "per norm bin: the count, density and cumulative share of the base vectors' norms",
    "gt_queries.csv": "per metric, workload and evaluated query: the ground truth against the matching set",
    "gt_summary.csv": "per metric and workload: quantiles of gt_queries.csv over the queries",
    "graph_stats.csv": "per metric: degrees, hubs and reachability of layer 0",
    "graph_by_norm.csv": "per metric and norm decile: mean degrees and the unreachable share",
    "outdegree.csv": "per metric and layer-0 out-degree: the number of points",
    "ceiling.csv": "per metric and workload: in-degree and reachability of the GT, and the recall ceiling",
    "search_summary.csv": "per metric, workload and ef: mean recall, ndis and filter calls of the searches",
    "search_at_target.csv": "per metric and workload: the smallest ef reaching each target and its ndis",
    "production.csv": "per metric and workload: the production hnswlib point and the probe at its ef",
}


def log(message: str) -> None:
    print(f"[hnsw_l2_ip] {message}", flush=True)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write ``rows`` (dicts with the same keys) as a CSV with a header."""

    if not rows:
        raise ValueError(f"{path.name}: no rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Inputs


def experiment_facts(experiments: dict[str, Experiment]) -> dict[str, Any]:
    """Check the two experiments and return what the study takes from them.

    They must be of the metric of their key and differ in nothing else of the
    problem, so that they share the queries and the filters and the GT is the
    only difference; have one range predicate; and build the same ``METHOD``
    with the inline filter. Returns the predicate ID, its attribute, the
    dataset name and the graph build parameters (the runner's default seed
    when the method leaves it out).
    """

    for metric, e in experiments.items():
        if e.problem["dataset"]["metric"] != metric:
            raise ValueError(f"{e.path}: metric {e.problem['dataset']['metric']}, expected {metric}")
    l2, ip = (experiments[m] for m in METRICS)
    rest = [{k: v for k, v in e.problem.items() if k != "dataset"} for e in (l2, ip)]
    if rest[0] != rest[1] or l2.problem["dataset"]["name"] != ip.problem["dataset"]["name"]:
        raise ValueError("the L2 and IP experiments differ in more than the metric")
    predicates = l2.problem["predicates"]
    attributes = {a["name"]: a for a in l2.problem["attributes"]}
    if len(predicates) != 1 or attributes[predicates[0]["attribute"]]["kind"] != "numeric":
        raise ValueError("the study takes one range predicate")
    builds = []
    for e in experiments.values():
        if METHOD not in e.methods:
            raise ValueError(f"{e.path}: no method {METHOD}")
        builds.append(e.methods[METHOD]["build"])
    if builds[0] != builds[1]:
        raise ValueError(f"the {METHOD} builds of the two experiments differ")
    build = builds[0]
    if build.get("filter", "inline") != "inline":
        raise ValueError(f"the probe searches with the inline filter: the {METHOD} build must use it")
    return {"predicate": predicates[0]["id"], "attribute": predicates[0]["attribute"],
            "dataset": l2.problem["dataset"]["name"],
            "build": {"M": int(build["M"]), "ef_construction": int(build["ef_construction"]),
                      "seed": int(build.get("seed", DEFAULT_SEED)),
                      "build_threads": int(build.get("build_threads", 1))}}


class Inputs:
    """The two experiments, their problems, the dataset files and the graph build parameters."""

    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        self.experiments: dict[str, Experiment] = {
            m: load_experiment(BENCH_DIR / "experiments" / f) for m, f in EXPERIMENTS.items()}
        facts = experiment_facts(self.experiments)
        self.predicate = facts["predicate"]
        self.build = facts["build"]
        self.dataset = paths.dataset(facts["dataset"])
        self.problems: dict[str, Path] = {}
        for metric, e in self.experiments.items():
            directory = Pipeline(e, paths).problem_dir()
            if not directory.is_dir():
                raise ValueError(f"{e.path}: problem {directory} not generated (run bfct-bench generate)")
            self.problems[metric] = directory
        self.attribute_file = {m: p / "attributes" / f"{facts['attribute']}.npy" for m, p in self.problems.items()}
        manifest = json.loads((self.problems["l2"] / "manifest.json").read_text())
        self.workloads = [(w["workload_id"], float(w["selectivity_target"])) for w in manifest["workloads"]]


def cmake_cache(build_dir: Path) -> dict[str, str]:
    """The entries of ``CMakeCache.txt`` of the runner build directory."""

    out = {}
    for line in (build_dir / "CMakeCache.txt").read_text().splitlines():
        if line and not line.startswith(("#", "//")) and "=" in line and ":" in line.split("=", 1)[0]:
            key, value = line.split("=", 1)
            out[key.split(":", 1)[0]] = value
    return out


def compile_probe(paths: Paths, out: Path) -> None:
    """Compile probe.cpp with the hnswlib clone, compiler and flags of the runner build (runners/hnswlib/CMakeLists.txt)."""

    cache = cmake_cache(paths.runners)
    hnswlib = cache.get("HNSWLIB_SOURCE_DIR", "")
    if not hnswlib or not (Path(hnswlib) / "hnswlib" / "hnswlib.h").is_file():
        raise ValueError(f"{paths.runners}: the runner build has no hnswlib clone (HNSWLIB_SOURCE_DIR)")
    json_include = paths.runners / "_deps" / "nlohmann_json-src" / "single_include"
    cmd = [cache.get("CMAKE_CXX_COMPILER", "c++"), "-O3", "-march=native", "-DNDEBUG", "-std=c++17", "-fopenmp",
           f"-I{BENCH_DIR / 'runners' / 'common' / 'include'}", f"-I{json_include}", "-isystem", hnswlib,
           str(STUDY_DIR / "probe.cpp"), "-o", str(out)]
    log("compile probe")
    subprocess.run(cmd, check=True)


def run_logged(cmd: list[str], log_file: Path, stdout_file: Path | None = None, threads: int | None = None) -> None:
    """Run ``cmd``, its standard error into ``log_file`` (and standard output into ``stdout_file``)."""

    env = None
    if threads is not None:
        import os

        env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    with log_file.open("w") as err:
        out = stdout_file.open("w") if stdout_file is not None else None
        try:
            subprocess.run(cmd, check=True, stderr=err, stdout=out, env=env)
        finally:
            if out is not None:
                out.close()


# ---------------------------------------------------------------------------
# Probe steps


def build_graphs(inputs: Inputs, work: Path, probe: Path) -> None:
    for metric in METRICS:
        d = work / "graphs" / metric
        d.mkdir(parents=True, exist_ok=True)
        index = d / "index.hnswlib"
        if not index.exists():
            # A new graph invalidates everything measured on the old one: its
            # dumps and its searches. Delete them before building, so that an
            # interrupted build cannot leave them next to the new graph.
            (d / "reach0_upper.npy").unlink(missing_ok=True)
            (work / "search" / f"{metric}.csv").unlink(missing_ok=True)
            b = inputs.build
            log(f"build the {metric} graph (M {b['M']}, ef_construction {b['ef_construction']}, seed {b['seed']}, "
                f"{b['build_threads']} threads)")
            tmp = d / "index.hnswlib.tmp"
            run_logged([str(probe), "build", metric, str(inputs.dataset["base"]), str(tmp), str(b["build_threads"]),
                        str(b["M"]), str(b["ef_construction"]), str(b["seed"])],
                       d / "build.log", d / "build.json.tmp")
            tmp.replace(index)
            (d / "build.json.tmp").replace(d / "build.json")
        if not (d / "reach0_upper.npy").exists():
            log(f"dump the {metric} graph")
            run_logged([str(probe), "graph", metric, str(inputs.dataset["base"]), str(index), str(d)], d / "graph.log")


def sample_positions(count: int, size: int, seed: int = SAMPLE_SEED) -> np.ndarray:
    """``size`` of the ``count`` evaluated query positions, drawn without replacement, ascending (all when ``size >= count``)."""

    if size >= count:
        return np.arange(count)
    return np.sort(np.random.default_rng(seed).choice(count, size=size, replace=False))


def search_graphs(inputs: Inputs, work: Path, probe: Path, queries: int, efs: list[int], threads: int) -> np.ndarray:
    """Search each metric's graph with its problem; return the searched query positions."""

    d = work / "search"
    d.mkdir(parents=True, exist_ok=True)
    count = len(np.load(inputs.problems["l2"] / "checkpoints" / f"s00_{inputs.workloads[0][0]}" / "queries.npy"))
    rows_file = d / "queries.txt"
    pos = sample_positions(count, queries)
    if rows_file.exists():
        old = np.loadtxt(rows_file, dtype=np.int64, ndmin=1)
        if not np.array_equal(old, pos):
            raise ValueError(f"{rows_file} holds other queries than --queries {queries}: delete search/ to change them")
    else:
        np.savetxt(rows_file, pos, fmt="%d")
    efs_arg = ",".join(str(e) for e in efs)
    info = d / "search.json"
    expected = {"queries": len(pos), "efs": list(efs)}
    if info.exists():
        if json.loads(info.read_text()) != expected:
            raise ValueError(f"{info}: searched with {info.read_text().strip()}, not {expected}: delete search/ to redo")
    else:
        # Written before the first search, so that a run interrupted after one
        # metric cannot leave the metrics searched with different grids.
        info.write_text(json.dumps(expected) + "\n")
    for metric in METRICS:
        out = d / f"{metric}.csv"
        if out.exists():
            continue
        log(f"search the {metric} graph ({len(pos)} queries, ef {efs_arg})")
        tmp = d / f"{metric}.csv.tmp"
        run_logged([str(probe), "search", metric, str(inputs.problems[metric]), str(inputs.dataset["base"]),
                    str(inputs.dataset["query"]), str(work / "graphs" / metric / "index.hnswlib"), str(rows_file),
                    efs_arg, str(tmp)], d / f"{metric}.log", threads=threads)
        tmp.replace(out)
    return pos


# ---------------------------------------------------------------------------
# Ground truth


def load_base(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r")


def base_norms(base: np.ndarray) -> np.ndarray:
    """The float64 norm of every base vector."""

    out = np.empty(base.shape[0])
    for s in range(0, base.shape[0], CHUNK_ROWS):
        out[s:s + CHUNK_ROWS] = np.linalg.norm(np.asarray(base[s:s + CHUNK_ROWS], dtype=np.float64), axis=1)
    return out


def norm_table(norms: np.ndarray, bins: int = NORM_BINS) -> list[dict[str, Any]]:
    """The norm distribution of the base, one row per equal-width bin.

    ``density`` is the share of the points in the bin over its width (a
    probability density); ``cdf_high`` is the share of the points with a norm
    up to the bin's upper edge; ``mean_norm``, the same in every row, is the
    mean norm (the unit of the relative norm).
    """

    counts, edges = np.histogram(norms, bins=bins)
    n, mean = len(norms), float(norms.mean())
    cum = np.cumsum(counts)
    return [{"bin_low": float(edges[i]), "bin_high": float(edges[i + 1]), "count": int(counts[i]),
             "density": float(counts[i] / (n * (edges[i + 1] - edges[i]))), "cdf_high": float(cum[i] / n),
             "mean_norm": mean} for i in range(len(counts))]


def interval_slice(values_sorted: np.ndarray, low: float, high: float) -> tuple[int, int]:
    """The positions ``[a, b)`` of ``values_sorted`` with ``low <= value <= high`` (float64, as the condition)."""

    return int(np.searchsorted(values_sorted, low, "left")), int(np.searchsorted(values_sorted, high, "right"))


def read_intervals(problem: Path, workload: str, predicate: str) -> list[tuple[float, float]]:
    """The interval of each evaluated query of ``workload`` (a single interval each)."""

    out = []
    for line in (problem / "workloads" / workload / "filters.jsonl").read_text().splitlines():
        if not line:
            continue
        intervals = json.loads(line)[predicate]["intervals"]
        if len(intervals) != 1:
            raise ValueError(f"{workload}: a condition with {len(intervals)} intervals (the study takes one)")
        out.append((float(intervals[0][0]), float(intervals[0][1])))
    return out


def query_gt_stats(metric: str, gt: np.ndarray, slice_scores: np.ndarray, slice_norms: np.ndarray,
                   gt_scores: np.ndarray, gt_norms: np.ndarray, gt_ip: np.ndarray, qnorm: float,
                   slice_ids: np.ndarray) -> dict[str, float]:
    """The ground truth of one query against its matching set.

    ``slice_scores`` are the scores of the matching vectors (smaller is
    nearer: the L2 distance, or the negated inner product), ``gt_*`` those of
    the GT entries (nearest first). Returns the norm percentile of the GT in
    the matching set (the share of matching vectors of smaller norm, in
    percent; median and mean over the GT), the median cosine with the query,
    the distance of the 1st and 10th GT entries below the mean score in
    standard deviations (z1, z10), and ``norm_recall``: the recall of the
    matching vectors of smallest (L2) or largest (IP) norm, as many as the GT,
    which do not look at the query.
    """

    k = len(gt)
    pct = 100.0 * (slice_norms[None, :] < gt_norms[:, None]).sum(1) / len(slice_norms)
    mu, sd = slice_scores.mean(), slice_scores.std()
    key = slice_norms if metric == "l2" else -slice_norms
    by_norm = slice_ids[np.argpartition(key, k - 1)[:k]] if k < len(key) else slice_ids
    return {
        "gt_norm_pct_median": float(np.median(pct)),
        "gt_norm_pct_mean": float(pct.mean()),
        "gt_cos_median": float(np.median(gt_ip / (qnorm * gt_norms))),
        "z1": float((mu - gt_scores[0]) / sd) if sd > 0 else float("nan"),
        "z10": float((mu - gt_scores[-1]) / sd) if sd > 0 else float("nan"),
        "norm_recall": len(set(gt.tolist()) & set(by_norm.tolist())) / k,
    }


def analyze_gt(inputs: Inputs, norms: np.ndarray, base: np.ndarray, out: Path, limit: int | None = None) -> None:
    """gt_queries.csv and gt_summary.csv over every evaluated query of every workload (the first ``limit`` only, to check)."""

    attrs = {m: np.load(f).astype(np.float64) for m, f in inputs.attribute_file.items()}
    if not np.array_equal(attrs["l2"], attrs["ip"]):
        raise ValueError("the attribute differs between the two problems")
    t = attrs["l2"]
    order = np.argsort(t, kind="stable")
    t_sorted = t[order]
    norms_t = norms[order]
    queries = np.load(inputs.dataset["query"])
    first = inputs.workloads[0][0]
    qrows = np.load(inputs.problems["l2"] / "checkpoints" / f"s00_{first}" / "queries.npy")
    for metric in METRICS:
        for wid, _ in inputs.workloads:
            other = np.load(inputs.problems[metric] / "checkpoints" / f"s00_{wid}" / "queries.npy")
            if not np.array_equal(other, qrows):
                raise ValueError(f"{metric} {wid}: other query rows than {first}")
    intervals = {wid: read_intervals(inputs.problems["l2"], wid, inputs.predicate) for wid, _ in inputs.workloads}
    for wid, _ in inputs.workloads:
        if read_intervals(inputs.problems["ip"], wid, inputs.predicate) != intervals[wid]:
            raise ValueError(f"{wid}: the filters differ between the two problems")
    gts = {m: {wid: np.load(inputs.problems[m] / "checkpoints" / f"s00_{wid}" / "gt.npy") for wid, _ in inputs.workloads}
           for m in METRICS}
    matches = {wid: np.load(inputs.problems["l2"] / "checkpoints" / f"s00_{wid}" / "matches.npy")
               for wid, _ in inputs.workloads}
    # The base in time order, so that each matching set is one contiguous slice of the scores.
    log("order the base by the attribute")
    base_t = np.empty(base.shape, dtype=np.float32)
    for s in range(0, len(order), CHUNK_ROWS):
        base_t[s:s + CHUNK_ROWS] = base[order[s:s + CHUNK_ROWS]]
    rank = np.empty(len(order), dtype=np.int64)  # position of each ID in time order
    rank[order] = np.arange(len(order))
    sq_norms_t = norms_t**2
    rows = []
    nq = len(qrows) if limit is None else min(limit, len(qrows))
    for c0 in range(0, nq, QUERY_CHUNK):
        q = queries[qrows[c0:min(c0 + QUERY_CHUNK, nq)]].astype(np.float32)
        ip = q @ base_t.T  # (chunk, n) in time order
        for i in range(len(q)):
            pos = c0 + i
            qv = q[i].astype(np.float64)
            qnorm = float(np.linalg.norm(qv))
            ipi = ip[i].astype(np.float64)
            scores = {"l2": np.sqrt(np.maximum(qnorm**2 + sq_norms_t - 2.0 * ipi, 0.0)), "ip": -ipi}
            for wid, sel in inputs.workloads:
                a, b = interval_slice(t_sorted, *intervals[wid][pos])
                if b - a != int(matches[wid][pos]):
                    raise ValueError(f"{wid} query {pos}: {b - a} matching vectors, the problem has {matches[wid][pos]}")
                slice_ids = order[a:b]
                for metric in METRICS:
                    g = gts[metric][wid][pos]
                    g = g[g >= 0]
                    r = rank[g]
                    if np.any((r < a) | (r >= b)):
                        raise ValueError(f"{metric} {wid} query {pos}: a GT ID outside the matching set")
                    stats = query_gt_stats(metric, g, scores[metric][a:b], norms_t[a:b], scores[metric][r],
                                           norms_t[r], ipi[r], qnorm, slice_ids)
                    rows.append({"metric": metric, "workload": wid, "selectivity": sel, "pos": pos,
                                 "matches": b - a, **stats})
        log(f"ground truth: {min(c0 + QUERY_CHUNK, nq)} of {nq} queries")
    write_csv(out / "gt_queries.csv", rows)
    summary = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["metric"], r["workload"])].append(r)
    for (metric, wid), group in groups.items():
        entry: dict[str, Any] = {"metric": metric, "workload": wid, "selectivity": group[0]["selectivity"],
                                 "queries": len(group)}
        for col in ("gt_norm_pct_median", "gt_cos_median", "z1", "z10", "norm_recall"):
            v = np.array([r[col] for r in group])
            entry[f"{col}_p25"], entry[f"{col}_p50"], entry[f"{col}_p75"] = np.nanpercentile(v, [25, 50, 75])
            entry[f"{col}_mean"] = float(np.nanmean(v))
        summary.append(entry)
    write_csv(out / "gt_summary.csv", summary)


# ---------------------------------------------------------------------------
# Graphs


def average_ranks(a: np.ndarray) -> np.ndarray:
    """The ranks of ``a`` (0 smallest), equal values sharing the mean of their ranks."""

    order = np.argsort(a, kind="stable")
    sorted_a = a[order]
    starts = np.flatnonzero(np.r_[True, sorted_a[1:] != sorted_a[:-1]])  # first position of each run of ties
    sizes = np.diff(np.r_[starts, len(a)])
    ranks = np.empty(len(a))
    ranks[order] = np.repeat(starts + (sizes - 1) / 2.0, sizes)
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's rho: the Pearson correlation of the ranks, ties ranked by their mean.

    Layer-0 degrees take few distinct values, so ordinal ranks would order
    the ties by ID and mix the ID order into the correlation.
    """

    return float(np.corrcoef(average_ranks(a), average_ranks(b))[0, 1])


def norm_deciles(norms: np.ndarray, count: int = DECILES) -> np.ndarray:
    """The norm decile (0 smallest) of every point, by rank."""

    n = len(norms)
    ranks = np.argsort(np.argsort(norms, kind="stable"), kind="stable")
    return np.minimum(ranks * count // n, count - 1)


def graph_tables(metric: str, adj: np.ndarray, reach: np.ndarray, norms: np.ndarray, max_m0: int
                 ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    """graph_stats.csv's row, graph_by_norm.csv's and outdegree.csv's rows of one layer-0 graph, and the in-degrees.

    ``adj`` holds the layer-0 links of each ID (-1 padded), ``reach`` whether
    a layer-0 search can reach the ID (from a point of a level above 0,
    ``reach0_upper.npy`` of the probe).
    """

    n = len(norms)
    valid = adj >= 0
    outdeg = valid.sum(1)
    src = np.repeat(np.arange(n), outdeg)
    dst = adj[valid].astype(np.int64)
    indeg = np.bincount(dst, minlength=n)
    # Reciprocity: the share of the links u -> v whose reverse v -> u exists.
    keys = np.sort(src * n + dst)
    reverse = dst * n + src
    found = np.searchsorted(keys, reverse)
    found = np.minimum(found, len(keys) - 1)
    reciprocity = float(np.mean(keys[found] == reverse)) if len(keys) else float("nan")
    ratio = norms[dst] / norms[src]
    top = np.sort(indeg)[::-1][: max(1, n // 100)].sum() / max(1, indeg.sum())
    stats = {
        "metric": metric, "points": n, "maxM0": max_m0,
        "outdeg_mean": float(outdeg.mean()), "outdeg_p10": float(np.percentile(outdeg, 10)),
        "outdeg_p50": float(np.percentile(outdeg, 50)), "outdeg_p90": float(np.percentile(outdeg, 90)),
        "frac_outdeg_le1": float(np.mean(outdeg <= 1)), "frac_outdeg_full": float(np.mean(outdeg == max_m0)),
        "indeg_max": int(indeg.max()), "indeg_p99": float(np.percentile(indeg, 99)),
        "frac_indeg_zero": float(np.mean(indeg == 0)), "share_in_links_top1pct": float(top),
        "spearman_indeg_norm": spearman(indeg, norms), "spearman_outdeg_norm": spearman(outdeg, norms),
        "frac_links_to_larger_norm": float(np.mean(ratio > 1)), "reciprocity": reciprocity,
        "frac_unreachable": float(1 - reach.mean()),
    }
    decile = norm_deciles(norms)
    by_norm = []
    for k in range(DECILES):
        m = decile == k
        if not m.any():  # fewer points than deciles (small inputs only)
            continue
        by_norm.append({"metric": metric, "norm_decile": k, "norm_low": float(norms[m].min()),
                        "norm_high": float(norms[m].max()), "outdeg_mean": float(outdeg[m].mean()),
                        "indeg_mean": float(indeg[m].mean()), "indeg_p50": float(np.median(indeg[m])),
                        "frac_indeg_zero": float(np.mean(indeg[m] == 0)),
                        "frac_unreachable": float(1 - reach[m].mean())})
    counts = np.bincount(outdeg, minlength=max_m0 + 1)
    hist = [{"metric": metric, "outdeg": d, "points": int(c)} for d, c in enumerate(counts)]
    return stats, by_norm, hist, indeg


def ceiling_row(metric: str, wid: str, sel: float, gt: np.ndarray, reach: np.ndarray, reach_entry: np.ndarray,
                indeg: np.ndarray, sample: np.ndarray) -> dict[str, Any]:
    """ceiling.csv's row: the GT's in-degree and reachability, and the recall ceiling.

    The ceiling of a query is the share of its GT that a layer-0 search can
    reach (``reach``: from some point of a level above 0, where the greedy
    descent through the upper layers ends); no ef can return the rest.
    ``recall_ceiling`` is its mean over every evaluated query,
    ``recall_ceiling_searched`` over the searched sample, and
    ``recall_ceiling_entry`` the mean with the reachability from the entry
    point alone (``reach_entry``), the start of most searches.
    """

    def ceiling(r: np.ndarray) -> np.ndarray:
        return np.array([r[g[g >= 0]].mean() for g in gt])

    per_query = ceiling(reach)
    ids = gt[gt >= 0]
    return {"metric": metric, "workload": wid, "selectivity": sel,
            "gt_indeg_mean": float(indeg[ids].mean()), "gt_frac_indeg_zero": float(np.mean(indeg[ids] == 0)),
            "gt_frac_unreachable": float(1 - reach[ids].mean()),
            "recall_ceiling": float(per_query.mean()), "recall_ceiling_searched": float(per_query[sample].mean()),
            "recall_ceiling_entry": float(ceiling(reach_entry).mean())}


def analyze_graphs(inputs: Inputs, work: Path, norms: np.ndarray, sample: np.ndarray, out: Path) -> None:
    stats, by_norm, hist, ceilings = [], [], [], []
    for metric in METRICS:
        d = work / "graphs" / metric
        info = json.loads((d / "graph.json").read_text())
        adj = np.load(d / "adj0.npy")
        reach = np.load(d / "reach0_upper.npy").astype(bool)
        reach_entry = np.load(d / "reach0.npy").astype(bool)
        if adj.shape[0] != len(norms):
            raise ValueError(f"{d}: {adj.shape[0]} points, the base has {len(norms)}")
        s, b, h, indeg = graph_tables(metric, adj, reach, norms, int(info["maxM0"]))
        build = json.loads((d / "build.json").read_text())
        s["frac_unreachable_entry"] = float(1 - reach_entry.mean())
        s.update({k: build[k] for k in ("M", "ef_construction", "seed", "build_threads", "build_time_sec")})
        stats.append(s)
        by_norm += b
        hist += h
        for wid, sel in inputs.workloads:
            gt = np.load(inputs.problems[metric] / "checkpoints" / f"s00_{wid}" / "gt.npy")
            ceilings.append(ceiling_row(metric, wid, sel, gt, reach, reach_entry, indeg, sample))
        log(f"graph {metric}: out-degree median {s['outdeg_p50']:g}, unreachable {s['frac_unreachable']:.3f}")
    write_csv(out / "graph_stats.csv", stats)
    write_csv(out / "graph_by_norm.csv", by_norm)
    write_csv(out / "outdegree.csv", hist)
    write_csv(out / "ceiling.csv", ceilings)


# ---------------------------------------------------------------------------
# Searches


def summarize_search(rows: list[dict[str, str]], metric: str, selectivity: dict[str, float]
                     ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """search_summary.csv's and search_at_target.csv's rows of one metric's probe search CSV."""

    groups: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[(r["workload"], int(r["ef"]))].append(r)
    summary = []
    for (wid, ef), group in groups.items():
        def col(name: str, group: list[dict[str, str]] = group) -> np.ndarray:
            return np.array([float(r[name]) for r in group])

        summary.append({"metric": metric, "workload": wid, "selectivity": selectivity[wid], "ef": ef,
                        "queries": len(group), "recall": float(col("recall").mean()), "ndis": float(col("ndis").mean()),
                        "filter_calls": float(col("filter_calls").mean()), "ms": float(col("ms").mean())})
    summary.sort(key=lambda r: (r["selectivity"], r["ef"]))
    at = []
    by_workload: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in summary:
        by_workload[r["workload"]].append(r)
    for wid, group in by_workload.items():
        entry: dict[str, Any] = {"metric": metric, "workload": wid, "selectivity": selectivity[wid],
                                 "max_recall": max(r["recall"] for r in group)}
        for target in TARGETS:
            hit = next((r for r in group if r["recall"] >= target), None)
            entry[f"ef@{target:g}"] = hit["ef"] if hit else ""
            entry[f"ndis@{target:g}"] = hit["ndis"] if hit else ""
        at.append(entry)
    return summary, at


def analyze_search(inputs: Inputs, work: Path, out: Path) -> dict[str, list[dict[str, Any]]]:
    selectivity = dict(inputs.workloads)
    summary, at = [], []
    for metric in METRICS:
        with (work / "search" / f"{metric}.csv").open(newline="") as f:
            s, a = summarize_search(list(csv.DictReader(f)), metric, selectivity)
        summary += s
        at += a
    write_csv(out / "search_summary.csv", summary)
    write_csv(out / "search_at_target.csv", at)
    return {m: [r for r in summary if r["metric"] == m] for m in METRICS}


def production_rows(inputs: Inputs, production_work: Path, summary: dict[str, list[dict[str, Any]]]
                    ) -> list[dict[str, Any]]:
    """production.csv's rows: the hnswlib point of each experiment's results, with the probe's at its ef.

    Empty when an experiment has no results on this machine or its results are
    of another problem.
    """

    rows = []
    for metric, e in inputs.experiments.items():
        results = production_work / e.name / "results" / "results.csv"
        if not results.is_file():
            log(f"no production results {results}: production.csv skips {metric}")
            continue
        with results.open(newline="") as f:
            points = [r for r in csv.DictReader(f) if r["method_name"] == METHOD and r["status"] == "ok"]
        if any(r["problem"] != inputs.problems[metric].name for r in points):
            log(f"{results}: of another problem than {inputs.problems[metric].name}: production.csv skips {metric}")
            continue
        probe = {(r["workload"], r["ef"]): r for r in summary[metric]}
        for r in points:
            ef = int(json.loads(r["search_params"])["ef_search"])
            p = probe.get((r["workload_id"], ef))
            rows.append({"metric": metric, "workload": r["workload_id"], "selectivity": float(r["selectivity_target"]),
                         "ef": ef, "recall": float(r["recall"]), "recall_tie": float(r["recall_tie"]),
                         "qps": float(r["qps"]), "probe_recall": p["recall"] if p else "",
                         "probe_ndis": p["ndis"] if p else ""})
    return rows


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", type=Path, required=True, help="the study's paths.yaml (studies/study_paths.py)")
    parser.add_argument("--queries", type=int, default=DEFAULT_QUERIES,
                        help=f"evaluated queries searched, a sample (default {DEFAULT_QUERIES})")
    parser.add_argument("--efs", default=",".join(str(e) for e in DEFAULT_EFS), help="ef grid of the searches")
    parser.add_argument("--threads", type=int, default=None, help="OpenMP threads of the searches (default: all)")
    parser.add_argument("--production-work", type=Path,
                        help="work directory holding the experiments' results (default: <work>/../.., the machine's)")
    args = parser.parse_args(argv)
    paths = load_paths(args.paths)
    work = paths.work
    efs = sorted({int(x) for x in args.efs.split(",")})
    if args.queries < 1 or not efs or efs[0] < 1:
        parser.error("--queries and every ef must be positive")
    inputs = Inputs(paths)
    work.mkdir(parents=True, exist_ok=True)
    probe = work / "probe"
    compile_probe(paths, probe)
    build_graphs(inputs, work, probe)
    sample = search_graphs(inputs, work, probe, args.queries, efs, args.threads)
    out = work / "analysis"
    base = load_base(inputs.dataset["base"])
    norms = base_norms(base)
    write_csv(out / "norms.csv", norm_table(norms))
    analyze_graphs(inputs, work, norms, sample, out)
    summary = analyze_search(inputs, work, out)
    production_work = args.production_work or work.parent.parent
    rows = production_rows(inputs, production_work, summary)
    if rows:
        write_csv(out / "production.csv", rows)
    analyze_gt(inputs, norms, base, out)
    (out / "inputs.json").write_text(json.dumps({
        "problems": {m: p.name for m, p in inputs.problems.items()}, "build": inputs.build,
        "searched_queries": len(sample), "efs": efs}, indent=1) + "\n")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
