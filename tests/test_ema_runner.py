"""Tests of the EMA runner.

The EMA runner needs the EMA sources (``python -m bfct_bench.fetch ema``) and,
for its k-means, the faiss library of BFCT's faiss fork. Set
BFCT_BENCH_BFCT_SOURCE to the directory that holds the fork (BFCT/ of the
project) and BFCT_BENCH_EMA_SOURCE to the EMA clone, and the runner is built with CMake into
a temporary directory once per session (this compiles faiss and takes
minutes). Set BFCT_BENCH_RUNNER_BUILD to an existing build directory configured
with BFCT_SOURCE_DIR and EMA_SOURCE_DIR to reuse it instead. Otherwise the
tests are skipped.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bfct_bench.evaluate import evaluate
from bfct_bench.problem import Problem
from bfct_bench.run import run
from synthetic import make_problem, put_label_outside, write_vectors
from test_bfct_runner import (
    check_build_host,
    check_failed_save,
    check_memory_fields,
    check_results,
    run_runner,
)
from test_dynamic import dynamic_config, mutation_only, replay_states
from test_generate import CONFIG, gen

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def ema_runner(tmp_path_factory) -> Path:
    build = os.environ.get("BFCT_BENCH_RUNNER_BUILD")
    if build is not None and (Path(build) / "ema" / "ema_runner").exists():
        return (Path(build) / "ema" / "ema_runner").resolve()
    bfct, ema = os.environ.get("BFCT_BENCH_BFCT_SOURCE"), os.environ.get("BFCT_BENCH_EMA_SOURCE")
    if bfct is None or ema is None:
        pytest.skip("set BFCT_BENCH_BFCT_SOURCE and BFCT_BENCH_EMA_SOURCE (or BFCT_BENCH_RUNNER_BUILD) "
                    "to test the EMA runner")
    if shutil.which("cmake") is None:
        pytest.skip("cmake is not available")
    build = str(tmp_path_factory.mktemp("ema_build"))
    subprocess.run(["cmake", "-S", str(PROJECT_ROOT / "runners"), "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    f"-DBFCT_SOURCE_DIR={bfct}", f"-DEMA_SOURCE_DIR={ema}"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", build, "-j", "--target", "ema_runner"], check=True, capture_output=True)
    return Path(build) / "ema" / "ema_runner"


# The synthetic problems have a few hundred to a few thousand IDs. An ef
# that large makes the results exact in these tests (up to ties). The first
# search set is a small one, as in the paper's sweeps.
EMA = {"name": "ema", "build": {"M": 8, "ef_construction": 40, "ft_bits": 16},
       "search": [{"ef": 5}, {"ef": 2000}]}


def ids_of(out: Path, cp: str, k: int) -> np.ndarray:
    return np.load(out / f"search/{cp}/{k}/ids.npy")


def summary_of(out: Path) -> dict:
    return json.loads((out / "summary.json").read_text())


def int_problem(root: Path, **kwargs):
    """The synthetic problem with the numeric attribute "score" in int32 (EMA holds integers only)."""

    return make_problem(root, score_dtype="int32", **kwargs)


# ---------------------------------------------------------------------------
# Static problems


@pytest.mark.parametrize("fmt,permute,label_any", [("fvecs", False, False), ("fvecs", True, False), ("u8bin", False, False),
                                                   ("npy", True, False), ("fvecs", False, True)])
def test_large_ef_is_exact(ema_runner, tmp_path, fmt, permute, label_any):
    # "A and (B or C)": two DNF terms, with label sets, ranges with non-integer
    # end points, and (edge workload) no label required, an empty interval list
    # and two intervals.
    syn = int_problem(tmp_path / "e", fmt=fmt, permute=permute, edge=True, label_any=label_any)
    proc = run_runner(ema_runner, syn, tmp_path / "out", EMA)
    assert proc.returncode == 0, proc.stderr
    summary = summary_of(tmp_path / "out")
    assert summary["status"] == "ok" and summary["index_source"] == "built"
    assert summary["vector_mode"] == ("float32" if fmt == "u8bin" else "native")
    assert summary["index_size_bytes"] > 0 and summary["build_peak_rss_bytes"] > 0
    # The kernel updates VmHWM lazily, and with this little memory VmHWM at the
    # end can lie below an earlier VmRSS; peak_rss_bytes takes the maximum.
    assert 0 < summary["search_rss_bytes"] <= summary["peak_rss_bytes"]
    check_memory_fields(summary)
    assert summary["aux_size_bytes"] == 0  # EMA keeps the attributes itself
    # EMA evaluates the conditions itself: no shared condition evaluator.
    assert summary["condition_index_build_sec"] is None and summary["condition_index_update_sec"] is None
    check_results(syn, tmp_path / "out", k=0, exhaustive=False)
    check_results(syn, tmp_path / "out", k=1, exhaustive=True)
    d = tmp_path / "out/search/s00_edge/1"
    assert not (d / "filter_ms.npy").exists() and not (d / "search_ms.npy").exists()
    stats = json.loads((d / "stats.json").read_text())
    # Every third edge query matches nothing (A has no interval): it is not searched.
    empty = list(range(1, syn.queries.shape[0], 3))
    assert stats["unsatisfiable_queries"] == len(empty)
    assert np.all(np.load(d / "ids.npy")[empty] == -1)
    rows = evaluate(syn.root, [tmp_path / "out"], tmp_path / "res")
    assert all(r["recall_tie"] == 1.0 for r in rows if r["search_params"] == '{"ef":2000}')


@pytest.mark.parametrize("label_any", [False, True])
def test_label_outside_the_label_space_fails(ema_runner, tmp_path, label_any):
    # EMA used to read such a label as matching nothing; it now fails as every runner does.
    syn = int_problem(tmp_path / "e", label_any=label_any)
    put_label_outside(syn, 6)
    proc = run_runner(ema_runner, syn, tmp_path / "out", EMA)
    assert proc.returncode != 0
    summary = summary_of(tmp_path / "out")
    assert summary["status"] == "failed" and "label 6 outside [0, 6)" in summary["error"]


def test_float_attributes_are_unsupported(ema_runner, tmp_path):
    syn = make_problem(tmp_path / "e")  # "score" is float32
    proc = run_runner(ema_runner, syn, tmp_path / "out", EMA)
    assert proc.returncode == 0
    summary = summary_of(tmp_path / "out")
    assert summary["status"] == "unsupported" and "integer attributes" in summary["error"]
    assert not (tmp_path / "out/search").exists()


def test_uint8_and_float32_files_give_the_same_ids(ema_runner, tmp_path):
    a = int_problem(tmp_path / "a", fmt="u8bin", seed=3)
    b = int_problem(tmp_path / "b", fmt="fbin", seed=3)
    for syn, out in ((a, tmp_path / "out_a"), (b, tmp_path / "out_b")):
        assert run_runner(ema_runner, syn, out, EMA).returncode == 0
    for cp in a.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "out_a", cp, k), ids_of(tmp_path / "out_b", cp, k))


def test_search_does_not_change_state(ema_runner, tmp_path):
    # Contract test: search-parameter sets A, B, A; the two runs of A return the same IDs.
    syn = int_problem(tmp_path / "e")
    a, b = EMA["search"]
    b = {**b, "ft_routing": False, "ef_top": 3}
    assert run_runner(ema_runner, syn, tmp_path / "out", {**EMA, "search": [a, b, a]}).returncode == 0
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "out", cp, 0), ids_of(tmp_path / "out", cp, 2))


def test_build_is_deterministic_and_follows_the_seed(ema_runner, tmp_path):
    # One build thread: the same seed gives the same index, byte for byte.
    syn = int_problem(tmp_path / "e", n=2000, dim=8)
    small = {**EMA, "search": [{"ef": 10}]}
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        cfg = {**small, "build": {**small["build"], "seed": seed}}
        assert run_runner(ema_runner, syn, tmp_path / name, cfg, "--index-out", str(tmp_path / f"idx_{name}")
                          ).returncode == 0
    index = {n: (tmp_path / f"idx_{n}/index.ema").read_bytes() for n in "abc"}
    assert index["a"] == index["b"] and index["a"] != index["c"]
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "a", cp, 0), ids_of(tmp_path / "b", cp, 0))


def test_saved_index_gives_the_same_results(ema_runner, tmp_path):
    syn = int_problem(tmp_path / "e", permute=True)
    assert run_runner(ema_runner, syn, tmp_path / "built", EMA, "--index-out", str(tmp_path / "idx")).returncode == 0
    proc = run_runner(ema_runner, syn, tmp_path / "loaded", EMA, "--index-in", str(tmp_path / "idx"))
    assert proc.returncode == 0, proc.stderr
    built, loaded = summary_of(tmp_path / "built"), summary_of(tmp_path / "loaded")
    assert loaded["index_source"] == "loaded" and loaded["load_time_sec"] is not None
    assert loaded["build_time_sec"] == built["build_time_sec"] and loaded["build_peak_rss_bytes"] is None
    assert loaded["index_size_bytes"] == built["index_size_bytes"]
    # The file leaves out the vectors (patch 0002); the loaded index takes
    # them from the base file by ID (here with a permuted ID-to-row map).
    assert (tmp_path / "idx/index.ema").stat().st_size == built["index_size_bytes"]
    assert run_runner(ema_runner, syn, tmp_path / "unsaved", EMA).returncode == 0
    assert summary_of(tmp_path / "unsaved")["index_size_bytes"] == built["index_size_bytes"]
    assert not list((tmp_path / "unsaved").glob(".index_size*"))
    for cp in syn.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "built", cp, k), ids_of(tmp_path / "loaded", cp, k))
    # An index built with other parameters is refused.
    for i, change in enumerate([{"M": 9}, {"ef_construction": 41}, {"ft_bits": 24}, {"edge_level_ft": False},
                                {"n_centroids": 7}, {"seed": 1}]):
        other = {**EMA, "build": {**EMA["build"], **change}}
        out = tmp_path / f"params{i}"
        assert run_runner(ema_runner, syn, out, other, "--index-in", str(tmp_path / "idx")).returncode != 0
        assert "index_params" in summary_of(out)["error"]
    # So is one built from another problem's input.
    syn2 = int_problem(tmp_path / "e2", seed=1)
    out = tmp_path / "other_input"
    assert run_runner(ema_runner, syn2, out, EMA, "--index-in", str(tmp_path / "idx")).returncode != 0
    assert "input_digest" in summary_of(out)["error"]
    # Loading checks the build host and index_env (runner.h).
    check_build_host(lambda out: run_runner(ema_runner, syn, out, EMA, "--index-in", str(tmp_path / "idx")),
                     tmp_path / "idx", tmp_path)


def test_node_level_markers(ema_runner, tmp_path):
    # The ablation layout (one marker per vector instead of per edge) answers
    # the same conditions.
    syn = int_problem(tmp_path / "e", edge=True)
    cfg = {**EMA, "build": {**EMA["build"], "edge_level_ft": False}}
    assert run_runner(ema_runner, syn, tmp_path / "out", cfg).returncode == 0
    check_results(syn, tmp_path / "out", k=0, exhaustive=False)
    check_results(syn, tmp_path / "out", k=1, exhaustive=False)


@pytest.mark.parametrize("config", [
    {**EMA, "build": {"index_type": "hnsw"}},
    {**EMA, "build": {"M": 1}},
    {**EMA, "build": {"M": 16.0}},
    {**EMA, "build": {"ft_bits": 12}},
    {**EMA, "build": {"ft_bits": 4096}},
    {**EMA, "build": {"edge_level_ft": 1}},
    {**EMA, "build": {"n_centroids": 0}},
    {**EMA, "build": {"n_centroids": 401}},  # more centroids than vectors
    {**EMA, "build": {"seed": -1}},
    {**EMA, "build": {"build_threads": 1.5}},
    {**EMA, "search": [{"ef_search": 4}]},
    {**EMA, "search": [{}]},  # ef is required
    {**EMA, "search": [{"ef": 4}]},  # below top_k
    {**EMA, "search": [{"ef": 10, "use_ft": "yes"}]},
    {**EMA, "search": [{"ef": 10, "ft_routing_min_deg": -1}]},
    {**EMA, "update": {"execution": "single", "maintenance": "auto"}},
    {**EMA, "update": {"execution": "single", "delete_maintenance": "auto"}},
    {**EMA, "update": {"execution": "batch", "delete_maintenance": "patch"}},  # the repair follows execution
])
def test_invalid_parameters_fail(ema_runner, tmp_path, config):
    syn = int_problem(tmp_path / "e")
    proc = run_runner(ema_runner, syn, tmp_path / "out", config)
    assert proc.returncode != 0
    assert summary_of(tmp_path / "out")["status"] == "failed"


def test_version(ema_runner):
    info = json.loads(subprocess.run([str(ema_runner), "--version"], capture_output=True, text=True,
                                     check=True).stdout)
    assert info["name"] == "ema" and len(info["index_version"]) == 16
    assert info["capabilities"]["save_index"] is True
    assert info["build"]["hnswlib_simd"] in ("sse", "avx", "avx512")


def test_run_script_index_cache(ema_runner, tmp_path):
    syn = int_problem(tmp_path / "e")
    config = tmp_path / "ema.json"
    config.write_text(json.dumps(EMA))
    quiet = {"sha_cache": None, "index_cache": tmp_path / "cache", "log": lambda *_: None}
    args = (ema_runner, syn.root, syn.base_path, syn.query_path, config)
    assert run(*args, tmp_path / "runs/a", **quiet)["status"] == "ok"
    assert run(*args, tmp_path / "runs/b", **quiet)["status"] == "ok"
    assert json.loads((tmp_path / "runs/b/run_info.json").read_text())["index_cache"]["state"] == "hit"
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "runs/a", cp, 0), ids_of(tmp_path / "runs/b", cp, 0))


# ---------------------------------------------------------------------------
# Generated problems: labels


def label_config(cardinality: int) -> dict:
    cfg = copy.deepcopy(CONFIG)
    cfg["attributes"] = [
        {"name": "tag", "kind": "label", "cardinality": cardinality, "distribution": "frequency_groups",
         "frequencies": [0.5, 0.2, 0.05]},
        {"name": "price", "kind": "numeric", "dtype": "int32", "distribution": "uniform", "min": 0, "max": 999},
    ]
    cfg["predicates"] = [{"id": "A", "attribute": "tag"}, {"id": "B", "attribute": "price"}]
    cfg["selectivities"] = [0.1, 0.02]
    return cfg


@pytest.mark.parametrize("cardinality,ft_bits", [(100, 256), (100, 32)])
def test_labels_beyond_32_and_shared_marker_slots(ema_runner, ground_truth_tool, tmp_path, cardinality, ft_bits):
    # Labels 32 and above exercise the whole label bit set of EMA's exact check
    # (the patched SIMD check); with fewer marker bits than labels, labels
    # share Edge Marker slots.
    out_dir, base_path, query_path = gen(tmp_path, ground_truth_tool, label_config(cardinality))
    exp = Problem(out_dir)
    config = {"name": "ema", "build": {"M": 8, "ef_construction": 40, "ft_bits": ft_bits},
              "search": [{"ef": 10}, {"ef": 2000}]}
    path = tmp_path / "ema.json"
    path.write_text(json.dumps(config))
    out = tmp_path / "runs/ema"
    assert run(ema_runner, out_dir, base_path, query_path, path, out, sha_cache=None, log=lambda *_: None)["status"] == "ok"
    all_ids = np.arange(exp.dataset["base"]["count"])
    labels_seen = set()
    for op in exp.search_ops:
        conds = exp.conditions(op["workload"])
        for k in (0, 1):
            ids = ids_of(out, op["checkpoint"], k)
            for j, q in enumerate(exp.query_rows(op["checkpoint"])):
                got = ids[j][ids[j] >= 0]
                assert np.all(conds[q].matches(all_ids, exp.predicates, exp.attributes)[got])
                labels_seen.update(conds[q].values["A"]["labels"])
    assert max(labels_seen) >= 32
    rows = evaluate(out_dir, [out], tmp_path / "res")
    assert all(r["recall_tie"] == 1.0 for r in rows if r["search_params"] == '{"ef":2000}')


# ---------------------------------------------------------------------------
# Hand-written range problems: no false negatives from the Edge Markers


def write_range_problem(root: Path, vectors: np.ndarray, values: np.ndarray, queries: np.ndarray, count: int,
                           workloads: dict[str, list[list[float]]], insert: int = 0) -> SimpleNamespace:
    """A problem over one int32 attribute "v" and one range predicate "A".

    IDs [0, count) are built; with ``insert``, the next ``insert`` IDs are
    inserted in stage 1. Every workload (one interval per query) is searched
    at the last stage.
    """

    root.mkdir(parents=True)
    base_path, query_path = root.parent / f"{root.name}_base.fvecs", root.parent / f"{root.name}_query.fvecs"
    write_vectors(base_path, vectors, "fvecs")
    write_vectors(query_path, queries, "fvecs")
    (root / "attributes").mkdir()
    np.save(root / "attributes/v.npy", values.astype(np.int32))
    ops = [{"op": "build", "op_id": "build", "stage": 0, "count": count, "input_digest": "none"}]
    stage = 0
    if insert:
        stage = 1
        ops.append({"op": "insert", "op_id": "insert_s1", "stage": 1, "first_id": count, "count": insert})
    for w, intervals in workloads.items():
        (root / f"workloads/{w}").mkdir(parents=True)
        (root / f"workloads/{w}/filters.jsonl").write_text(
            "".join(json.dumps({"A": {"intervals": [iv]}}) + "\n" for iv in intervals))
        cp = f"s{stage}_{w}"
        ops.append({"op": "search", "op_id": f"search_{cp}", "stage": stage, "checkpoint": cp, "workload": w})
    (root / "ops.jsonl").write_text("".join(json.dumps(op) + "\n" for op in ops))
    n, d = vectors.shape
    manifest = {
        "format_version": 1, "name": root.name,
        "dataset": {"name": "synthetic", "metric": "l2",
                    "base": {"format": "fvecs", "dtype": "float32", "count": n, "dim": d},
                    "query": {"format": "fvecs", "dtype": "float32", "count": queries.shape[0], "dim": d}},
        "top_k": 10,
        "attributes": [{"name": "v", "kind": "numeric", "dtype": "int32", "min": int(values.min()),
                        "max": int(values.max())}],
        "predicates": {"A": {"attribute": "v", "kind": "range"}},
        "expression": "A",
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return SimpleNamespace(root=root, base_path=base_path, query_path=query_path, stage=stage)


def range_recall(out: Path, vectors, values, queries, cp: str, known: int, intervals, k: int = 0) -> float:
    """Mean recall@10 against brute force over the known IDs (distances have no ties)."""

    ids = ids_of(out, cp, k)
    recalls = []
    for j, (lo, hi) in enumerate(intervals):
        match = np.flatnonzero((values[:known] >= lo) & (values[:known] <= hi))
        got = ids[j][ids[j] >= 0]
        assert set(got.tolist()) <= set(match.tolist()), "an ID outside the range"
        if match.size == 0:
            continue
        dist = np.sum((vectors[match].astype(np.float64) - queries[j]) ** 2, axis=1)
        truth = match[np.argsort(dist)[:10]]
        recalls.append(len(set(got.tolist()) & set(truth.tolist())) / truth.size)
    return float(np.mean(recalls))


def test_narrow_ranges_have_no_edge_marker_false_negatives(ema_runner, tmp_path):
    # A regression test for Edge Marker buckets that dropped matching vectors:
    # ranges of width 1 and 5 (narrower than a marker bucket) and the top
    # bucket of the codebook. 2000 vectors, values 0..999, 128 marker bits.
    rng = np.random.default_rng(5)
    n, nq = 2000, 40
    vectors = rng.standard_normal((n, 8)).astype(np.float32)
    values = rng.integers(0, 1000, n).astype(np.int32)
    queries = rng.standard_normal((nq, 8)).astype(np.float32)
    lows = rng.integers(0, 995, nq)
    workloads = {"width1": [[float(v), float(v)] for v in values[rng.integers(0, n, nq)]],
                 "width5": [[float(lo), float(lo + 4)] for lo in lows],
                 "top": [[990.0, 999.0]] * nq}
    syn = write_range_problem(tmp_path / "e", vectors, values, queries, n, workloads)
    config = {"name": "ema", "build": {"M": 16, "ef_construction": 200, "ft_bits": 128},
              "search": [{"ef": 256}]}
    proc = run_runner(ema_runner, syn, tmp_path / "out", config)
    assert proc.returncode == 0, proc.stderr
    for w, intervals in workloads.items():
        assert range_recall(tmp_path / "out", vectors, values, queries, f"s0_{w}", n, intervals) >= 0.95, w


def test_values_outside_the_build_range_reach_the_end_buckets(ema_runner, tmp_path):
    # Inserted values above and below the values of the build fall into the
    # codebook's end buckets; narrow ranges over them, and ranges across the
    # build range's ends, find them.
    rng = np.random.default_rng(6)
    n0, n_up, n_down, nq = 2000, 150, 150, 40
    n = n0 + n_up + n_down
    vectors = rng.standard_normal((n, 8)).astype(np.float32)
    values = np.concatenate([rng.integers(0, 1000, n0), rng.integers(1000, 1100, n_up),
                             rng.integers(-100, 0, n_down)]).astype(np.int32)
    queries = rng.standard_normal((nq, 8)).astype(np.float32)
    workloads = {"above": [[float(lo), float(lo + 2)] for lo in rng.integers(1000, 1098, nq)],
                 "below": [[float(lo), float(lo + 2)] for lo in rng.integers(-100, -2, nq)],
                 "across_top": [[990.0, 1005.0]] * nq,
                 "across_bottom": [[-5.0, 3.0]] * nq}
    syn = write_range_problem(tmp_path / "e", vectors, values, queries, n0, workloads, insert=n_up + n_down)
    for execution in ("single", "batch"):
        config = {"name": "ema", "build": {"M": 16, "ef_construction": 200, "ft_bits": 128},
                  "search": [{"ef": 256}], "update": {"execution": execution}}
        out = tmp_path / f"out_{execution}"
        proc = run_runner(ema_runner, syn, out, config)
        assert proc.returncode == 0, proc.stderr
        for w, intervals in workloads.items():
            assert range_recall(out, vectors, values, queries, f"s1_{w}", n, intervals) >= 0.95, (execution, w)


# ---------------------------------------------------------------------------
# Dynamic problems (generated with the configs of test_dynamic.py, with
# the numeric attribute "score" in int32)


def ema_dynamic_config(operation: str) -> dict:
    cfg = dynamic_config(operation)
    score = next(a for a in cfg["attributes"] if a["name"] == "score")
    score.update({"dtype": "int32", "min": 0, "max": 999})
    return cfg


def run_dynamic(ema_runner, tmp_path, ground_truth_tool, operation, config, name="ema", cfg=None, **run_args):
    exp_dir = tmp_path / f"exp_{operation}"
    if not exp_dir.exists():
        gen(tmp_path, ground_truth_tool, cfg or ema_dynamic_config(operation), name=exp_dir.name)
    base_path, query_path = tmp_path / "data_fvecs/base.fvecs", tmp_path / "data_fvecs/query.fvecs"
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config))
    out = tmp_path / f"runs/{name}"
    assert run(ema_runner, exp_dir, base_path, query_path, path, out, sha_cache=None, log=lambda *_: None,
               **run_args)["status"] == "ok", (out / "runner.log").read_text()
    return Problem(exp_dir), out


@pytest.mark.parametrize("operation", ["insert", "delete", "update_attr"])
@pytest.mark.parametrize("execution", ["single", "batch"])
def test_ema_follows_the_updates(ema_runner, ground_truth_tool, tmp_path, operation, execution):
    a, b = EMA["search"]
    # Search sets A, B, A at every checkpoint: the contract test after updates.
    config = {**EMA, "search": [a, b, a], "update": {"execution": execution}}
    exp, out = run_dynamic(ema_runner, tmp_path, ground_truth_tool, operation, config)
    all_ids = np.arange(exp.dataset["base"]["count"])
    for op, live, attrs in replay_states(exp):
        cp = op["checkpoint"]
        conds = exp.conditions(op["workload"])
        ids = [ids_of(out, cp, k) for k in range(3)]
        assert np.array_equal(ids[0], ids[2])
        for j, q in enumerate(exp.query_rows(cp)):
            for k in (0, 1):
                got = ids[k][j][ids[k][j] >= 0]
                mask = conds[q].matches(all_ids, exp.predicates, attrs) & live
                assert np.all(mask[got]), f"{cp}: an ID that is deleted or does not match the current condition"
    rows = evaluate(exp.root, [out], tmp_path / "res")
    # The large-ef search set finds the ground truth at every stage, except
    # that single updateAttrByLabel refreshes only the markers of the edges
    # found from the vector's own neighbour list (upstream's documented
    # limitation), so some updated vectors can be missed.
    # A batch delete (deleteItems) repairs the graph locally, from a
    # construction-width search around each deleted vector; in this tiny
    # graph (M 8, ef_construction 40) some live vectors become unreachable.
    # With a larger graph the recall stays near 1 (test_batch_delete_repairs_the_graph).
    recalls = [r["recall_tie"] for r in rows if r["search_params"] == '{"ef":2000}']
    if operation == "update_attr" and execution == "single":
        assert min(recalls) >= 0.9
    elif operation == "delete" and execution == "batch":
        assert min(recalls) >= 0.85
    else:
        assert all(r == 1.0 for r in recalls)
    for op in exp.update_ops:
        summary = json.loads((out / f"updates/{op['op_id']}/summary.json").read_text())
        assert summary["execution"] == execution and summary["condition_index_seconds"] is None
        n_samples = op["count"] if execution == "single" else 1
        assert np.load(out / f"updates/{op['op_id']}/seconds.npy").shape == (n_samples,)
    last = json.loads((out / f"updates/{exp.update_ops[-1]['op_id']}/summary.json").read_text())
    if operation == "insert":
        assert last["stats"]["ntotal"] == exp.update_ops[-1]["first_id"] + exp.update_ops[-1]["count"]
    if operation == "delete":
        assert last["stats"]["deleted"] == sum(op["count"] for op in exp.update_ops)


def test_loaded_index_takes_inserts_as_a_built_one(ema_runner, ground_truth_tool, tmp_path):
    # Inserts into a loaded index give the same results as into a fresh build.
    cache = tmp_path / "cache"
    exp, a = run_dynamic(ema_runner, tmp_path, ground_truth_tool, "insert", EMA, name="a", index_cache=cache)
    _, b = run_dynamic(ema_runner, tmp_path, ground_truth_tool, "insert", EMA, name="b", index_cache=cache)
    assert json.loads((b / "run_info.json").read_text())["index_cache"]["state"] == "hit"
    for op in exp.search_ops:
        for k in (0, 1):
            assert np.array_equal(ids_of(a, op["checkpoint"], k), ids_of(b, op["checkpoint"], k))


@pytest.mark.parametrize("operation", ["delete", "update_attr"])
def test_loaded_index_takes_updates_as_a_built_one(ema_runner, ground_truth_tool, tmp_path, operation):
    cache = tmp_path / "cache"
    config = {**EMA, "update": {"execution": "batch"}}
    exp, a = run_dynamic(ema_runner, tmp_path, ground_truth_tool, operation, config, name="a", index_cache=cache)
    _, b = run_dynamic(ema_runner, tmp_path, ground_truth_tool, operation, config, name="b", index_cache=cache)
    assert json.loads((b / "run_info.json").read_text())["index_cache"]["state"] == "hit"
    for op in exp.search_ops:
        for k in (0, 1):
            assert np.array_equal(ids_of(a, op["checkpoint"], k), ids_of(b, op["checkpoint"], k))


def test_batch_delete_repairs_the_graph(ema_runner, ground_truth_tool, tmp_path):
    # A batch delete is one deleteItems call (upstream's delete_items), which
    # repairs the graph as it deletes; a single delete (markDelete) does not
    # repair. A loaded index is repaired as a built one.
    # A larger graph than EMA's, so that the local repair keeps nearly every
    # live vector reachable (see test_ema_follows_the_updates).
    cache = tmp_path / "cache"
    build = {**EMA["build"], "M": 16, "ef_construction": 200}
    config = {**EMA, "build": build, "update": {"execution": "batch"}}
    exp, one = run_dynamic(ema_runner, tmp_path, ground_truth_tool, "delete", config, name="one", index_cache=cache)
    _, loaded = run_dynamic(ema_runner, tmp_path, ground_truth_tool, "delete", config, name="loaded",
                            index_cache=cache)
    assert json.loads((loaded / "run_info.json").read_text())["index_cache"]["state"] == "hit"
    single = {**EMA, "build": build, "update": {"execution": "single"}}
    _, none = run_dynamic(ema_runner, tmp_path, ground_truth_tool, "delete", single, name="none")
    all_ids = np.arange(exp.dataset["base"]["count"])
    repaired = False
    for op, live, attrs in replay_states(exp):
        cp = op["checkpoint"]
        conds = exp.conditions(op["workload"])
        for k in (0, 1):
            ids = ids_of(one, cp, k)
            assert np.array_equal(ids, ids_of(loaded, cp, k))
            for j, q in enumerate(exp.query_rows(cp)):
                got = ids[j][ids[j] >= 0]
                assert np.all((conds[q].matches(all_ids, exp.predicates, attrs) & live)[got])
            repaired |= not np.array_equal(ids, ids_of(none, cp, k))
    assert repaired, "the repair changed no result"
    rows = evaluate(exp.root, [one], tmp_path / "res")
    # deleteItems' repair (and its marker cleanup) is a heuristic: a few
    # ground truth IDs can be missed even with ef above the ID count.
    assert all(r["recall_tie"] >= 0.95 for r in rows if r["search_params"] == '{"ef":2000}')
    for op in exp.update_ops:
        summary = json.loads((one / f"updates/{op['op_id']}/summary.json").read_text())
        stats = summary["stats"]
        assert summary["extra_seconds"] == 0 and stats["deleted"] == stats["ntotal"] - stats["live_count"]
        assert stats["repair"]["incoming_edges_repaired"] > 0 and stats["repair"]["scrubbed_edges"] >= 0
        seconds = np.load(one / f"updates/{op['op_id']}/seconds.npy")
        assert seconds.shape == (1,) and summary["operation_seconds"] == pytest.approx(seconds[0] * op["count"])
        plain = json.loads((none / f"updates/{op['op_id']}/summary.json").read_text())
        assert plain["extra_seconds"] == 0 and "repair" not in plain["stats"]


def test_ema_mutation_only(ema_runner, ground_truth_tool, tmp_path):
    cfg = mutation_only(ema_dynamic_config("update_attr"))
    exp, out = run_dynamic(ema_runner, tmp_path, ground_truth_tool, "update_attr", {**EMA, "search": []}, cfg=cfg)
    assert not (out / "search").exists() and len(exp.update_ops) == len(list((out / "updates").iterdir()))


def test_insert_must_continue_the_known_ids(ema_runner, tmp_path):
    syn = int_problem(tmp_path / "e", extra_ops=[{"op": "insert", "op_id": "ins", "stage": 1,
                                                     "first_id": 399, "count": 1}])
    proc = run_runner(ema_runner, syn, tmp_path / "out", EMA)
    assert proc.returncode != 0
    summary = summary_of(tmp_path / "out")
    assert summary["status"] == "failed" and "first_id must equal" in summary["error"]


def test_failed_save_is_reported(ema_runner, tmp_path):
    syn = int_problem(tmp_path / "e")
    check_failed_save(lambda out, idx: run_runner(ema_runner, syn, out, EMA, "--index-out", str(idx)),
                      tmp_path, "index.ema")
