"""Tests of the iRangeGraph runner.

The runner compiles the patched iRangeGraph sources. Fetch them with
``python -m bfct_bench.fetch irangegraph`` and set BFCT_BENCH_IRANGEGRAPH_SOURCE
to the clone, and the runner is built with CMake into a temporary directory
once per session. Set BFCT_BENCH_RUNNER_BUILD to an existing build directory
configured with IRANGEGRAPH_SOURCE_DIR to reuse it instead. Without either,
the tests are skipped.

iRangeGraph supports only one range predicate, so most tests run on
problems generated with one numeric attribute (the generator's own range
predicate), not on the three-predicate problems of synthetic.py.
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
from bfct_bench.generate import generate
from bfct_bench.problem import Problem, load_vectors
from bfct_bench.run import run
from synthetic import make_problem, write_vectors
from test_bfct_runner import check_build_host, check_failed_save, run_runner
from test_generate import write_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def irangegraph_runner(tmp_path_factory) -> Path:
    build = os.environ.get("BFCT_BENCH_RUNNER_BUILD")
    if build is not None and (Path(build) / "irangegraph" / "irangegraph_runner").exists():
        return (Path(build) / "irangegraph" / "irangegraph_runner").resolve()
    source = os.environ.get("BFCT_BENCH_IRANGEGRAPH_SOURCE")
    if source is None:
        pytest.skip("set BFCT_BENCH_IRANGEGRAPH_SOURCE (or BFCT_BENCH_RUNNER_BUILD) to test the iRangeGraph runner")
    if shutil.which("cmake") is None:
        pytest.skip("cmake is not available")
    build = str(tmp_path_factory.mktemp("irangegraph_build"))
    subprocess.run(["cmake", "-S", str(PROJECT_ROOT / "runners"), "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    f"-DIRANGEGRAPH_SOURCE_DIR={source}"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", build, "-j", "--target", "irangegraph_runner"], check=True,
                   capture_output=True)
    return Path(build) / "irangegraph" / "irangegraph_runner"


# One range predicate on an integer attribute with many equal values (a normal
# distribution over 0..99 for 2000 vectors), so that the mapping of value
# intervals to positions meets ties at both ends.
RANGE_CONFIG = {
    "name": "irg_test",
    "seed": 11,
    "dataset": {"name": "synthetic", "metric": "l2"},
    "top_k": 5,
    "attributes": [
        {"name": "price", "kind": "numeric", "dtype": "int32", "distribution": "normal", "mean": 50,
         "stddev": 20, "min": 0, "max": 99},
        {"name": "score", "kind": "numeric", "dtype": "float32", "distribution": "uniform", "min": 0.0,
         "max": 10.0},
    ],
    "predicates": [{"id": "A", "attribute": "price"}],
    "selectivities": [0.5, 0.1, 0.01],
}

# The problems have 2000 IDs. An ef_search above that keeps every visited
# vector as a candidate, and an edge_limit far above M takes every neighbour
# inside the query range from every level, so the search visits the whole
# range: the results are exact (up to ties). The first search set is a small
# one, as in the paper's sweeps.
IRG = {"name": "irangegraph", "build": {"M": 8, "ef_construction": 40},
       "search": [{"ef_search": 8}, {"ef_search": 4000, "edge_limit": 1000}]}
EXHAUSTIVE = '{"edge_limit":1000,"ef_search":4000}'


def make_dataset(root: Path, fmt: str, n: int = 2000, nq: int = 20, dim: int = 8) -> tuple[Path, Path]:
    """Integer-valued vectors (0..15), nearly all distinct, with many equal distances.

    The dataset of test_generate.py has only 256 distinct vectors. iRangeGraph
    prunes neighbour lists as HNSW does, which leaves identical vectors poorly
    connected, so on that data even an exhaustive search parameter can miss
    vectors of a range: a property of the method that these tests do not check.
    """

    rng = np.random.default_rng(5)
    dtype = "uint8" if fmt in ("bvecs", "u8bin") else "float32"
    root.mkdir(parents=True, exist_ok=True)
    base_path, query_path = root / f"base.{fmt}", root / f"query.{fmt}"
    write_vectors(base_path, rng.integers(0, 16, size=(n, dim)).astype(dtype), fmt)
    write_vectors(query_path, rng.integers(0, 16, size=(nq, dim)).astype(dtype), fmt)
    return base_path, query_path


def gen(tmp_path: Path, tool: Path, cfg: dict, fmt: str = "fvecs", name: str = "exp") -> tuple[Path, Path, Path]:
    """Generate a problem over make_dataset's vectors (as test_generate.gen does over its own)."""

    base_path, query_path = make_dataset(tmp_path / f"data_{fmt}", fmt)
    out = generate(write_config(tmp_path / f"{name}.yaml", cfg), base_path, query_path, tmp_path / name, tool,
                   threads=2, sha_cache=None, log=lambda _: None)
    return out, base_path, query_path


def range_problem(tmp_path: Path, tool: Path, *, attribute: str = "price", fmt: str = "fvecs",
                     name: str = "exp") -> SimpleNamespace:
    cfg = copy.deepcopy(RANGE_CONFIG)
    cfg["predicates"] = [{"id": "A", "attribute": attribute}]
    root, base_path, query_path = gen(tmp_path, tool, cfg, fmt=fmt, name=name)
    return SimpleNamespace(root=root, base_path=base_path, query_path=query_path, fmt=fmt)


def ids_of(out: Path, cp: str, k: int) -> np.ndarray:
    return np.load(out / f"search/{cp}/{k}/ids.npy")


def summary_of(out: Path) -> dict:
    return json.loads((out / "summary.json").read_text())


def check_against_brute_force(exp_ns: SimpleNamespace, out: Path, k: int, exhaustive: bool) -> None:
    """Returned IDs match the condition; with `exhaustive`, their distances are the k nearest ones."""

    exp = Problem(exp_ns.root)
    base = load_vectors(exp_ns.base_path, exp_ns.fmt).astype(np.float64)
    queries = load_vectors(exp_ns.query_path, exp_ns.fmt).astype(np.float64)
    if exp.id_to_row is not None:
        base = base[exp.id_to_row]
    all_ids = np.arange(base.shape[0])
    for op in exp.search_ops:
        conds = exp.conditions(op["workload"])
        ids = ids_of(out, op["checkpoint"], k)
        for j, q in enumerate(exp.query_rows(op["checkpoint"])):
            mask = conds[q].matches(all_ids, exp.predicates, exp.attributes)
            row = ids[j]
            got = row[row >= 0]
            assert len(set(got.tolist())) == got.size, "duplicate IDs"
            assert np.all(mask[got]), "an ID that does not match the condition"
            assert np.all(row[got.size:] == -1), "padding must follow the results"
            d = np.sum((base[got] - queries[q]) ** 2, axis=1)
            assert np.all(np.diff(d) >= 0), "results must be nearest first"
            if exhaustive:
                want = np.sort(np.sum((base[mask] - queries[q]) ** 2, axis=1))[: exp.top_k]
                assert np.array_equal(d, want), f"{op['checkpoint']} query {q}"


def rewrite_filters(root: Path, workload: str, intervals: list[list]) -> None:
    """Replace the conditions of a workload, one interval list per query row (cycled)."""

    path = root / f"workloads/{workload}/filters.jsonl"
    n = len(path.read_text().splitlines())
    path.write_text("".join(json.dumps({"A": {"intervals": intervals[i % len(intervals)]}}) + "\n"
                            for i in range(n)))


@pytest.mark.parametrize("attribute,fmt", [("price", "fvecs"), ("score", "fvecs"), ("price", "u8bin"),
                                           ("price", "npy")])
def test_large_search_is_exact(irangegraph_runner, ground_truth_tool, tmp_path, attribute, fmt):
    e = range_problem(tmp_path, ground_truth_tool, attribute=attribute, fmt=fmt)
    out = tmp_path / "out"
    proc = run_runner(irangegraph_runner, e, out, IRG)
    assert proc.returncode == 0, proc.stderr
    summary = summary_of(out)
    assert summary["status"] == "ok" and summary["index_source"] == "built"
    assert summary["vector_mode"] == ("float32" if fmt == "u8bin" else "native")
    assert summary["index_size_bytes"] > 0 and summary["build_peak_rss_bytes"] > 0
    # Not compared with peak_rss_bytes: at these few MB, VmRSS and VmHWM are
    # within the kernel's per-CPU counting error of each other, and the build
    # threads make that error show.
    assert summary["search_rss_bytes"] > 0 and summary["peak_rss_bytes"] > 0
    assert summary["post_build_rss_bytes"] > 0
    # The IDs and values in attribute order the runner keeps: 16 bytes per ID.
    assert summary["aux_size_bytes"] == 16 * Problem(e.root).ops[0]["count"]
    # The shared condition evaluator is not used.
    assert summary["condition_index_build_sec"] is None and summary["condition_index_bytes"] is None
    assert summary["condition_index_update_sec"] is None
    assert summary["environment"]["build_threads"] == 1
    # The scratch files are removed before the searches.
    assert sorted(p.name for p in out.iterdir()) == ["progress.jsonl", "search", "summary.json"]
    check_against_brute_force(e, out, k=0, exhaustive=False)
    check_against_brute_force(e, out, k=1, exhaustive=True)
    rows = evaluate(e.root, [out], tmp_path / "res")
    assert all(r["recall_tie"] == 1.0 for r in rows if r["search_params"] == EXHAUSTIVE)
    # No separate condition evaluation time.
    assert all(r["filter_time_mean_ms"] is None for r in rows)


def test_value_intervals_map_to_positions(irangegraph_runner, ground_truth_tool, tmp_path):
    # Hand-written intervals at the edges of the value-to-position mapping:
    # endpoints equal to attribute values (ties at both ends), a single value,
    # the whole range, values outside the range, an interval between two
    # values, and an empty interval list.
    e = range_problem(tmp_path, ground_truth_tool)
    price = Problem(e.root).attributes.numeric["price"]
    v = int(np.median(price))
    cases = [[[v, v]], [[v - 5, v + 5]], [[0, 99]], [[-10.0, 1e9]], [[500, 600]], [[v + 0.25, v + 0.75]], [],
             [[float(price.min()), float(price.min())]], [[float(price.max()), float(price.max())]]]
    workload = Problem(e.root).search_ops[0]["workload"]
    rewrite_filters(e.root, workload, cases)
    out = tmp_path / "out"
    proc = run_runner(irangegraph_runner, e, out, IRG)
    assert proc.returncode == 0, proc.stderr
    check_against_brute_force(e, out, k=1, exhaustive=True)
    cp = Problem(e.root).search_ops[0]["checkpoint"]
    d = out / f"search/{cp}/1"
    stats = json.loads((d / "stats.json").read_text())
    nq = np.load(d / "ids.npy").shape[0]
    # The cases that match nothing (500..600, between two integers, empty) are not searched.
    empty = [i for i in range(nq) if i % len(cases) in (4, 5, 6)]
    assert stats["unsatisfiable_queries"] == len(empty)
    # The mapping to positions and the search are timed together.
    assert not (d / "filter_ms.npy").exists() and not (d / "search_ms.npy").exists()
    assert np.all(np.load(d / "latency_ms.npy") >= 0)
    assert np.all(np.load(d / "ids.npy")[empty] == -1)


def test_uint8_and_float32_files_give_the_same_ids(irangegraph_runner, ground_truth_tool, tmp_path):
    a = range_problem(tmp_path / "a", ground_truth_tool, fmt="u8bin")
    b = range_problem(tmp_path / "b", ground_truth_tool, fmt="fbin")
    for e, out in ((a, tmp_path / "out_a"), (b, tmp_path / "out_b")):
        assert run_runner(irangegraph_runner, e, out, IRG).returncode == 0
    for op in Problem(a.root).search_ops:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "out_a", op["checkpoint"], k),
                                  ids_of(tmp_path / "out_b", op["checkpoint"], k))


def test_search_does_not_change_state(irangegraph_runner, ground_truth_tool, tmp_path):
    # Contract test: search-parameter sets A, B, A; the two runs of A return the same IDs.
    e = range_problem(tmp_path, ground_truth_tool)
    a, b = IRG["search"]
    assert run_runner(irangegraph_runner, e, tmp_path / "out", {**IRG, "search": [a, b, a]}).returncode == 0
    for op in Problem(e.root).search_ops:
        assert np.array_equal(ids_of(tmp_path / "out", op["checkpoint"], 0),
                              ids_of(tmp_path / "out", op["checkpoint"], 2))


def test_build_is_deterministic_and_follows_the_seed(irangegraph_runner, ground_truth_tool, tmp_path):
    # The same seed gives the same neighbour lists, byte for byte, with one
    # build thread and with several (patch 0001 seeds every tree node from the
    # seed and the node); another seed gives other lists.
    e = range_problem(tmp_path, ground_truth_tool)
    small = {**IRG, "search": [{"ef_search": 8}]}
    runs = {"a": (1, 1), "b": (1, 1), "c": (1, 4), "d": (1, 0), "e": (2, 1)}
    for name, (seed, threads) in runs.items():
        cfg = {**small, "build": {**small["build"], "seed": seed, "build_threads": threads}}
        proc = run_runner(irangegraph_runner, e, tmp_path / name, cfg, "--index-out", str(tmp_path / f"idx_{name}"))
        assert proc.returncode == 0, proc.stderr
    assert summary_of(tmp_path / "c")["environment"]["build_threads"] == 4
    edges = {n: (tmp_path / f"idx_{n}/edges.bin").read_bytes() for n in runs}
    assert edges["a"] == edges["b"] == edges["c"] == edges["d"]
    assert edges["a"] != edges["e"]
    for op in Problem(e.root).search_ops:
        ids = {n: ids_of(tmp_path / n, op["checkpoint"], 0) for n in runs}
        assert np.array_equal(ids["a"], ids["b"]) and np.array_equal(ids["a"], ids["c"])


def test_saved_index_gives_the_same_results(irangegraph_runner, ground_truth_tool, tmp_path):
    e = range_problem(tmp_path, ground_truth_tool)
    proc = run_runner(irangegraph_runner, e, tmp_path / "built", IRG, "--index-out", str(tmp_path / "idx"))
    assert proc.returncode == 0, proc.stderr
    proc = run_runner(irangegraph_runner, e, tmp_path / "loaded", IRG, "--index-in", str(tmp_path / "idx"))
    assert proc.returncode == 0, proc.stderr
    built, loaded = summary_of(tmp_path / "built"), summary_of(tmp_path / "loaded")
    assert loaded["index_source"] == "loaded" and loaded["load_time_sec"] is not None
    assert loaded["build_time_sec"] == built["build_time_sec"] and loaded["build_peak_rss_bytes"] is None
    assert loaded["index_size_bytes"] == built["index_size_bytes"]
    # The saved index holds the neighbour lists only, not the vectors.
    assert sorted(p.name for p in (tmp_path / "idx").iterdir()) == ["edges.bin", "index_info.json"]
    assert (tmp_path / "idx/edges.bin").stat().st_size == built["index_size_bytes"]
    for op in Problem(e.root).search_ops:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "built", op["checkpoint"], k),
                                  ids_of(tmp_path / "loaded", op["checkpoint"], k))
    # An index built with other parameters is refused; build_threads is not compared.
    for i, change in enumerate([{"M": 9}, {"ef_construction": 41}, {"seed": 1}]):
        other = {**IRG, "build": {**IRG["build"], **change}}
        out = tmp_path / f"params{i}"
        assert run_runner(irangegraph_runner, e, out, other, "--index-in", str(tmp_path / "idx")).returncode != 0
        assert "index_params" in summary_of(out)["error"]
    threads = {**IRG, "build": {**IRG["build"], "build_threads": 2}}
    assert run_runner(irangegraph_runner, e, tmp_path / "threads", threads, "--index-in",
                      str(tmp_path / "idx")).returncode == 0
    # So is one ordered by another attribute of the same input.
    cfg = copy.deepcopy(RANGE_CONFIG)
    cfg["predicates"] = [{"id": "A", "attribute": "score"}]
    other_attr, _, _ = gen(tmp_path, ground_truth_tool, cfg, name="exp_score")
    e2 = SimpleNamespace(root=other_attr, base_path=e.base_path, query_path=e.query_path)
    out = tmp_path / "other_attribute"
    assert run_runner(irangegraph_runner, e2, out, IRG, "--index-in", str(tmp_path / "idx")).returncode != 0
    assert "index_params" in summary_of(out)["error"]
    # And one built from another input.
    cfg = copy.deepcopy(RANGE_CONFIG)
    cfg["seed"] = 12
    other_input, _, _ = gen(tmp_path, ground_truth_tool, cfg, name="exp_seed")
    e3 = SimpleNamespace(root=other_input, base_path=e.base_path, query_path=e.query_path)
    out = tmp_path / "other_input"
    assert run_runner(irangegraph_runner, e3, out, IRG, "--index-in", str(tmp_path / "idx")).returncode != 0
    assert "input_digest" in summary_of(out)["error"]
    # Loading checks the build host and index_env (runner.h).
    check_build_host(lambda out: run_runner(irangegraph_runner, e, out, IRG, "--index-in", str(tmp_path / "idx")),
                     tmp_path / "idx", tmp_path)


def test_unsupported_problems(irangegraph_runner, ground_truth_tool, tmp_path):
    cases = {}
    # Several predicates (A and (B or C)).
    cases["expression"] = make_problem(tmp_path / "syn")
    # A label predicate alone.
    cfg = copy.deepcopy(RANGE_CONFIG)
    cfg["attributes"].append({"name": "tag", "kind": "label", "cardinality": 4, "distribution": "frequency_groups",
                              "frequencies": [0.5]})
    cfg["predicates"] = [{"id": "A", "attribute": "tag"}]
    cfg["selectivities"] = [0.5]
    root, base_path, query_path = gen(tmp_path, ground_truth_tool, cfg, name="exp_label")
    cases["label"] = SimpleNamespace(root=root, base_path=base_path, query_path=query_path)
    # Two intervals in one query.
    e = range_problem(tmp_path, ground_truth_tool, name="exp_two")
    rewrite_filters(e.root, Problem(e.root).search_ops[0]["workload"], [[[1, 10]], [[1, 10], [20, 30]]])
    cases["intervals"] = e
    # An update operation (the runner fails on it before reading its files).
    e = range_problem(tmp_path, ground_truth_tool, name="exp_update")
    with (e.root / "ops.jsonl").open("a") as f:
        f.write(json.dumps({"op": "delete", "op_id": "del", "stage": 1, "count": 1}) + "\n")
    cases["update"] = e
    reasons = {"expression": "one range predicate", "label": "one range predicate",
               "intervals": "one interval per query", "update": "static problems only"}
    for name, exp in cases.items():
        out = tmp_path / f"out_{name}"
        proc = run_runner(irangegraph_runner, exp, out, IRG)
        assert proc.returncode == 0, proc.stderr
        summary = summary_of(out)
        assert summary["status"] == "unsupported" and reasons[name] in summary["error"], name
        assert summary["build_time_sec"] is None and not (out / "search").exists()


@pytest.mark.parametrize("config", [
    {**IRG, "build": {"index_type": "irg"}},
    {**IRG, "build": {"M": 0}},
    {**IRG, "build": {"M": 16.0}},
    {**IRG, "build": {"seed": -1}},
    {**IRG, "build": {"seed": 2 ** 32}},
    {**IRG, "build": {"build_threads": 1.5}},
    {**IRG, "search": [{"nprobe": 4}]},
    {**IRG, "search": [{"ef_search": 0}]},
    {**IRG, "search": [{"edge_limit": 0}]},
    {**IRG, "update": {"execution": "single", "lazy": True}},
])
def test_invalid_parameters_fail(irangegraph_runner, ground_truth_tool, tmp_path, config):
    e = range_problem(tmp_path, ground_truth_tool)
    proc = run_runner(irangegraph_runner, e, tmp_path / "out", config)
    assert proc.returncode != 0
    assert summary_of(tmp_path / "out")["status"] == "failed"


def test_version(irangegraph_runner):
    info = json.loads(subprocess.run([str(irangegraph_runner), "--version"], capture_output=True, text=True,
                                     check=True).stdout)
    assert info["name"] == "irangegraph" and len(info["index_version"]) == 16
    assert info["capabilities"]["save_index"] is True
    assert info["capabilities"]["operations"] == ["build", "search"]
    assert "-march=native" in info["build"]["cxx_flags"]


def test_run_script_index_cache(irangegraph_runner, ground_truth_tool, tmp_path):
    e = range_problem(tmp_path, ground_truth_tool)
    config = tmp_path / "irg.json"
    config.write_text(json.dumps(IRG))
    quiet = {"sha_cache": None, "index_cache": tmp_path / "cache", "log": lambda *_: None}
    args = (irangegraph_runner, e.root, e.base_path, e.query_path, config)
    assert run(*args, tmp_path / "runs/a", **quiet)["status"] == "ok"
    assert run(*args, tmp_path / "runs/b", **quiet)["status"] == "ok"
    assert json.loads((tmp_path / "runs/b/run_info.json").read_text())["index_cache"]["state"] == "hit"
    for op in Problem(e.root).search_ops:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "runs/a", op["checkpoint"], k),
                                  ids_of(tmp_path / "runs/b", op["checkpoint"], k))


def test_failed_save_is_reported(irangegraph_runner, ground_truth_tool, tmp_path):
    e = range_problem(tmp_path, ground_truth_tool)
    check_failed_save(lambda out, idx: run_runner(irangegraph_runner, e, out, IRG, "--index-out", str(idx)),
                      tmp_path, "edges.bin")
