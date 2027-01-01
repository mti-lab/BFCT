"""Tests of the faiss (HNSW) runner.

The faiss runner links the faiss library of BFCT's faiss fork, as the BFCT
runner does. Set BFCT_BENCH_BFCT_SOURCE to the directory that holds the fork
(BFCT/ of the project), and the runner is built with CMake into a temporary directory once per session
(this compiles faiss and takes minutes). Set BFCT_BENCH_RUNNER_BUILD to an
existing build directory configured with BFCT_SOURCE_DIR to reuse it instead.
Without either, the tests are skipped.
"""

from __future__ import annotations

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
from filter_checks import (
    bitmap_config,
    check_bitmap_outputs,
    check_filter_structures,
    check_inline_outputs,
    ids_of,
)
from synthetic import make_problem
from test_bfct_runner import (
    check_build_host,
    check_failed_save,
    check_memory_fields,
    check_results,
    run_runner,
)
from test_dynamic import dynamic_config, mutation_only, replay_states
from test_generate import gen

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The condition index refresh mode tested with each update execution.
REFRESH = {"single": "after_update", "batch": "before_search"}


@pytest.fixture(scope="session")
def faiss_runner(tmp_path_factory) -> Path:
    build = os.environ.get("BFCT_BENCH_RUNNER_BUILD")
    if build is not None and (Path(build) / "faiss" / "faiss_runner").exists():
        return (Path(build) / "faiss" / "faiss_runner").resolve()
    source = os.environ.get("BFCT_BENCH_BFCT_SOURCE")
    if source is None:
        pytest.skip("set BFCT_BENCH_BFCT_SOURCE (or BFCT_BENCH_RUNNER_BUILD) to test the faiss runner")
    if shutil.which("cmake") is None:
        pytest.skip("cmake is not available")
    build = str(tmp_path_factory.mktemp("faiss_build"))
    subprocess.run(["cmake", "-S", str(PROJECT_ROOT / "runners"), "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    f"-DBFCT_SOURCE_DIR={source}"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", build, "-j", "--target", "faiss_runner"], check=True, capture_output=True)
    return Path(build) / "faiss" / "faiss_runner"


# The synthetic problems have a few hundred to a few thousand IDs. An
# ef_search far above that visits the whole connected graph, so the results
# are exact (up to ties), which lets the tests compare with the ground truth.
# The first search set is a small one, as in the paper's sweeps.
HNSW = {"name": "hnsw", "build": {"M": 8, "ef_construction": 40},
        "search": [{"ef_search": 8}, {"ef_search": 4000}]}


@pytest.mark.parametrize("fmt,permute,label_any", [("fvecs", False, False), ("fvecs", True, False), ("u8bin", False, False),
                                                   ("npy", True, False), ("fvecs", False, True)])
def test_large_ef_search_is_exact(faiss_runner, tmp_path, fmt, permute, label_any):
    # The default evaluates the condition during the search (inline); the
    # second run evaluates it into a bitmap first: both return the same IDs.
    syn = make_problem(tmp_path / "e", fmt=fmt, permute=permute, edge=True, label_any=label_any)
    inline, bitmap = tmp_path / "out", tmp_path / "out_bitmap"
    for config, out in ((HNSW, inline), (bitmap_config(HNSW), bitmap)):
        proc = run_runner(faiss_runner, syn, out, config)
        assert proc.returncode == 0, proc.stderr
        summary = json.loads((out / "summary.json").read_text())
        assert summary["status"] == "ok" and summary["index_source"] == "built"
        assert summary["vector_mode"] == ("float32" if fmt == "u8bin" else "native")
        assert summary["index_size_bytes"] > 0 and summary["build_peak_rss_bytes"] > 0
        assert 0 < summary["search_rss_bytes"] <= summary["peak_rss_bytes"]
        check_memory_fields(summary)
    assert check_filter_structures(inline, bitmap)[1]["condition_index_update_sec"] == 0.0
    check_results(syn, inline, k=0, exhaustive=False)
    check_results(syn, inline, k=1, exhaustive=True)
    for cp in syn.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(inline, cp, k), ids_of(bitmap, cp, k)), (cp, k)
    # Every third edge query matches nothing: the inline run searches it and
    # finds nothing, the bitmap run does not search it.
    empty = list(range(1, syn.queries.shape[0], 3))
    check_inline_outputs(inline, "s00_edge", 1, empty)
    check_bitmap_outputs(bitmap, "s00_edge", 1, empty)
    rows = evaluate(syn.root, [inline, bitmap], tmp_path / "res")
    assert all(r["recall_tie"] == 1.0 for r in rows if json.loads(r["search_params"])["ef_search"] == 4000)
    assert all((r["filter_time_mean_ms"] is not None) == r["method_name"].endswith("_bitmap") for r in rows)


def test_uint8_and_float32_files_give_the_same_ids(faiss_runner, tmp_path):
    a = make_problem(tmp_path / "a", fmt="u8bin", seed=3)
    b = make_problem(tmp_path / "b", fmt="fbin", seed=3)
    for syn, out in ((a, tmp_path / "out_a"), (b, tmp_path / "out_b")):
        assert run_runner(faiss_runner, syn, out, HNSW).returncode == 0
    for cp in a.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "out_a", cp, k), ids_of(tmp_path / "out_b", cp, k))


def test_search_does_not_change_state(faiss_runner, tmp_path):
    # Contract test: search-parameter sets A, B, A; the two runs of A return the same IDs.
    syn = make_problem(tmp_path / "e")
    a, b = HNSW["search"]
    assert run_runner(faiss_runner, syn, tmp_path / "out", {**HNSW, "search": [a, b, a]}).returncode == 0
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "out", cp, 0), ids_of(tmp_path / "out", cp, 2))


def test_build_is_deterministic_and_follows_the_seed(faiss_runner, tmp_path):
    # One build thread: the same seed gives the same graph, byte for byte.
    syn = make_problem(tmp_path / "e", n=2000, dim=8)
    small = {**HNSW, "search": [{"ef_search": 4}]}
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        cfg = {**small, "build": {**small["build"], "seed": seed}}
        assert run_runner(faiss_runner, syn, tmp_path / name, cfg, "--index-out", str(tmp_path / f"idx_{name}")
                          ).returncode == 0
    graph = {n: (tmp_path / f"idx_{n}/index.faiss").read_bytes() for n in "abc"}
    assert graph["a"] == graph["b"] and graph["a"] != graph["c"]
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "a", cp, 0), ids_of(tmp_path / "b", cp, 0))


def test_saved_index_gives_the_same_results(faiss_runner, tmp_path):
    syn = make_problem(tmp_path / "e", permute=True)
    assert run_runner(faiss_runner, syn, tmp_path / "built", HNSW, "--index-out", str(tmp_path / "idx")).returncode == 0
    proc = run_runner(faiss_runner, syn, tmp_path / "loaded", HNSW, "--index-in", str(tmp_path / "idx"))
    assert proc.returncode == 0, proc.stderr
    built, loaded = (json.loads((tmp_path / f"{n}/summary.json").read_text()) for n in ("built", "loaded"))
    assert loaded["index_source"] == "loaded" and loaded["load_time_sec"] is not None
    assert loaded["build_time_sec"] == built["build_time_sec"] and loaded["build_peak_rss_bytes"] is None
    assert loaded["index_size_bytes"] == built["index_size_bytes"]
    # The saved graph holds no vectors.
    assert (tmp_path / "idx/index.faiss").stat().st_size == built["index_size_bytes"]
    for cp in syn.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "built", cp, k), ids_of(tmp_path / "loaded", cp, k))
    # A graph built with other parameters is refused.
    for i, change in enumerate([{"M": 9}, {"ef_construction": 41}, {"seed": 1}]):
        other = {**HNSW, "build": {**HNSW["build"], **change}}
        out = tmp_path / f"params{i}"
        assert run_runner(faiss_runner, syn, out, other, "--index-in", str(tmp_path / "idx")).returncode != 0
        assert "index_params" in json.loads((out / "summary.json").read_text())["error"]
    # So is one saved by the other filter mode, whose build time covers other
    # structures.
    out = tmp_path / "other_filter"
    assert run_runner(faiss_runner, syn, out, bitmap_config(HNSW), "--index-in", str(tmp_path / "idx")).returncode != 0
    assert "filter" in json.loads((out / "summary.json").read_text())["error"]
    # So is one built from another problem's input.
    syn2 = make_problem(tmp_path / "e2", seed=1)
    out = tmp_path / "other_input"
    assert run_runner(faiss_runner, syn2, out, HNSW, "--index-in", str(tmp_path / "idx")).returncode != 0
    assert "input_digest" in json.loads((out / "summary.json").read_text())["error"]
    # Loading checks the build host and index_env (runner.h).
    check_build_host(lambda out: run_runner(faiss_runner, syn, out, HNSW, "--index-in", str(tmp_path / "idx")),
                     tmp_path / "idx", tmp_path)


@pytest.mark.parametrize("config", [
    {**HNSW, "build": {"index_type": "hnsw"}},
    {**HNSW, "build": {"M": 1}},
    {**HNSW, "build": {"M": 16.0}},
    {**HNSW, "build": {"seed": -1}},
    {**HNSW, "build": {"build_threads": 1.5}},
    {**HNSW, "search": [{"nprobe": 4}]},
    {**HNSW, "search": [{"ef_search": 0}]},
    {**HNSW, "build": {"filter": "bytemap"}},
    {**HNSW, "search": [{"ef_search": 8, "filter": "bitmap"}]},
    {**HNSW, "update": {"execution": "single", "lazy": True}},
])
def test_invalid_parameters_fail(faiss_runner, tmp_path, config):
    syn = make_problem(tmp_path / "e")
    proc = run_runner(faiss_runner, syn, tmp_path / "out", config)
    assert proc.returncode != 0
    assert json.loads((tmp_path / "out/summary.json").read_text())["status"] == "failed"


def test_version(faiss_runner):
    info = json.loads(subprocess.run([str(faiss_runner), "--version"], capture_output=True, text=True,
                                     check=True).stdout)
    assert info["name"] == "faiss" and len(info["index_version"]) == 16
    assert info["capabilities"]["save_index"] is True
    assert info["build"]["faiss_opt_level"] == "dd"


def test_run_script_index_cache(faiss_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    config = tmp_path / "hnsw.json"
    config.write_text(json.dumps(HNSW))
    quiet = {"sha_cache": None, "index_cache": tmp_path / "cache", "log": lambda *_: None}
    args = (faiss_runner, syn.root, syn.base_path, syn.query_path, config)
    assert run(*args, tmp_path / "runs/a", **quiet)["status"] == "ok"
    assert run(*args, tmp_path / "runs/b", **quiet)["status"] == "ok"
    assert json.loads((tmp_path / "runs/b/run_info.json").read_text())["index_cache"]["state"] == "hit"
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "runs/a", cp, 0), ids_of(tmp_path / "runs/b", cp, 0))


# ---------------------------------------------------------------------------
# Dynamic problems (generated with the configs of test_dynamic.py)


def run_dynamic(faiss_runner, tmp_path, ground_truth_tool, operation, config, name="hnsw", cfg=None, **run_args):
    exp_dir = tmp_path / f"exp_{operation}"
    if not exp_dir.exists():
        gen(tmp_path, ground_truth_tool, cfg or dynamic_config(operation), name=exp_dir.name)
    base_path, query_path = tmp_path / "data_fvecs/base.fvecs", tmp_path / "data_fvecs/query.fvecs"
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config))
    out = tmp_path / f"runs/{name}"
    assert run(faiss_runner, exp_dir, base_path, query_path, path, out, sha_cache=None, log=lambda *_: None,
               **run_args)["status"] == "ok", (out / "runner.log").read_text()
    return Problem(exp_dir), out


@pytest.mark.parametrize("operation", ["insert", "delete", "update_attr"])
@pytest.mark.parametrize("execution", ["single", "batch"])
def test_faiss_follows_the_updates(faiss_runner, ground_truth_tool, tmp_path, operation, execution):
    a, b = HNSW["search"]
    # Search sets A, B, A at every checkpoint: the contract test after updates.
    # The bitmap run repeats A, B: the same IDs as inline.
    config = {**HNSW, "search": [a, b, a], "update": {"execution": execution, "condition_index": REFRESH[execution]}}
    exp, out = run_dynamic(faiss_runner, tmp_path, ground_truth_tool, operation, config)
    _, bitmap_out = run_dynamic(faiss_runner, tmp_path, ground_truth_tool, operation,
                                bitmap_config({**config, "search": [a, b]}), name="hnsw_bitmap")
    check_filter_structures(out, bitmap_out)
    all_ids = np.arange(exp.dataset["base"]["count"])
    for op, live, attrs in replay_states(exp):
        cp = op["checkpoint"]
        conds = exp.conditions(op["workload"])
        ids = [ids_of(out, cp, k) for k in range(3)]
        assert np.array_equal(ids[0], ids[2])
        assert np.array_equal(ids[0], ids_of(bitmap_out, cp, 0)) and np.array_equal(ids[1], ids_of(bitmap_out, cp, 1))
        for j, q in enumerate(exp.query_rows(cp)):
            got = ids[1][j][ids[1][j] >= 0]
            mask = conds[q].matches(all_ids, exp.predicates, attrs) & live
            assert np.all(mask[got]), f"{cp}: an ID that is deleted or does not match the current condition"
    rows = evaluate(exp.root, [out], tmp_path / "res")
    # The exhaustive search set finds the ground truth at every stage.
    assert all(r["recall_tie"] == 1.0 for r in rows if json.loads(r["search_params"])["ef_search"] == 4000)
    for op in exp.update_ops:
        summary = json.loads((out / f"updates/{op['op_id']}/summary.json").read_text())
        assert summary["execution"] == execution
        # The inline run keeps no condition index. The bitmap run rebuilds it
        # after each update with single, before the next search with batch
        # (both modes are covered).
        assert summary["condition_index_seconds"] is None
        rebuild = json.loads((bitmap_out / f"updates/{op['op_id']}/summary.json").read_text())["condition_index_seconds"]
        if execution == "single":
            assert (rebuild == 0.0) == (operation == "delete")
        else:
            assert rebuild is None
        n_samples = op["count"] if execution == "single" else 1
        assert np.load(out / f"updates/{op['op_id']}/seconds.npy").shape == (n_samples,)
    if operation == "insert":
        last = json.loads((out / f"updates/{exp.update_ops[-1]['op_id']}/summary.json").read_text())
        assert last["stats"]["ntotal"] == exp.update_ops[-1]["first_id"] + exp.update_ops[-1]["count"]


def test_loaded_index_takes_inserts_as_a_built_one(faiss_runner, ground_truth_tool, tmp_path):
    # The level generator is not saved; the runner replays it after loading, so
    # inserts into a loaded graph give the same graph as into a fresh build.
    cache = tmp_path / "cache"
    exp, a = run_dynamic(faiss_runner, tmp_path, ground_truth_tool, "insert", HNSW, name="a", index_cache=cache)
    _, b = run_dynamic(faiss_runner, tmp_path, ground_truth_tool, "insert", HNSW, name="b", index_cache=cache)
    assert json.loads((b / "run_info.json").read_text())["index_cache"]["state"] == "hit"
    for op in exp.search_ops:
        for k in (0, 1):
            assert np.array_equal(ids_of(a, op["checkpoint"], k), ids_of(b, op["checkpoint"], k))


def test_batch_inserts_do_not_depend_on_the_build_threads(faiss_runner, ground_truth_tool, tmp_path):
    # Updates run on one thread whatever build_threads is (runner contract):
    # batch inserts into the same saved graph give the same IDs with 1 and 4
    # build threads. build_threads is not compared when loading an index.
    exp, _ = run_dynamic(faiss_runner, tmp_path, ground_truth_tool, "insert", HNSW)
    files = SimpleNamespace(root=exp.root, base_path=tmp_path / "data_fvecs/base.fvecs",
                            query_path=tmp_path / "data_fvecs/query.fvecs")
    batch = {**HNSW, "update": {"execution": "batch"}}
    proc = run_runner(faiss_runner, files, tmp_path / "saved", batch, "--index-out", str(tmp_path / "idx"))
    assert proc.returncode == 0, proc.stderr
    for threads in (1, 4):
        cfg = {**batch, "build": {**batch["build"], "build_threads": threads}}
        proc = run_runner(faiss_runner, files, tmp_path / f"t{threads}", cfg, "--index-in", str(tmp_path / "idx"))
        assert proc.returncode == 0, proc.stderr
    for op in exp.search_ops:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "t1", op["checkpoint"], k),
                                  ids_of(tmp_path / "t4", op["checkpoint"], k))


def test_faiss_mutation_only(faiss_runner, ground_truth_tool, tmp_path):
    cfg = mutation_only(dynamic_config("update_attr"))
    exp, out = run_dynamic(faiss_runner, tmp_path, ground_truth_tool, "update_attr", {**HNSW, "search": []}, cfg=cfg)
    assert not (out / "search").exists() and len(exp.update_ops) == len(list((out / "updates").iterdir()))


def test_insert_must_continue_the_known_ids(faiss_runner, tmp_path):
    syn = make_problem(tmp_path / "e", extra_ops=[{"op": "insert", "op_id": "ins", "stage": 1,
                                                       "first_id": 399, "count": 1}])
    proc = run_runner(faiss_runner, syn, tmp_path / "out", HNSW)
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and "first_id must equal" in summary["error"]


def test_failed_save_is_reported(faiss_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    check_failed_save(lambda out, idx: run_runner(faiss_runner, syn, out, HNSW, "--index-out", str(idx)),
                      tmp_path, "index.faiss")
