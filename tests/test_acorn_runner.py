"""Tests of the ACORN runner.

The ACORN runner builds the fetched ACORN sources (python -m bfct_bench.fetch
acorn). Set BFCT_BENCH_ACORN_SOURCE to that directory, and the runner is built
with CMake into a temporary directory once per session (this compiles ACORN's
faiss and takes minutes). Set BFCT_BENCH_RUNNER_BUILD to an existing build
directory configured with ACORN_SOURCE_DIR to reuse it instead. Without either,
the tests are skipped.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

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
def acorn_runner(tmp_path_factory) -> Path:
    build = os.environ.get("BFCT_BENCH_RUNNER_BUILD")
    if build is not None and (Path(build) / "acorn" / "acorn_runner").exists():
        return (Path(build) / "acorn" / "acorn_runner").resolve()
    source = os.environ.get("BFCT_BENCH_ACORN_SOURCE")
    if source is None:
        pytest.skip("set BFCT_BENCH_ACORN_SOURCE (or BFCT_BENCH_RUNNER_BUILD) to test the ACORN runner")
    if shutil.which("cmake") is None:
        pytest.skip("cmake is not available")
    build = str(tmp_path_factory.mktemp("acorn_build"))
    subprocess.run(["cmake", "-S", str(PROJECT_ROOT / "runners"), "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    f"-DACORN_SOURCE_DIR={source}"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", build, "-j", "--target", "acorn_runner"], check=True, capture_output=True)
    return Path(build) / "acorn" / "acorn_runner"


# The synthetic problems have a few hundred IDs. With a large gamma and an
# ef_search far above the ID count, ACORN finds nearly every ground truth ID,
# but its filtered search can stop early (it is not exhaustive even then), so
# the tests check recall bounds rather than exact results. The first search
# set is small, as in the paper's sweeps.
ACORN = {"name": "acorn", "build": {"M": 8, "gamma": 40, "M_beta": 64},
         "search": [{"ef_search": 8}, {"ef_search": 4000}]}


@pytest.mark.parametrize("fmt,permute,label_any", [("fvecs", False, False), ("fvecs", True, False), ("u8bin", False, False),
                                                   ("npy", True, False), ("fvecs", False, True)])
def test_results_are_valid_and_large_ef_search_is_nearly_exact(acorn_runner, tmp_path, fmt, permute, label_any):
    # The default evaluates the condition during the search (inline); the
    # second run evaluates it into a byte map first: both return the same IDs.
    syn = make_problem(tmp_path / "e", fmt=fmt, permute=permute, edge=True, label_any=label_any)
    inline, bitmap = tmp_path / "out", tmp_path / "out_bitmap"
    for config, out in ((ACORN, inline), (bitmap_config(ACORN), bitmap)):
        proc = run_runner(acorn_runner, syn, out, config)
        assert proc.returncode == 0, proc.stderr
        summary = json.loads((out / "summary.json").read_text())
        assert summary["status"] == "ok" and summary["index_source"] == "built"
        assert summary["vector_mode"] == ("float32" if fmt == "u8bin" else "native")
        assert summary["index_size_bytes"] > 0 and summary["build_peak_rss_bytes"] > 0
        # The kernel counts resident pages per thread in batches (up to 64
        # pages each), so in a process this small VmRSS can exceed a later
        # VmHWM by a few pages.
        assert 0 < summary["search_rss_bytes"] <= summary["peak_rss_bytes"] + (1 << 20)
        check_memory_fields(summary)
    assert check_filter_structures(inline, bitmap)[1]["condition_index_update_sec"] == 0.0
    check_results(syn, inline, k=0, exhaustive=False)
    check_results(syn, inline, k=1, exhaustive=False)
    for cp in syn.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(inline, cp, k), ids_of(bitmap, cp, k)), (cp, k)
    # Every third edge query matches nothing: the inline run searches it and
    # finds nothing (the entry point does not pass; patch 0003), the bitmap run
    # does not search it.
    empty = list(range(1, syn.queries.shape[0], 3))
    check_inline_outputs(inline, "s00_edge", 1, empty)
    check_bitmap_outputs(bitmap, "s00_edge", 1, empty)
    rows = evaluate(syn.root, [inline], tmp_path / "res")
    recall = {(r["workload_id"], r["search_params"]): r["recall_tie"] for r in rows}
    for (w, params), value in recall.items():
        if json.loads(params)["ef_search"] == 4000:
            assert value >= 0.95, w
            assert value >= recall[(w, params.replace("4000", "8"))], w


def test_entry_points_that_fail_the_filter_are_not_returned(acorn_runner, tmp_path):
    # ACORN-1 with ef_search 1 on narrow conditions: the entry point of
    # the level-0 search often fails the filter. Patch 0003 keeps it out of the
    # results, so every returned ID matches (check_results) without the runner
    # dropping any, with the condition evaluated inline and as a byte map.
    syn = make_problem(tmp_path / "e", n=5000, nq=50)
    cfg = {"name": "acorn", "build": {"M": 8, "gamma": 1, "M_beta": 8}, "search": [{"ef_search": 1}]}
    outs = (tmp_path / "out", tmp_path / "out_bitmap")
    for config, out in zip((cfg, bitmap_config(cfg)), outs):
        assert run_runner(acorn_runner, syn, out, config).returncode == 0
        check_results(syn, out, k=0, exhaustive=False)
        for cp in syn.gt:
            assert "filtered_out_results" not in json.loads((out / f"search/{cp}/0/stats.json").read_text())
    for cp in syn.gt:
        assert np.array_equal(ids_of(outs[0], cp, 0), ids_of(outs[1], cp, 0))


def test_uint8_and_float32_files_give_the_same_ids(acorn_runner, tmp_path):
    a = make_problem(tmp_path / "a", fmt="u8bin", seed=3)
    b = make_problem(tmp_path / "b", fmt="fbin", seed=3)
    for syn, out in ((a, tmp_path / "out_a"), (b, tmp_path / "out_b")):
        assert run_runner(acorn_runner, syn, out, ACORN).returncode == 0
    for cp in a.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "out_a", cp, k), ids_of(tmp_path / "out_b", cp, k))


def test_search_does_not_change_state(acorn_runner, tmp_path):
    # Contract test: search-parameter sets A, B, A; the two runs of A return the same IDs.
    syn = make_problem(tmp_path / "e")
    a, b = ACORN["search"]
    assert run_runner(acorn_runner, syn, tmp_path / "out", {**ACORN, "search": [a, b, a]}).returncode == 0
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "out", cp, 0), ids_of(tmp_path / "out", cp, 2))


def test_build_is_deterministic_and_follows_the_seed(acorn_runner, tmp_path):
    # One build thread: the same seed gives the same graph, byte for byte.
    syn = make_problem(tmp_path / "e", n=2000, dim=8)
    small = {**ACORN, "search": [{"ef_search": 8}]}
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        cfg = {**small, "build": {**small["build"], "seed": seed, "build_threads": 1}}
        assert run_runner(acorn_runner, syn, tmp_path / name, cfg, "--index-out", str(tmp_path / f"idx_{name}")
                          ).returncode == 0
    graph = {n: (tmp_path / f"idx_{n}/index.acorn").read_bytes() for n in "abc"}
    assert graph["a"] == graph["b"] and graph["a"] != graph["c"]
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "a", cp, 0), ids_of(tmp_path / "b", cp, 0))


def test_saved_index_gives_the_same_results(acorn_runner, tmp_path):
    syn = make_problem(tmp_path / "e", permute=True)
    assert run_runner(acorn_runner, syn, tmp_path / "built", ACORN, "--index-out", str(tmp_path / "idx")
                      ).returncode == 0
    proc = run_runner(acorn_runner, syn, tmp_path / "loaded", ACORN, "--index-in", str(tmp_path / "idx"))
    assert proc.returncode == 0, proc.stderr
    built, loaded = (json.loads((tmp_path / f"{n}/summary.json").read_text()) for n in ("built", "loaded"))
    assert loaded["index_source"] == "loaded" and loaded["load_time_sec"] is not None
    assert loaded["build_time_sec"] == built["build_time_sec"] and loaded["build_peak_rss_bytes"] is None
    assert loaded["index_size_bytes"] == built["index_size_bytes"]
    # The saved graph holds no vectors.
    assert (tmp_path / "idx/index.acorn").stat().st_size == built["index_size_bytes"]
    for cp in syn.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "built", cp, k), ids_of(tmp_path / "loaded", cp, k))
    # A graph built with other parameters is refused.
    for i, change in enumerate([{"M": 9}, {"gamma": 39}, {"M_beta": 63}, {"ef_construction": 41}, {"seed": 1}]):
        other = {**ACORN, "build": {**ACORN["build"], **change}}
        out = tmp_path / f"params{i}"
        assert run_runner(acorn_runner, syn, out, other, "--index-in", str(tmp_path / "idx")).returncode != 0
        assert "index_params" in json.loads((out / "summary.json").read_text())["error"]
    # So is one saved by the other filter mode, whose build time covers other
    # structures.
    out = tmp_path / "other_filter"
    assert run_runner(acorn_runner, syn, out, bitmap_config(ACORN), "--index-in", str(tmp_path / "idx")).returncode != 0
    assert "filter" in json.loads((out / "summary.json").read_text())["error"]
    # So is one built from another problem's input.
    syn2 = make_problem(tmp_path / "e2", seed=1)
    out = tmp_path / "other_input"
    assert run_runner(acorn_runner, syn2, out, ACORN, "--index-in", str(tmp_path / "idx")).returncode != 0
    assert "input_digest" in json.loads((out / "summary.json").read_text())["error"]
    # Loading checks the build host and index_env (runner.h).
    check_build_host(lambda out: run_runner(acorn_runner, syn, out, ACORN, "--index-in", str(tmp_path / "idx")),
                     tmp_path / "idx", tmp_path)


@pytest.mark.parametrize("config", [
    {**ACORN, "build": {"efConstruction": 40}},
    {**ACORN, "build": {"M": 1}},
    {**ACORN, "build": {"M": 16.0}},
    {**ACORN, "build": {"gamma": 0}},
    {**ACORN, "build": {"M": 8, "gamma": 1, "M_beta": 17}},
    {**ACORN, "build": {"seed": -1}},
    {**ACORN, "build": {"build_threads": 1.5}},
    {**ACORN, "search": [{"ef": 4}]},
    {**ACORN, "search": [{"ef_search": 0}]},
    {**ACORN, "build": {"filter": "bytemap"}},
    {**ACORN, "search": [{"ef_search": 8, "filter": "bitmap"}]},
    {**ACORN, "update": {"execution": "single", "lazy": True}},
])
def test_invalid_parameters_fail(acorn_runner, tmp_path, config):
    syn = make_problem(tmp_path / "e")
    proc = run_runner(acorn_runner, syn, tmp_path / "out", config)
    assert proc.returncode != 0
    assert json.loads((tmp_path / "out/summary.json").read_text())["status"] == "failed"


def test_version(acorn_runner):
    info = json.loads(subprocess.run([str(acorn_runner), "--version"], capture_output=True, text=True,
                                     check=True).stdout)
    assert info["name"] == "acorn" and len(info["index_version"]) == 16
    assert info["capabilities"]["save_index"] is True
    assert info["capabilities"]["operations"] == ["build", "search", "insert", "delete", "update_attr"]
    assert "-mavx2" in info["build"]["cxx_flags"]


def test_run_script_index_cache(acorn_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    config = tmp_path / "acorn.json"
    config.write_text(json.dumps(ACORN))
    quiet = {"sha_cache": None, "index_cache": tmp_path / "cache", "log": lambda *_: None}
    args = (acorn_runner, syn.root, syn.base_path, syn.query_path, config)
    assert run(*args, tmp_path / "runs/a", **quiet)["status"] == "ok"
    assert run(*args, tmp_path / "runs/b", **quiet)["status"] == "ok"
    assert json.loads((tmp_path / "runs/b/run_info.json").read_text())["index_cache"]["state"] == "hit"
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "runs/a", cp, 0), ids_of(tmp_path / "runs/b", cp, 0))


# ---------------------------------------------------------------------------
# Dynamic problems (generated with the configs of test_dynamic.py)


def run_dynamic(acorn_runner, tmp_path, ground_truth_tool, operation, config, name="acorn", cfg=None, **run_args):
    exp_dir = tmp_path / f"exp_{operation}"
    if not exp_dir.exists():
        gen(tmp_path, ground_truth_tool, cfg or dynamic_config(operation), name=exp_dir.name)
    base_path, query_path = tmp_path / "data_fvecs/base.fvecs", tmp_path / "data_fvecs/query.fvecs"
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config))
    out = tmp_path / f"runs/{name}"
    assert run(acorn_runner, exp_dir, base_path, query_path, path, out, sha_cache=None, log=lambda *_: None,
               **run_args)["status"] == "ok", (out / "runner.log").read_text()
    return Problem(exp_dir), out


# ACORN-gamma with the test's settings, and ACORN-1: before patch 0001, an
# insert into either corrupted the graph (levels >= 1) and could crash.
ACORN_1 = {"name": "acorn", "build": {"M": 8, "gamma": 1, "M_beta": 8}, "search": ACORN["search"]}


@pytest.mark.parametrize("operation", ["insert", "delete", "update_attr"])
@pytest.mark.parametrize("execution", ["single", "batch"])
@pytest.mark.parametrize("base", [ACORN, ACORN_1], ids=["gamma", "acorn1"])
def test_acorn_follows_the_updates(acorn_runner, ground_truth_tool, tmp_path, operation, execution, base):
    a, b = base["search"]
    # Search sets A, B, A at every checkpoint: the contract test after updates.
    # The byte-map run repeats A, B: the same IDs as inline.
    config = {**base, "search": [a, b, a], "update": {"execution": execution, "condition_index": REFRESH[execution]}}
    exp, out = run_dynamic(acorn_runner, tmp_path, ground_truth_tool, operation, config)
    _, bitmap_out = run_dynamic(acorn_runner, tmp_path, ground_truth_tool, operation,
                                bitmap_config({**config, "search": [a, b]}), name="acorn_bitmap")
    check_filter_structures(out, bitmap_out)
    all_ids = np.arange(exp.dataset["base"]["count"])
    for op, live, attrs in replay_states(exp):
        cp = op["checkpoint"]
        conds = exp.conditions(op["workload"])
        ids = [ids_of(out, cp, k) for k in range(3)]
        assert np.array_equal(ids[0], ids[2])
        assert np.array_equal(ids[0], ids_of(bitmap_out, cp, 0)) and np.array_equal(ids[1], ids_of(bitmap_out, cp, 1))
        for k in (0, 1):
            for j, q in enumerate(exp.query_rows(cp)):
                got = ids[k][j][ids[k][j] >= 0]
                mask = conds[q].matches(all_ids, exp.predicates, attrs) & live
                assert np.all(mask[got]), f"{cp}: an ID that is deleted or does not match the current condition"
    rows = evaluate(exp.root, [out], tmp_path / "res")
    # ACORN's filtered search is not exhaustive even with a large ef_search
    # (see ACORN above), so the large search set of the ACORN-gamma config is
    # checked with a bound, on the workloads above its 1 / gamma. Below it, the
    # ACORN paper falls back to pre-filtering (Sec. 5.2): the selectivity 0.02
    # workloads (a few dozen matching IDs) can have a low recall at any stage.
    # ACORN-1 is here for its inserts; its recall over the 5 queries of a
    # checkpoint varies too much for a bound (0.08 at stage 0 with
    # selectivity 0.02, before any update).
    if base is ACORN:
        large = [r["recall_tie"] for r in rows
                 if json.loads(r["search_params"]) == {"ef_search": 4000} and r["selectivity_checkpoint"] >= 0.05]
        assert len(large) == 2 * len(exp.search_ops) // 3 and min(large) >= 0.95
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


def test_loaded_index_takes_inserts_as_a_built_one(acorn_runner, ground_truth_tool, tmp_path):
    # The level generator is not saved; the runner replays it after loading, so
    # inserts into a loaded graph give the same graph as into a fresh build.
    cache = tmp_path / "cache"
    exp, a = run_dynamic(acorn_runner, tmp_path, ground_truth_tool, "insert", ACORN, name="a", index_cache=cache)
    _, b = run_dynamic(acorn_runner, tmp_path, ground_truth_tool, "insert", ACORN, name="b", index_cache=cache)
    assert json.loads((b / "run_info.json").read_text())["index_cache"]["state"] == "hit"
    for op in exp.search_ops:
        for k in (0, 1):
            assert np.array_equal(ids_of(a, op["checkpoint"], k), ids_of(b, op["checkpoint"], k))


def test_acorn_mutation_only(acorn_runner, ground_truth_tool, tmp_path):
    cfg = mutation_only(dynamic_config("update_attr"))
    exp, out = run_dynamic(acorn_runner, tmp_path, ground_truth_tool, "update_attr", {**ACORN, "search": []}, cfg=cfg)
    assert not (out / "search").exists() and len(exp.update_ops) == len(list((out / "updates").iterdir()))


def test_insert_must_continue_the_known_ids(acorn_runner, tmp_path):
    syn = make_problem(tmp_path / "e", extra_ops=[{"op": "insert", "op_id": "ins", "stage": 1,
                                                       "first_id": 399, "count": 1}])
    proc = run_runner(acorn_runner, syn, tmp_path / "out", ACORN)
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and "first_id must equal" in summary["error"]


def test_failed_save_is_reported(acorn_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    check_failed_save(lambda out, idx: run_runner(acorn_runner, syn, out, ACORN, "--index-out", str(idx)),
                      tmp_path, "index.acorn")
