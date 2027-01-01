"""Tests of the Curator runner.

The Curator runner builds the fetched Curator sources (python -m
bfct_bench.fetch curator). Set BFCT_BENCH_CURATOR_SOURCE to that directory, and
the runner is built with CMake into a temporary directory once per session
(this compiles Curator's faiss and takes minutes). Set BFCT_BENCH_RUNNER_BUILD
to an existing build directory configured with CURATOR_SOURCE_DIR to reuse it
instead. Without either, the tests are skipped.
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
from synthetic import make_problem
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

# The condition index refresh mode tested with each update execution.
REFRESH = {"single": "after_update", "batch": "before_search"}


@pytest.fixture(scope="session")
def curator_runner(tmp_path_factory) -> Path:
    build = os.environ.get("BFCT_BENCH_RUNNER_BUILD")
    if build is not None and (Path(build) / "curator" / "curator_runner").exists():
        return (Path(build) / "curator" / "curator_runner").resolve()
    source = os.environ.get("BFCT_BENCH_CURATOR_SOURCE")
    if source is None:
        pytest.skip("set BFCT_BENCH_CURATOR_SOURCE (or BFCT_BENCH_RUNNER_BUILD) to test the Curator runner")
    if shutil.which("cmake") is None:
        pytest.skip("cmake is not available")
    build = str(tmp_path_factory.mktemp("curator_build"))
    subprocess.run(["cmake", "-S", str(PROJECT_ROOT / "runners"), "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    f"-DCURATOR_SOURCE_DIR={source}"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", build, "-j", "--target", "curator_runner"], check=True, capture_output=True)
    return Path(build) / "curator" / "curator_runner"


# A small tree for the synthetic problems (a few hundred to a few thousand
# IDs). The second search set has a search_ef far above the ID count; the
# first one is small, as in the paper's sweeps.
CURATOR = {"name": "curator", "build": {"nlist": 4, "max_sl_size": 32, "max_leaf_size": 32},
           "search": [{"search_ef": 8}, {"search_ef": 4000, "beam_size": 4}]}
LARGE = '{"beam_size":4,"search_ef":4000}'
SMALL = '{"search_ef":8}'

# The generator's config with one label predicate: the label path.
LABEL_CONFIG = {**copy.deepcopy(CONFIG), "predicates": [{"id": "A", "attribute": "tag"}],
                "selectivities": [0.45, 0.34]}


def ids_of(out: Path, cp: str, k: int) -> np.ndarray:
    return np.load(out / f"search/{cp}/{k}/ids.npy")


def summary_of(out: Path) -> dict:
    return json.loads((out / "summary.json").read_text())


def check_recall(rows: list[dict], minimum: float) -> None:
    recall = {(r["checkpoint_id"], r["search_params"]): r["recall_tie"] for r in rows}
    for (cp, params), value in recall.items():
        if params == LARGE:
            assert value >= minimum, cp
            assert value >= recall[(cp, SMALL)], cp


def run_generated(curator_runner, tmp_path, cfg, config, name="curator", **run_args):
    exp_dir = tmp_path / f"exp_{cfg['name']}_{cfg.get('dynamic', {}).get('operation', 'static')}"
    if not exp_dir.exists():
        gen(tmp_path, run_args.pop("ground_truth_tool"), cfg, name=exp_dir.name)
    else:
        run_args.pop("ground_truth_tool")
    base_path, query_path = tmp_path / "data_fvecs/base.fvecs", tmp_path / "data_fvecs/query.fvecs"
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config))
    out = tmp_path / f"runs/{name}"
    assert run(curator_runner, exp_dir, base_path, query_path, path, out, sha_cache=None, log=lambda *_: None,
               **run_args)["status"] == "ok", (out / "runner.log").read_text()
    return Problem(exp_dir), out


def check_valid(exp: Problem, out: Path, k: int) -> None:
    """Every returned ID is live, matches the current condition, and appears once, padded with -1."""

    all_ids = np.arange(exp.dataset["base"]["count"])
    for op, live, attrs in replay_states(exp):
        cp = op["checkpoint"]
        conds = exp.conditions(op["workload"])
        ids = ids_of(out, cp, k)
        for j, q in enumerate(exp.query_rows(cp)):
            got = ids[j][ids[j] >= 0]
            assert len(set(got.tolist())) == got.size
            assert np.all(ids[j][got.size:] == -1)
            mask = conds[q].matches(all_ids, exp.predicates, attrs) & live
            assert np.all(mask[got]), f"{cp}: an ID that is deleted or does not match the condition"


# ---------------------------------------------------------------------------
# Bitmap path (any expression other than one label predicate)


@pytest.mark.parametrize("fmt,permute,label_any", [("fvecs", False, False), ("fvecs", True, False), ("u8bin", False, False),
                                                   ("npy", True, False), ("fvecs", False, True)])
def test_bitmap_path(curator_runner, tmp_path, fmt, permute, label_any):
    syn = make_problem(tmp_path / "e", fmt=fmt, permute=permute, edge=True, label_any=label_any)
    proc = run_runner(curator_runner, syn, tmp_path / "out", CURATOR)
    assert proc.returncode == 0, proc.stderr
    summary = summary_of(tmp_path / "out")
    assert summary["status"] == "ok" and summary["index_source"] == "built"
    assert summary["curator"]["search_path"] == "bitmap" and summary["curator"]["label_count"] == 0
    assert summary["vector_mode"] == ("float32" if fmt == "u8bin" else "native")
    assert summary["index_size_bytes"] > 0 and summary["build_peak_rss_bytes"] > 0
    # The kernel counts resident pages per thread in batches, so in a process
    # this small VmRSS can exceed a later VmHWM by a few pages.
    assert 0 < summary["search_rss_bytes"] <= summary["peak_rss_bytes"] + (1 << 20)
    check_memory_fields(summary)
    assert summary["condition_index_build_sec"] > 0 and summary["condition_index_bytes"] > 0
    # The evaluator's index and the internal IDs, without the live bitmap.
    live_bytes = 8 * -(-syn.base.shape[0] // 64)
    assert 0 < summary["aux_size_bytes"] == summary["condition_index_bytes"] - live_bytes
    assert summary["condition_index_update_sec"] == 0.0
    check_results(syn, tmp_path / "out", k=0, exhaustive=False)
    check_results(syn, tmp_path / "out", k=1, exhaustive=True)
    d = tmp_path / "out/search/s00_edge/1"
    filter_ms, search_ms, latency = (np.load(d / f"{n}.npy") for n in ("filter_ms", "search_ms", "latency_ms"))
    assert np.all(latency >= filter_ms) and np.all(search_ms >= 0)
    stats = json.loads((d / "stats.json").read_text())
    assert stats["search_path"] == "bitmap" and stats["qualified_count_mean"] > 0
    # Every third edge query matches nothing: it is not searched.
    empty = list(range(1, syn.queries.shape[0], 3))
    assert stats["unsatisfiable_queries"] == len(empty)
    assert np.all(search_ms[empty] == 0) and np.all(np.load(d / "ids.npy")[empty] == -1)


def test_uint8_and_float32_files_give_the_same_ids(curator_runner, tmp_path):
    a = make_problem(tmp_path / "a", fmt="u8bin", seed=3)
    b = make_problem(tmp_path / "b", fmt="fbin", seed=3)
    for syn, out in ((a, tmp_path / "out_a"), (b, tmp_path / "out_b")):
        assert run_runner(curator_runner, syn, out, CURATOR).returncode == 0
    for cp in a.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "out_a", cp, k), ids_of(tmp_path / "out_b", cp, k))


def test_search_does_not_change_state(curator_runner, tmp_path):
    # Contract test: search-parameter sets A, B, A; the two runs of A return the same IDs.
    syn = make_problem(tmp_path / "e")
    a, b = CURATOR["search"]
    assert run_runner(curator_runner, syn, tmp_path / "out", {**CURATOR, "search": [a, b, a]}).returncode == 0
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "out", cp, 0), ids_of(tmp_path / "out", cp, 2))


def test_build_is_deterministic(curator_runner, tmp_path):
    # One build thread: two builds save the same bytes and return the same IDs.
    syn = make_problem(tmp_path / "e", n=2000, dim=8)
    cfg = {**CURATOR, "build": {**CURATOR["build"], "build_threads": 1}}
    for name in "ab":
        assert run_runner(curator_runner, syn, tmp_path / name, cfg, "--index-out", str(tmp_path / f"idx_{name}")
                          ).returncode == 0
    assert (tmp_path / "idx_a/index.curator").read_bytes() == (tmp_path / "idx_b/index.curator").read_bytes()
    for cp in syn.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "a", cp, k), ids_of(tmp_path / "b", cp, k))


def test_saved_index_gives_the_same_results(curator_runner, tmp_path):
    syn = make_problem(tmp_path / "e", permute=True)
    assert run_runner(curator_runner, syn, tmp_path / "built", CURATOR, "--index-out", str(tmp_path / "idx")
                      ).returncode == 0
    proc = run_runner(curator_runner, syn, tmp_path / "loaded", CURATOR, "--index-in", str(tmp_path / "idx"))
    assert proc.returncode == 0, proc.stderr
    built, loaded = summary_of(tmp_path / "built"), summary_of(tmp_path / "loaded")
    assert loaded["index_source"] == "loaded" and loaded["load_time_sec"] is not None
    assert loaded["build_time_sec"] == built["build_time_sec"] and loaded["build_peak_rss_bytes"] is None
    assert loaded["index_size_bytes"] == built["index_size_bytes"]
    assert loaded["curator"]["tree_stats"] == built["curator"]["tree_stats"]
    # The saved index holds no vectors.
    assert (tmp_path / "idx/index.curator").stat().st_size == built["index_size_bytes"]
    for cp in syn.gt:
        for k in (0, 1):
            assert np.array_equal(ids_of(tmp_path / "built", cp, k), ids_of(tmp_path / "loaded", cp, k))
    # An index built with other parameters is refused.
    for i, change in enumerate([{"nlist": 5}, {"max_sl_size": 31}, {"max_leaf_size": 33}, {"clus_niter": 19},
                                {"bf_capacity": 2}, {"bf_error_rate": 0.02}]):
        other = {**CURATOR, "build": {**CURATOR["build"], **change}}
        out = tmp_path / f"params{i}"
        assert run_runner(curator_runner, syn, out, other, "--index-in", str(tmp_path / "idx")).returncode != 0
        assert "index_params" in summary_of(out)["error"]
    # So is one built from another problem's input.
    syn2 = make_problem(tmp_path / "e2", seed=1)
    out = tmp_path / "other_input"
    assert run_runner(curator_runner, syn2, out, CURATOR, "--index-in", str(tmp_path / "idx")).returncode != 0
    assert "input_digest" in summary_of(out)["error"]
    # Loading checks the build host and index_env (runner.h).
    check_build_host(lambda out: run_runner(curator_runner, syn, out, CURATOR, "--index-in", str(tmp_path / "idx")),
                     tmp_path / "idx", tmp_path)


@pytest.mark.parametrize("config", [
    {**CURATOR, "build": {"n_clusters": 4}},
    {**CURATOR, "build": {"nlist": 1}},
    {**CURATOR, "build": {"nlist": 65, "max_leaf_size": 1024}},
    {**CURATOR, "build": {"nlist": 16, "max_leaf_size": 8}},
    {**CURATOR, "build": {"max_leaf_size": 1025}},
    {**CURATOR, "build": {"max_sl_size": 32.0}},
    {**CURATOR, "build": {"bf_error_rate": 1.0}},
    {**CURATOR, "build": {"build_threads": -1}},
    {**CURATOR, "search": [{"beam_size": 4}]},
    {**CURATOR, "search": [{"search_ef": 4}]},
    {**CURATOR, "search": [{"search_ef": 8, "beam_size": 0}]},
    {**CURATOR, "search": [{"search_ef": 8, "variance_boost": -0.1}]},
    {**CURATOR, "search": [{"search_ef": 8, "nprobe": 3}]},
    {**CURATOR, "update": {"execution": "single", "lazy": True}},
])
def test_invalid_parameters_fail(curator_runner, tmp_path, config):
    syn = make_problem(tmp_path / "e")
    proc = run_runner(curator_runner, syn, tmp_path / "out", config)
    assert proc.returncode != 0
    assert summary_of(tmp_path / "out")["status"] == "failed"


def test_version(curator_runner):
    info = json.loads(subprocess.run([str(curator_runner), "--version"], capture_output=True, text=True,
                                     check=True).stdout)
    assert info["name"] == "curator" and len(info["index_version"]) == 16
    assert info["capabilities"]["save_index"] is True
    assert "-mavx2" in info["build"]["cxx_flags"]


def test_run_script_index_cache(curator_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    config = tmp_path / "curator.json"
    config.write_text(json.dumps(CURATOR))
    quiet = {"sha_cache": None, "index_cache": tmp_path / "cache", "log": lambda *_: None}
    args = (curator_runner, syn.root, syn.base_path, syn.query_path, config)
    assert run(*args, tmp_path / "runs/a", **quiet)["status"] == "ok"
    assert run(*args, tmp_path / "runs/b", **quiet)["status"] == "ok"
    assert json.loads((tmp_path / "runs/b/run_info.json").read_text())["index_cache"]["state"] == "hit"
    for cp in syn.gt:
        assert np.array_equal(ids_of(tmp_path / "runs/a", cp, 0), ids_of(tmp_path / "runs/b", cp, 0))


# ---------------------------------------------------------------------------
# Label path (the expression is one label predicate)


def test_label_path(curator_runner, ground_truth_tool, tmp_path):
    a, b = CURATOR["search"]
    exp, out = run_generated(curator_runner, tmp_path, LABEL_CONFIG, {**CURATOR, "search": [a, b, a]},
                             ground_truth_tool=ground_truth_tool, index_cache=tmp_path / "cache")
    summary = summary_of(out)
    assert summary["curator"]["search_path"] == "label" and summary["curator"]["label_count"] > 0
    # Curator filters by the label itself: the shared evaluator is not used,
    # and the benchmark adds nothing to the method.
    assert summary["condition_index_build_sec"] is None and summary["condition_index_bytes"] is None
    assert summary["aux_size_bytes"] == 0
    check_valid(exp, out, 1)
    for op in exp.search_ops:
        assert np.array_equal(ids_of(out, op["checkpoint"], 0), ids_of(out, op["checkpoint"], 2))
        stats = json.loads((out / f"search/{op['checkpoint']}/1/stats.json").read_text())
        assert stats["search_path"] == "label" and stats["qualified_count_mean"] is None
    check_recall(evaluate(exp.root, [out], tmp_path / "res"), 0.95)
    # The same results from the cached index.
    _, again = run_generated(curator_runner, tmp_path, LABEL_CONFIG, {**CURATOR, "search": [a, b, a]}, name="again",
                             ground_truth_tool=ground_truth_tool, index_cache=tmp_path / "cache")
    assert json.loads((again / "run_info.json").read_text())["index_cache"]["state"] == "hit"
    for op in exp.search_ops:
        for k in range(3):
            assert np.array_equal(ids_of(out, op["checkpoint"], k), ids_of(again, op["checkpoint"], k))


def test_label_index_of_another_attribute_is_not_reused(curator_runner, ground_truth_tool, tmp_path):
    # Two problems with the same build input whose label predicates name
    # different label attributes: the label path grants that attribute's labels.
    cfg = copy.deepcopy(LABEL_CONFIG)
    cfg["attributes"] = [*cfg["attributes"], {**cfg["attributes"][0], "name": "tag2"}]
    gen(tmp_path, ground_truth_tool, cfg, name="on_tag")
    gen(tmp_path, ground_truth_tool, {**cfg, "predicates": [{"id": "A", "attribute": "tag2"}]}, name="on_tag2")
    on_tag, on_tag2 = Problem(tmp_path / "on_tag"), Problem(tmp_path / "on_tag2")
    assert on_tag.ops[0]["input_digest"] == on_tag2.ops[0]["input_digest"]
    data = tmp_path / "data_fvecs"
    exp = [SimpleNamespace(root=e.root, base_path=data / "base.fvecs", query_path=data / "query.fvecs")
           for e in (on_tag, on_tag2)]
    idx = tmp_path / "idx"
    assert run_runner(curator_runner, exp[0], tmp_path / "tag", CURATOR, "--index-out", str(idx)).returncode == 0
    out = tmp_path / "tag2"
    assert run_runner(curator_runner, exp[1], out, CURATOR, "--index-in", str(idx)).returncode != 0
    assert "label_attribute" in summary_of(out)["error"]


def index_key_of(curator_runner, exp_dir: Path, config_path: Path) -> dict:
    proc = subprocess.run([str(curator_runner), "--index-key", "--problem", str(exp_dir), "--config",
                           str(config_path)], check=True, capture_output=True, text=True)
    reply = json.loads(proc.stdout)
    assert reply["status"] == "ok"
    return reply["index_key"]


def test_index_key_holds_the_search_path(curator_runner, ground_truth_tool, tmp_path):
    # The label path and the bitmap path build different indexes from the
    # same build input; the index key (and so the run script's cache key)
    # tells them apart, whatever attributes the predicates name.
    cache = tmp_path / "cache"
    label_exp, label = run_generated(curator_runner, tmp_path, LABEL_CONFIG, CURATOR, name="label",
                                     ground_truth_tool=ground_truth_tool, index_cache=cache)
    bitmap_exp, bitmap = run_generated(curator_runner, tmp_path, {**CONFIG, "name": "bitmap"}, CURATOR, name="bitmap",
                                       ground_truth_tool=ground_truth_tool, index_cache=cache)
    assert label_exp.ops[0]["input_digest"] == bitmap_exp.ops[0]["input_digest"]
    config = tmp_path / "label.json"
    keys = [index_key_of(curator_runner, e.root, config) for e in (label_exp, bitmap_exp)]
    assert [(k["search_path"], k["label_attribute"]) for k in keys] == [("label", "tag"), ("bitmap", None)]
    for out in (label, bitmap):
        assert json.loads((out / "run_info.json").read_text())["index_cache"]["state"] == "stored"
    # The key is what loading compares: the label run's own entry loads.
    _, again = run_generated(curator_runner, tmp_path, LABEL_CONFIG, CURATOR, name="again",
                             ground_truth_tool=ground_truth_tool, index_cache=cache)
    assert json.loads((again / "run_info.json").read_text())["index_cache"]["state"] == "hit"


def test_label_conditions_need_one_label(curator_runner, ground_truth_tool, tmp_path):
    exp_dir, base_path, query_path = gen(tmp_path, ground_truth_tool, LABEL_CONFIG, name="exp")
    filters = next((exp_dir / "workloads").iterdir()) / "filters.jsonl"
    lines = filters.read_text().splitlines()
    lines[0] = json.dumps({"A": {"labels": [0, 1]}})
    filters.write_text("".join(line + "\n" for line in lines))
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(CURATOR))
    proc = subprocess.run([str(curator_runner), "--problem", str(exp_dir), "--base", str(base_path),
                           "--query", str(query_path), "--config", str(cfg), "--out", str(tmp_path / "out")],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    summary = summary_of(tmp_path / "out")
    assert summary["status"] == "unsupported" and "exactly one label" in summary["error"]
    assert summary["build_time_sec"] is None


# ---------------------------------------------------------------------------
# Dynamic problems (generated with the configs of test_dynamic.py)


@pytest.mark.parametrize("operation", ["insert", "delete", "update_attr"])
@pytest.mark.parametrize("execution", ["single", "batch"])
def test_bitmap_path_follows_the_updates(curator_runner, ground_truth_tool, tmp_path, operation, execution):
    a, b = CURATOR["search"]
    # Search sets A, B, A at every checkpoint: the contract test after updates.
    config = {**CURATOR, "search": [a, b, a],
              "update": {"execution": execution, "condition_index": REFRESH[execution]}}
    exp, out = run_generated(curator_runner, tmp_path, dynamic_config(operation), config,
                             ground_truth_tool=ground_truth_tool)
    check_valid(exp, out, 1)
    for op in exp.search_ops:
        assert np.array_equal(ids_of(out, op["checkpoint"], 0), ids_of(out, op["checkpoint"], 2))
    check_recall(evaluate(exp.root, [out], tmp_path / "res"), 0.95)
    for op in exp.update_ops:
        summary = json.loads((out / f"updates/{op['op_id']}/summary.json").read_text())
        assert summary["execution"] == execution
        # single runs rebuild the condition index after each update, batch
        # runs before the next search (both modes are covered).
        if execution == "single":
            assert (summary["condition_index_seconds"] == 0.0) == (operation == "delete")
        else:
            assert summary["condition_index_seconds"] is None
        n_samples = op["count"] if execution == "single" else 1
        assert np.load(out / f"updates/{op['op_id']}/seconds.npy").shape == (n_samples,)
    if operation == "insert":
        last = json.loads((out / f"updates/{exp.update_ops[-1]['op_id']}/summary.json").read_text())
        assert last["stats"]["ntotal"] == exp.update_ops[-1]["first_id"] + exp.update_ops[-1]["count"]


@pytest.mark.parametrize("operation", ["insert", "delete"])
@pytest.mark.parametrize("execution", ["single", "batch"])
def test_label_path_follows_the_updates(curator_runner, ground_truth_tool, tmp_path, operation, execution):
    # Inserted IDs are granted their labels; deleted IDs lose them.
    cfg = {**dynamic_config(operation), "predicates": LABEL_CONFIG["predicates"],
           "selectivities": LABEL_CONFIG["selectivities"]}
    config = {**CURATOR, "update": {"execution": execution}}
    exp, out = run_generated(curator_runner, tmp_path, cfg, config, ground_truth_tool=ground_truth_tool)
    assert summary_of(out)["curator"]["search_path"] == "label"
    check_valid(exp, out, 1)
    check_recall(evaluate(exp.root, [out], tmp_path / "res"), 0.95)
    for op in exp.update_ops:
        summary = json.loads((out / f"updates/{op['op_id']}/summary.json").read_text())
        assert summary["condition_index_seconds"] is None


def test_loaded_index_takes_inserts_as_a_built_one(curator_runner, ground_truth_tool, tmp_path):
    cache = tmp_path / "cache"
    exp, a = run_generated(curator_runner, tmp_path, dynamic_config("insert"), CURATOR, name="a",
                           ground_truth_tool=ground_truth_tool, index_cache=cache)
    _, b = run_generated(curator_runner, tmp_path, dynamic_config("insert"), CURATOR, name="b",
                         ground_truth_tool=ground_truth_tool, index_cache=cache)
    assert json.loads((b / "run_info.json").read_text())["index_cache"]["state"] == "hit"
    for op in exp.search_ops:
        for k in (0, 1):
            assert np.array_equal(ids_of(a, op["checkpoint"], k), ids_of(b, op["checkpoint"], k))


def test_mutation_only(curator_runner, ground_truth_tool, tmp_path):
    cfg = mutation_only(dynamic_config("update_attr"))
    exp, out = run_generated(curator_runner, tmp_path, cfg, {**CURATOR, "search": []},
                             ground_truth_tool=ground_truth_tool)
    assert not (out / "search").exists() and len(exp.update_ops) == len(list((out / "updates").iterdir()))


def test_failed_save_is_reported(curator_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    check_failed_save(lambda out, idx: run_runner(curator_runner, syn, out, CURATOR, "--index-out", str(idx)),
                      tmp_path, "index.curator")
