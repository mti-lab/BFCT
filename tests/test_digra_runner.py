"""Tests of the DIGRA runner.

The DIGRA runner builds against the patched DIGRA sources that
``python -m bfct_bench.fetch digra`` clones. Set BFCT_BENCH_DIGRA_SOURCE to
that clone, and the runner is built with CMake into a temporary directory once
per session. Set BFCT_BENCH_RUNNER_BUILD to an existing build directory
configured with DIGRA_SOURCE_DIR to reuse it instead. Without either, the
tests are skipped.

DIGRA answers one range predicate on an int32 attribute, so the problems
here are generated with the generator's test config reduced to its range
predicate on ``price``.
"""

from __future__ import annotations

import copy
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
from test_bfct_runner import check_build_host, check_failed_save, check_memory_fields
from test_dynamic import STEPS, mutation_only, replay_states
from test_generate import CONFIG, gen

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def digra_runner(tmp_path_factory) -> Path:
    build = os.environ.get("BFCT_BENCH_RUNNER_BUILD")
    if build is not None and (Path(build) / "digra" / "digra_runner").exists():
        return (Path(build) / "digra" / "digra_runner").resolve()
    source = os.environ.get("BFCT_BENCH_DIGRA_SOURCE")
    if source is None:
        pytest.skip("set BFCT_BENCH_DIGRA_SOURCE (or BFCT_BENCH_RUNNER_BUILD) to test the DIGRA runner")
    if shutil.which("cmake") is None:
        pytest.skip("cmake is not available")
    build = str(tmp_path_factory.mktemp("digra_build"))
    subprocess.run(["cmake", "-S", str(PROJECT_ROOT / "runners"), "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    f"-DDIGRA_SOURCE_DIR={source}"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", build, "-j", "--target", "digra_runner"], check=True, capture_output=True)
    return Path(build) / "digra" / "digra_runner"


# The generated problems have 2000 IDs with few distinct vectors, so most
# distances tie. The first search set is a small one, as in the paper's sweeps.
DIGRA = {"name": "digra", "build": {"M": 8, "ef_construction": 40},
         "search": [{"ef_search": 8}, {"ef_search": 2000}]}


def digra_config(operation: str | None = None, predicate: str = "price", **dynamic) -> dict:
    """The generator's test config with one predicate, optionally with updates."""

    cfg = copy.deepcopy(CONFIG)
    cfg["predicates"] = [{"id": "P", "attribute": predicate}]
    if operation is not None:
        cfg["dynamic"] = {"operation": operation, "steps": STEPS, "final_ratio": 0.4, **dynamic}
    return cfg


def problem(tmp_path: Path, tool: Path, name: str, cfg: dict) -> Path:
    exp_dir = tmp_path / name
    if not exp_dir.exists():
        gen(tmp_path, tool, cfg, name=name)
    return exp_dir


def run_direct(runner: Path, tmp_path: Path, exp_dir: Path, out: Path, config: dict, *extra: str,
               fmt: str = "fvecs") -> subprocess.CompletedProcess:
    """Start the runner directly (without the run script's checks)."""

    config_path = out.parent / f"{out.name}.json"
    config_path.write_text(json.dumps(config))
    data = tmp_path / f"data_{fmt}"
    return subprocess.run([str(runner), "--problem", str(exp_dir), "--base", str(data / f"base.{fmt}"),
                           "--query", str(data / f"query.{fmt}"), "--config", str(config_path), "--out", str(out),
                           *extra], check=False, capture_output=True, text=True)


def run_script(runner: Path, tmp_path: Path, exp_dir: Path, name: str, config: dict, **run_args) -> Path:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(config))
    out = tmp_path / f"runs/{name}"
    data = tmp_path / "data_fvecs"
    assert run(runner, exp_dir, data / "base.fvecs", data / "query.fvecs", path, out, sha_cache=None,
               log=lambda *_: None, **run_args)["status"] == "ok", (out / "runner.log").read_text()
    return out


def summary_of(out: Path) -> dict:
    return json.loads((out / "summary.json").read_text())


def ids_of(out: Path, cp: str, k: int) -> np.ndarray:
    return np.load(out / f"search/{cp}/{k}/ids.npy")


def same_ids(a: Path, b: Path, exp: Problem, sets: int = 2) -> bool:
    return all(np.array_equal(ids_of(a, op["checkpoint"], k), ids_of(b, op["checkpoint"], k))
               for op in exp.search_ops for k in range(sets))


# ---------------------------------------------------------------------------
# Static problems


@pytest.mark.parametrize("fmt", ["fvecs", "u8bin"])
def test_static_results_match_the_condition(digra_runner, ground_truth_tool, tmp_path, fmt):
    exp_dir, base, query = gen(tmp_path, ground_truth_tool, digra_config(), fmt=fmt)
    config = tmp_path / "digra.json"
    config.write_text(json.dumps(DIGRA))
    out = tmp_path / "out"
    assert run(digra_runner, exp_dir, base, query, config, out, sha_cache=None, log=lambda *_: None)["status"] == "ok"
    summary = summary_of(out)
    assert summary["status"] == "ok" and summary["index_source"] == "built"
    assert summary["vector_mode"] == ("float32" if fmt == "u8bin" else "native")
    assert summary["index_size_bytes"] > 0 and summary["build_peak_rss_bytes"] > 0
    assert 0 < summary["search_rss_bytes"] <= summary["peak_rss_bytes"]
    check_memory_fields(summary)
    assert summary["aux_size_bytes"] == 0  # DIGRA keeps the attribute itself
    # DIGRA evaluates its conditions itself: no shared condition evaluator.
    assert summary["condition_index_build_sec"] is None and summary["condition_index_bytes"] is None
    assert summary["index_stats"] == {"attribute": "price"}
    exp = Problem(exp_dir)
    all_ids = np.arange(exp.dataset["base"]["count"])
    for op in exp.search_ops:
        cp = op["checkpoint"]
        conds = exp.conditions(op["workload"])
        for k in range(2):
            ids = ids_of(out, cp, k)
            assert not (out / f"search/{cp}/{k}/filter_ms.npy").exists()
            for j, q in enumerate(exp.query_rows(cp)):
                got = ids[j][ids[j] >= 0]
                assert len(set(got.tolist())) == got.size, "duplicate IDs"
                assert np.all(ids[j][got.size:] == -1), "padding must follow the results"
                match = conds[q].matches(all_ids, exp.predicates, exp.attributes)
                # Every returned ID matches (patch 0006 also checks the point
                # upstream returned unchecked from a tree leaf).
                assert np.all(match[got])
    rows = evaluate(exp_dir, [out], tmp_path / "res")
    assert all(r["recall_tie"] >= 0.9 for r in rows), [r["recall_tie"] for r in rows]


def test_uint8_and_float32_files_give_the_same_ids(digra_runner, ground_truth_tool, tmp_path):
    outs = {}
    for fmt in ("u8bin", "fvecs"):
        exp_dir, _, _ = gen(tmp_path / fmt, ground_truth_tool, digra_config(), fmt=fmt)
        outs[fmt] = tmp_path / f"out_{fmt}"
        assert run_direct(digra_runner, tmp_path / fmt, exp_dir, outs[fmt], DIGRA, fmt=fmt).returncode == 0
    assert same_ids(outs["u8bin"], outs["fvecs"], Problem(exp_dir))


def test_search_does_not_change_state(digra_runner, ground_truth_tool, tmp_path):
    # Contract test: search-parameter sets A, B, A; the two runs of A return the same IDs.
    exp_dir = problem(tmp_path, ground_truth_tool, "exp", digra_config())
    a, b = DIGRA["search"]
    out = tmp_path / "out"
    assert run_direct(digra_runner, tmp_path, exp_dir, out, {**DIGRA, "search": [a, b, a]}).returncode == 0
    for op in Problem(exp_dir).search_ops:
        assert np.array_equal(ids_of(out, op["checkpoint"], 0), ids_of(out, op["checkpoint"], 2))


def test_build_is_deterministic_and_follows_the_seed(digra_runner, ground_truth_tool, tmp_path):
    exp_dir = problem(tmp_path, ground_truth_tool, "exp", digra_config())
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        cfg = {**DIGRA, "build": {**DIGRA["build"], "seed": seed, "build_threads": 1}}
        assert run_direct(digra_runner, tmp_path, exp_dir, tmp_path / name, cfg, "--index-out",
                          str(tmp_path / f"idx_{name}")).returncode == 0
    index = {n: (tmp_path / f"idx_{n}/index.digra").read_bytes() for n in "abc"}
    assert index["a"] == index["b"] and index["a"] != index["c"]
    assert same_ids(tmp_path / "a", tmp_path / "b", Problem(exp_dir))


def test_saved_index_gives_the_same_results(digra_runner, ground_truth_tool, tmp_path):
    exp_dir = problem(tmp_path, ground_truth_tool, "exp", digra_config())
    built, loaded, idx = tmp_path / "built", tmp_path / "loaded", tmp_path / "idx"
    assert run_direct(digra_runner, tmp_path, exp_dir, built, DIGRA, "--index-out", str(idx)).returncode == 0
    proc = run_direct(digra_runner, tmp_path, exp_dir, loaded, DIGRA, "--index-in", str(idx))
    assert proc.returncode == 0, proc.stderr
    b, ld = summary_of(built), summary_of(loaded)
    assert ld["index_source"] == "loaded" and ld["load_time_sec"] is not None
    assert ld["build_time_sec"] == b["build_time_sec"] and ld["build_peak_rss_bytes"] is None
    assert ld["index_size_bytes"] == b["index_size_bytes"]
    # The saved file leaves out the vectors (patch 0004): its size is the
    # index size, and loading takes the vectors from the base file.
    assert (idx / "index.digra").stat().st_size == b["index_size_bytes"]
    assert same_ids(built, loaded, Problem(exp_dir))
    # An index built with other parameters is refused.
    for i, change in enumerate([{"M": 9}, {"ef_construction": 41}, {"seed": 1}]):
        out = tmp_path / f"params{i}"
        other = {**DIGRA, "build": {**DIGRA["build"], **change}}
        assert run_direct(digra_runner, tmp_path, exp_dir, out, other, "--index-in", str(idx)).returncode != 0
        assert "index_params" in summary_of(out)["error"]
    # So is one built from another problem's input.
    other_dir = problem(tmp_path, ground_truth_tool, "other", {**digra_config(), "seed": 8})
    out = tmp_path / "other_input"
    assert run_direct(digra_runner, tmp_path, other_dir, out, DIGRA, "--index-in", str(idx)).returncode != 0
    assert "input_digest" in summary_of(out)["error"]
    # Loading checks the build host and index_env (runner.h).
    check_build_host(lambda out: run_direct(digra_runner, tmp_path, exp_dir, out, DIGRA, "--index-in", str(idx)),
                     idx, tmp_path)


def test_index_on_another_attribute_is_not_reused(digra_runner, ground_truth_tool, tmp_path):
    # Two problems with the same build input whose predicates filter
    # different int32 attributes: DIGRA's tree is built on the predicate's.
    cfg = digra_config()
    cfg["attributes"] = [*cfg["attributes"], {"name": "rank", "kind": "numeric", "dtype": "int32",
                                              "distribution": "uniform", "min": 0, "max": 99}]
    on_price = problem(tmp_path, ground_truth_tool, "on_price", cfg)
    on_rank_cfg = {**cfg, "predicates": [{"id": "P", "attribute": "rank"}]}
    on_rank = problem(tmp_path, ground_truth_tool, "on_rank", on_rank_cfg)
    assert Problem(on_price).ops[0]["input_digest"] == Problem(on_rank).ops[0]["input_digest"]
    # The runner refuses an index saved for the other attribute.
    idx = tmp_path / "idx"
    proc = run_direct(digra_runner, tmp_path, on_price, tmp_path / "price", DIGRA, "--index-out", str(idx))
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "rank"
    assert run_direct(digra_runner, tmp_path, on_rank, out, DIGRA, "--index-in", str(idx)).returncode != 0
    assert "index_params" in summary_of(out)["error"] and "rank" in summary_of(out)["error"]
    # The run script's cache keeps the two apart.
    cache = tmp_path / "cache"
    a = run_script(digra_runner, tmp_path, on_price, "a", DIGRA, index_cache=cache)
    b = run_script(digra_runner, tmp_path, on_rank, "b", DIGRA, index_cache=cache)
    for out in (a, b):
        assert json.loads((out / "run_info.json").read_text())["index_cache"]["state"] == "stored"


def test_loading_rejects_another_dimension(digra_runner, ground_truth_tool, tmp_path):
    # A saved file whose dimension differs from the base vectors fails before
    # any vector is copied (patch 0004).
    exp_dir = problem(tmp_path, ground_truth_tool, "exp", digra_config())
    idx = tmp_path / "idx"
    proc = run_direct(digra_runner, tmp_path, exp_dir, tmp_path / "built", DIGRA, "--index-out", str(idx))
    assert proc.returncode == 0, proc.stderr
    data = bytearray((idx / "index.digra").read_bytes())
    # Layout of patch 0001: 8-byte magic, uint32 version, uint32 dim.
    data[12:16] = (100).to_bytes(4, "little")
    (idx / "index.digra").write_bytes(bytes(data))
    out = tmp_path / "loaded"
    assert run_direct(digra_runner, tmp_path, exp_dir, out, DIGRA, "--index-in", str(idx)).returncode != 0
    assert "dimension 100" in summary_of(out)["error"]


@pytest.mark.parametrize("config", [
    {**DIGRA, "build": {"max_degree": 8}},
    {**DIGRA, "build": {"M": 1}},
    {**DIGRA, "build": {"M": 16.0}},
    {**DIGRA, "build": {"seed": -1}},
    {**DIGRA, "build": {"seed": 2**32}},
    {**DIGRA, "build": {"build_threads": 2}},
    {**DIGRA, "build": {"build_threads": 0}},
    {**DIGRA, "search": [{"ef": 4}]},
    {**DIGRA, "search": [{"ef_search": 0}]},
    {**DIGRA, "update": {"execution": "single", "lazy": True}},
])
def test_invalid_parameters_fail(digra_runner, ground_truth_tool, tmp_path, config):
    exp_dir = problem(tmp_path, ground_truth_tool, "exp", digra_config())
    out = tmp_path / "out"
    assert run_direct(digra_runner, tmp_path, exp_dir, out, config).returncode != 0
    assert summary_of(out)["status"] == "failed"


@pytest.mark.parametrize("cfg,reason", [
    (CONFIG, "one range predicate"),
    ({**digra_config(predicate="tag"), "selectivities": [0.9]}, "range predicates only"),
    (digra_config(predicate="score"), "attribute score is float32"),
    (digra_config("update_attr", attribute="price"), "no attribute update"),
])
def test_unsupported_problems(digra_runner, ground_truth_tool, tmp_path, cfg, reason):
    exp_dir = problem(tmp_path, ground_truth_tool, "exp", cfg)
    out = tmp_path / "out"
    proc = run_direct(digra_runner, tmp_path, exp_dir, out, DIGRA)
    assert proc.returncode == 0, proc.stderr
    summary = summary_of(out)
    assert summary["status"] == "unsupported" and reason in summary["error"]
    assert not (out / "search").exists()


def test_several_intervals_are_unsupported(digra_runner, ground_truth_tool, tmp_path):
    exp_dir = problem(tmp_path, ground_truth_tool, "exp", digra_config())
    exp = Problem(exp_dir)
    path = exp_dir / f"workloads/{exp.search_ops[0]['workload']}/filters.jsonl"
    lines = path.read_text().splitlines()
    lines[0] = json.dumps({"P": {"intervals": [[0.5, 10.5], [20.5, 30.5]]}})
    path.write_text("".join(line + "\n" for line in lines))
    out = tmp_path / "out"
    assert run_direct(digra_runner, tmp_path, exp_dir, out, DIGRA).returncode == 0
    assert summary_of(out)["status"] == "unsupported" and "several intervals" in summary_of(out)["error"]


def test_version(digra_runner):
    info = json.loads(subprocess.run([str(digra_runner), "--version"], capture_output=True, text=True,
                                     check=True).stdout)
    assert info["name"] == "digra" and len(info["index_version"]) == 16
    assert info["capabilities"]["save_index"] is True
    assert info["capabilities"]["predicate_kinds"] == ["range"]
    assert "-march=native" in info["build"]["cxx_flags"] and "-mavx512f" not in info["build"]["cxx_flags"]


def test_run_script_index_cache(digra_runner, ground_truth_tool, tmp_path):
    exp_dir = problem(tmp_path, ground_truth_tool, "exp", digra_config())
    cache = tmp_path / "cache"
    a = run_script(digra_runner, tmp_path, exp_dir, "a", DIGRA, index_cache=cache)
    b = run_script(digra_runner, tmp_path, exp_dir, "b", DIGRA, index_cache=cache)
    assert json.loads((b / "run_info.json").read_text())["index_cache"]["state"] == "hit"
    assert same_ids(a, b, Problem(exp_dir))


# ---------------------------------------------------------------------------
# Dynamic problems


# Upstream DIGRA returned erased points: searchBaseLayer0 did not check the
# deleted flag on its splitPoint branch. Patch 0006 checks it; every returned
# ID must be live and match.
@pytest.mark.parametrize("operation", ["insert", "delete"])
def test_digra_follows_the_updates(digra_runner, ground_truth_tool, tmp_path, operation):
    exp_dir = problem(tmp_path, ground_truth_tool, f"exp_{operation}", digra_config(operation))
    exp = Problem(exp_dir)
    a, b = DIGRA["search"]
    outs = {}
    for execution in ("single", "batch"):
        # Search sets A, B, A at every checkpoint: the contract test after updates.
        config = {**DIGRA, "search": [a, b, a], "update": {"execution": execution}}
        outs[execution] = run_script(digra_runner, tmp_path, exp_dir, execution, config)
    out = outs["single"]
    # A dynamic run records the RSS after the build, not the search peak.
    check_memory_fields(summary_of(out), static=False)
    # Both executions apply the same calls in the same order.
    assert same_ids(outs["single"], outs["batch"], exp, sets=3)
    all_ids = np.arange(exp.dataset["base"]["count"])
    for op, live, attrs in replay_states(exp):
        cp = op["checkpoint"]
        conds = exp.conditions(op["workload"])
        ids = [ids_of(out, cp, k) for k in range(3)]
        assert np.array_equal(ids[0], ids[2])
        for j, q in enumerate(exp.query_rows(cp)):
            got = ids[1][j][ids[1][j] >= 0]
            assert len(set(got.tolist())) == got.size, "duplicate IDs"
            match = conds[q].matches(all_ids, exp.predicates, attrs)
            # Every returned ID is live and matches.
            assert np.all((match & live)[got]), f"{cp}: query {q} returned an invalid ID"
    rows = evaluate(exp.root, [out], tmp_path / "res")
    assert all(r["status"] == "ok" and r["invalid_ids"] == 0 for r in rows)
    assert all(r["recall_tie"] >= 0.7 for r in rows), [r["recall_tie"] for r in rows]
    for execution, o in outs.items():
        for op in exp.update_ops:
            summary = json.loads((o / f"updates/{op['op_id']}/summary.json").read_text())
            assert summary["execution"] == execution and summary["condition_index_seconds"] is None
            n_samples = op["count"] if execution == "single" else 1
            assert np.load(o / f"updates/{op['op_id']}/seconds.npy").shape == (n_samples,)
    added = sum(op["count"] for op in exp.update_ops if op["op"] != "delete")
    last = json.loads((out / f"updates/{exp.update_ops[-1]['op_id']}/summary.json").read_text())
    assert last["stats"]["points"] == exp.ops[0]["count"] + added


@pytest.mark.parametrize("operation", ["insert", "delete"])
def test_loaded_index_takes_updates_as_a_built_one(digra_runner, ground_truth_tool, tmp_path, operation):
    exp_dir = problem(tmp_path, ground_truth_tool, f"exp_{operation}", digra_config(operation))
    cache = tmp_path / "cache"
    a = run_script(digra_runner, tmp_path, exp_dir, "a", DIGRA, index_cache=cache)
    b = run_script(digra_runner, tmp_path, exp_dir, "b", DIGRA, index_cache=cache)
    assert json.loads((b / "run_info.json").read_text())["index_cache"]["state"] == "hit"
    assert same_ids(a, b, Problem(exp_dir))


def test_index_saved_by_a_static_run_takes_the_updates_of_another(digra_runner, ground_truth_tool, tmp_path):
    # A static problem and a delete problem share the build input, so the run
    # script's cache gives the delete run the index the static run saved. The
    # loaded index must behave as the one the delete run builds.
    static_dir = problem(tmp_path, ground_truth_tool, "static", digra_config())
    drift_dir = problem(tmp_path, ground_truth_tool, "drift", digra_config("delete"))
    static, drift = Problem(static_dir), Problem(drift_dir)
    assert static.ops[0]["input_digest"] == drift.ops[0]["input_digest"]
    idx = tmp_path / "idx"
    assert run_direct(digra_runner, tmp_path, static_dir, tmp_path / "static_out", DIGRA, "--index-out",
                      str(idx)).returncode == 0
    built, loaded = tmp_path / "built", tmp_path / "loaded"
    assert run_direct(digra_runner, tmp_path, drift_dir, built, DIGRA).returncode == 0
    proc = run_direct(digra_runner, tmp_path, drift_dir, loaded, DIGRA, "--index-in", str(idx))
    assert proc.returncode == 0, proc.stderr
    sizes = {summary_of(o)["index_size_bytes"] for o in (tmp_path / "static_out", built, loaded)}
    assert len(sizes) == 1
    assert same_ids(built, loaded, drift)


@pytest.mark.parametrize("operation", ["insert", "delete"])
def test_digra_mutation_only(digra_runner, ground_truth_tool, tmp_path, operation):
    cfg = mutation_only(digra_config(operation))
    exp_dir = problem(tmp_path, ground_truth_tool, "exp", cfg)
    out = run_script(digra_runner, tmp_path, exp_dir, "digra", {**DIGRA, "search": []})
    exp = Problem(exp_dir)
    assert not (out / "search").exists() and len(exp.update_ops) == len(list((out / "updates").iterdir()))
    # Without a predicate, DIGRA holds the only int32 attribute.
    assert summary_of(out)["index_stats"]["attribute"] == "price"


def test_failed_save_is_reported(digra_runner, ground_truth_tool, tmp_path):
    exp_dir = problem(tmp_path, ground_truth_tool, "exp", digra_config())
    check_failed_save(lambda out, idx: run_direct(digra_runner, tmp_path, exp_dir, out, DIGRA, "--index-out", str(idx)),
                      tmp_path, "index.digra")
