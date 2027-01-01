"""Tests of the subset tool and the tuning with a fake runner."""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from bfct_bench.evaluate import evaluate
from bfct_bench.problem import FormatError, Problem, sha256_file
from bfct_bench.subset import make_subset
from bfct_bench.tune import (
    Tuning,
    choose_value,
    coarse_grid,
    dynamic_values,
    extra_values,
    lattice_between,
    min_recall,
    parallel_jobs,
    parse_args,
    production_values,
    threshold,
    tune,
    unreachable_at,
)
from synthetic import make_problem, write_run_output

# A runner whose results depend on one search parameter "ef": for workload w,
# a query gets its ground truth when ef >= need[w] and nothing otherwise, so
# the recall of w is 0 below need[w] and 1 from it. It saves an empty index
# (unless FAKE_SAVE_INDEX is "0") and records every run, with "index" "out"
# when it builds and saves the index and "in" when it loads it.
FAKE_RUNNER = f"""#!{sys.executable}
import hashlib, json, os, sys
import numpy as np
args = sys.argv[1:]
if args == ["--version"]:
    print(json.dumps({{"name": "fake", "version": "0", "index_version": "0",
                      "capabilities": {{"save_index": os.environ.get("FAKE_SAVE_INDEX", "1") == "1"}}}}))
    sys.exit(0)
if args[0] == "--index-key":
    print(json.dumps({{"status": "ok", "index_key": {{}}}}))
    sys.exit(0)
opts = dict(zip(args[::2], args[1::2]))
exp, out = opts["--problem"], opts["--out"]
config = json.load(open(opts["--config"]))
index = "out" if "--index-out" in opts else "in" if "--index-in" in opts else None
if index == "out":
    os.makedirs(opts["--index-out"])
with open(os.path.join(os.path.dirname(sys.argv[0]), "calls.log"), "a") as f:
    f.write(json.dumps({{"problem": exp, "ef": [s["ef"] for s in config["search"]], "index": index}}) + "\\n")
for line in open(os.path.join(exp, "ops.jsonl")):
    op = json.loads(line)
    if op["op"] != "search":
        continue
    gt = np.load(os.path.join(exp, "checkpoints", op["checkpoint"], "gt.npy"))
    for k, params in enumerate(config["search"]):
        d = os.path.join(out, "search", op["checkpoint"], str(k))
        os.makedirs(d)
        ids = gt if params["ef"] >= params["need"][op["workload"]] else np.full_like(gt, -1)
        np.save(os.path.join(d, "ids.npy"), ids)
        np.save(os.path.join(d, "latency_ms.npy"), np.ones(gt.shape[0]))
digest = hashlib.sha256(open(os.path.join(exp, "manifest.json"), "rb").read()).hexdigest()
json.dump({{"status": "ok", "error": None, "runner": {{"name": "fake", "version": "0"}}, "config": config,
           "manifest_sha256": digest, "peak_rss_bytes": 1000}}, open(os.path.join(out, "summary.json"), "w"))
"""


@pytest.fixture
def fake_runner(tmp_path) -> Path:
    path = tmp_path / "bin/fake_runner"
    path.parent.mkdir()
    path.write_text(FAKE_RUNNER, encoding="utf-8")
    path.chmod(0o755)
    return path


def calls(runner: Path) -> list[dict]:
    log = runner.parent / "calls.log"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


# ---------------------------------------------------------------------------
# Subset


def test_subset_cuts_rows_from_the_source(tmp_path):
    exp = make_problem(tmp_path / "exp", nq=12)
    sub = Problem(make_subset(exp.root, tmp_path / "sub", 5, seed=3))
    sub.verify_files()
    source = Problem(exp.root)
    assert sub.ops[0] == source.ops[0]  # same build, so the index cache entry is shared
    assert sub.manifest["subset"] == {"source_manifest_sha256": source.manifest_sha256, "queries": 5, "seed": 3,
                                      "workloads": ["wide", "narrow", "point"]}
    for op in sub.search_ops:
        cp = op["checkpoint"]
        rows = sub.query_rows(cp)
        assert rows.shape == (5,) and np.all(np.diff(rows) > 0)
        np.testing.assert_array_equal(sub.ground_truth(cp), exp.gt[cp][rows])
        offsets, ids = sub.ground_truth_ties(cp, sub.ground_truth(cp))
        for j, row in enumerate(rows.tolist()):
            np.testing.assert_array_equal(ids[offsets[j]:offsets[j + 1]], exp.ties[cp][row])
        np.testing.assert_array_equal(sub.matches(cp), source.matches(cp)[rows])
        assert sub.manifest["ground_truth"][cp]["live_count"] == 400


def test_subset_of_one_workload_samples_the_same_queries(tmp_path):
    exp = make_problem(tmp_path / "exp", nq=12)
    all_ = Problem(make_subset(exp.root, tmp_path / "all", 4, seed=1))
    one = Problem(make_subset(exp.root, tmp_path / "one", 4, seed=1, workloads=["narrow"]))
    assert [op["workload"] for op in one.search_ops] == ["narrow"]
    assert [w["workload_id"] for w in one.manifest["workloads"]] == ["narrow"]
    assert sorted(p.name for p in (one.root / "workloads").iterdir()) == ["narrow"]
    np.testing.assert_array_equal(one.query_rows("s00_narrow"), all_.query_rows("s00_narrow"))
    other = Problem(make_subset(exp.root, tmp_path / "other", 4, seed=2, workloads=["narrow"]))
    assert not np.array_equal(other.query_rows("s00_narrow"), one.query_rows("s00_narrow"))


def test_subset_links_the_source_inputs(tmp_path):
    exp = make_problem(tmp_path / "exp")
    messages = []
    sub = make_subset(exp.root, tmp_path / "sub", 5, log=messages.append)
    assert messages == []
    for path in (exp.root / "attributes").iterdir():
        assert (sub / "attributes" / path.name).stat().st_ino == path.stat().st_ino


@pytest.mark.parametrize("code, hint", [(errno.EXDEV, True), (errno.EPERM, False), (errno.EMLINK, False)])
def test_subset_warns_when_it_copies_the_inputs(tmp_path, monkeypatch, code, hint):
    # A hard link fails across file systems, or for example with EPERM or
    # EMLINK on one; the subset then copies, and says why.
    exp = make_problem(tmp_path / "exp")

    def no_link(src, dst):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr("bfct_bench.subset.os.link", no_link)
    messages = []
    sub = Problem(make_subset(exp.root, tmp_path / "sub", 5, log=messages.append))
    sub.verify_files()
    assert len(messages) == 1 and "copied" in messages[0] and os.strerror(code) in messages[0]
    assert ("one file system" in messages[0]) == hint


def test_subset_keeps_every_query_when_there_are_few(tmp_path):
    exp = make_problem(tmp_path / "exp", nq=6)
    sub = Problem(make_subset(exp.root, tmp_path / "sub", 100))
    np.testing.assert_array_equal(sub.query_rows("s00_wide"), np.arange(6))


def test_subset_is_reused_only_with_the_same_arguments(tmp_path):
    exp = make_problem(tmp_path / "exp")
    make_subset(exp.root, tmp_path / "sub", 5, seed=3)
    make_subset(exp.root, tmp_path / "sub", 5, seed=3)
    with pytest.raises(FormatError, match="not this subset"):
        make_subset(exp.root, tmp_path / "sub", 5, seed=4)
    (tmp_path / "other").mkdir()
    with pytest.raises(FormatError, match="not a subset"):
        make_subset(exp.root, tmp_path / "other", 5)


def test_subset_rejects_dynamic_problems(tmp_path):
    exp = make_problem(tmp_path / "exp", extra_ops=[{"op": "insert", "op_id": "ins", "stage": 1,
                                                        "first_id": 400, "count": 1}])
    with pytest.raises(FormatError, match="static"):
        make_subset(exp.root, tmp_path / "sub", 5)


def test_subset_results_evaluate(tmp_path):
    exp = make_problem(tmp_path / "exp", nq=12)
    sub = Problem(make_subset(exp.root, tmp_path / "sub", 5))
    ids = {op["checkpoint"]: sub.ground_truth(op["checkpoint"]) for op in sub.search_ops}
    exp.root = sub.root  # write_run_output reads the manifest digest of exp.root
    rows = evaluate(sub.root, [write_run_output(exp, tmp_path / "run", ids)], tmp_path / "results")
    assert [r["recall_tie"] for r in rows] == [1.0, 1.0, 1.0]


# ---------------------------------------------------------------------------
# Parameter values


def test_coarse_grid():
    assert coarse_grid(10, 800, 10) == [10, 20, 40, 80, 160, 320, 640, 800]
    assert coarse_grid(5, 640, 10) == [5, 10, 20, 40, 80, 160, 320, 640]
    assert coarse_grid(25, 400, 10) == [25, 50, 100, 200, 400]
    assert coarse_grid(64, 4096, 10) == [64, 130, 260, 510, 1020, 2050, 4096]
    assert coarse_grid(30, 30, 10) == [30]


def test_lattice_between():
    assert lattice_between(40, 80, 10, 1) == [60]
    assert lattice_between(40, 80, 10, 3) == [50, 60, 70]
    assert lattice_between(40, 80, 10, 10) == [50, 60, 70]
    assert lattice_between(5, 10, 10, 1) == []
    assert lattice_between(25, 50, 10, 1) == [40]
    assert lattice_between(0, 1000, 10, 4) == [200, 400, 600, 800]


def test_threshold():
    assert threshold({10: 0.5, 20: 0.9, 40: 0.96, 80: 0.99}, 0.95) == (20, 40)
    assert threshold({10: 0.96, 20: 0.99}, 0.95) == (None, 10)
    assert threshold({10: 0.5, 20: 0.9}, 0.95) == (20, None)
    # A miss above a hit moves hi above it.
    assert threshold({10: 0.5, 20: 0.96, 40: 0.94, 80: 0.99}, 0.95) == (40, 80)


def test_production_and_dynamic_values():
    assert production_values(60, 10, 800) == [60, 70]
    assert production_values(10, 10, 800) == [10, 20]
    assert production_values(800, 10, 800) == [800]
    assert extra_values(60, 100) == [80, 100]
    assert extra_values(60, 110) == [80, 100, 110]
    assert extra_values(800, 800) == []
    assert extra_values(2070, 4096) == [2090, 2110, 2150, 2230, 2390, 2710, 3350, 4096]
    assert extra_values(5, 640) == [25, 45, 85, 165, 325, 640]
    assert extra_values(630, 640) == []
    assert extra_values(635, 640) == [640]
    assert dynamic_values(60, 10, 800) == [60, 70, 80, 100]
    assert dynamic_values(780, 10, 800) == [780, 790, 800]
    assert choose_value({50: 0.94, 60: 0.95, 70: 0.97}, 0.95) == 60
    assert choose_value({50: 0.9}, 0.95) is None


def test_min_recall_and_unreachable_at_skip_excluded_workloads():
    recall = {50: {"a": 0.97, "b": 0.5, "c": 0.94}, 80: {"a": 0.99, "b": 0.6, "c": 0.96}}
    assert min_recall(recall, []) == {50: 0.5, 80: 0.6}
    assert min_recall(recall, ["b"]) == {50: 0.94, 80: 0.96}
    # With every workload excluded, no value is left to choose.
    assert min_recall(recall, ["a", "b", "c"]) == {}
    assert unreachable_at(recall, 80, [], 0.95) == ["b"]
    assert unreachable_at(recall, 80, ["b"], 0.95) == []
    assert unreachable_at(recall, 50, [], 0.95) == ["b", "c"]


# ---------------------------------------------------------------------------
# Tuning


def tune_args(tmp_path, exp, runner, need, *, low=10, high=800, budget_gb=100.0, queries=5, extra=()):
    config = tmp_path / "run.json"
    config.write_text(json.dumps({"name": "fake", "build": {}, "search": [{"ef": 0, "need": need}]}))
    return parse_args(["--runner", str(runner), "--problem", str(exp.root), "--base", str(exp.base_path),
                       "--query", str(exp.query_path), "--config", str(config), "--param", "ef",
                       "--min", str(low), "--max", str(high), "--index-cache", str(tmp_path / "cache"),
                       "--out", str(tmp_path / "tune"), "--queries", str(queries),
                       "--memory-budget", str(budget_gb),
                       "--sha-cache", str(tmp_path / "sha.json"), *extra])


def test_tune_finds_the_smallest_lattice_value(tmp_path, fake_runner):
    exp = make_problem(tmp_path / "exp", nq=12)
    need = {"wide": 55, "narrow": 230, "point": 10}
    record = tune(tune_args(tmp_path, exp, fake_runner, need))
    assert record["status"] == "ok"
    p_star = {w["workload_id"]: w["p_star"] for w in record["workloads"]}
    # The smallest multiple of 10 (or min) at or above need.
    assert p_star == {"wide": 60, "narrow": 230, "point": 10}
    assert record["p_fix"] == 230 and not record["capped"]
    assert record["production_values"] == [230, 240] and record["remeasure"] is True
    assert record["grid"] == [10, 20, 40, 80, 160, 320, 640, 800]
    assert json.loads((tmp_path / "tune/tuning.json").read_text()) == record
    # One run of min over every workload, then runs of one workload with one value.
    log = calls(fake_runner)
    assert log[0] == {"problem": str(tmp_path / "tune/subsets/all"), "ef": [10], "index": "out"}
    assert all(len(c["ef"]) == 1 and Path(c["problem"]).name in need for c in log[1:])
    # Only the first run builds the index; the others load it from the cache.
    assert all(c["index"] == "in" for c in log[1:])
    assert not any(c["ef"][0] % 10 for c in log[1:])
    # "point" reaches the target at min and needs no further run.
    assert not any(Path(c["problem"]).name == "point" for c in log[1:])
    # Every workload misses at min with the same recall: the first, "wide",
    # leads and sets the candidate 60; "narrow" is then checked at 60 and
    # measured only from there up, as the next leader.
    tried = {(Path(c["problem"]).name, c["ef"][0]) for c in log[1:]}
    assert {v for w, v in tried if w == "wide"} <= {20, 40, 80, 160, 320, 640, 800, 50, 60, 70}
    assert ("narrow", 60) in tried and all(v >= 60 for w, v in tried if w == "narrow")
    assert {m["phase"] for m in record["measurements"]} == {"grid", "search", "check"}
    assert all(m["shards"] == 1 for m in record["measurements"])

    # Run again: every run is reused, and the result is the same.
    again = tune(tune_args(tmp_path, exp, fake_runner, need))
    assert len(calls(fake_runner)) == len(log)
    assert again == record


def test_tune_without_remeasure(tmp_path, fake_runner):
    # --no-remeasure with --queries all, as the pipeline tunes by default: every
    # query is evaluated, the full runs measure p_fix alone, and tuning.json says so.
    exp = make_problem(tmp_path / "exp", nq=12)
    record = tune(tune_args(tmp_path, exp, fake_runner, {"wide": 55, "narrow": 230, "point": 10},
                            queries="all", extra=["--no-remeasure"]))
    assert record["queries"] is None
    assert record["p_fix"] == 230 and record["production_values"] == [230] and record["remeasure"] is False


def test_tune_rejects_a_runner_that_cannot_save_its_index(tmp_path, fake_runner, monkeypatch):
    exp = make_problem(tmp_path / "exp", nq=12)
    monkeypatch.setenv("FAKE_SAVE_INDEX", "0")
    with pytest.raises(FormatError, match="cannot save its index"):
        tune(tune_args(tmp_path, exp, fake_runner, {"wide": 30, "narrow": 30, "point": 10}))
    assert calls(fake_runner) == []


def test_tune_requires_the_index_of_a_reused_first_run(tmp_path, fake_runner):
    exp = make_problem(tmp_path / "exp", nq=12)
    need = {"wide": 55, "narrow": 230, "point": 10}
    tune(tune_args(tmp_path, exp, fake_runner, need))
    count = len(calls(fake_runner))
    # The first run is reused but its index is gone: no run may build it again.
    shutil.rmtree(tmp_path / "cache")
    with pytest.raises(FormatError, match="not in the cache"):
        tune(tune_args(tmp_path, exp, fake_runner, need))
    assert len(calls(fake_runner)) == count


def test_tune_rejects_runs_of_another_runner_executable(tmp_path, fake_runner):
    exp = make_problem(tmp_path / "exp", nq=12)
    need = {"wide": 55, "narrow": 230, "point": 10}
    record = tune(tune_args(tmp_path, exp, fake_runner, need))
    assert record["runner"]["sha256"] == sha256_file(fake_runner)
    # A rebuilt runner: the reused runs are of the old one.
    fake_runner.write_text(fake_runner.read_text() + "# rebuilt\n")
    with pytest.raises(FormatError, match="another runner executable"):
        tune(tune_args(tmp_path, exp, fake_runner, need))


def test_tune_excludes_workloads_unreachable_at_max(tmp_path, fake_runner):
    exp = make_problem(tmp_path / "exp", nq=12)
    record = tune(tune_args(tmp_path, exp, fake_runner, {"wide": 30, "narrow": 900, "point": 10}, high=300))
    # Narrow misses the target at max: p_fix is that of the other workloads, not max.
    assert not record["capped"] and record["unreachable"] == ["narrow"]
    assert {w["workload_id"]: w["p_star"] for w in record["workloads"]} == {"wide": 30, "narrow": None, "point": 10}
    assert record["p_fix"] == 30
    assert record["production_values"] == [30, 40]


def test_tune_caps_at_max_when_no_workload_reaches_the_target(tmp_path, fake_runner):
    exp = make_problem(tmp_path / "exp", nq=12)
    record = tune(tune_args(tmp_path, exp, fake_runner, {"wide": 900, "narrow": 900, "point": 900}, high=300))
    assert record["capped"] and sorted(record["unreachable"]) == ["narrow", "point", "wide"]
    assert record["p_fix"] == 300
    assert record["production_values"] == [300]


def test_tune_parallel_and_serial_agree(tmp_path, fake_runner):
    exp = make_problem(tmp_path / "exp", nq=12)
    need = {"wide": 470, "narrow": 130, "point": 20}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    # The fake runner peaks at 1000 bytes: a budget of 1000 bytes leaves one run at a time.
    serial = tune(tune_args(tmp_path / "a", exp, fake_runner, need, budget_gb=1e-6))
    parallel = tune(tune_args(tmp_path / "b", exp, fake_runner, need))
    assert serial["jobs"] == 1 and parallel["jobs"] == min(os.cpu_count() or 1, int(100e9 // 1100))
    assert serial["rss_per_run_bytes"] == parallel["rss_per_run_bytes"] == 1000
    assert serial["memory_budget_bytes"] == 1000
    # "wide" leads (the first of the workloads at recall 0) and sets p_fix; the
    # others reach the target at its value, which bounds their p_star.
    assert serial["p_fix"] == parallel["p_fix"] == 470
    assert [w["p_star"] for w in serial["workloads"]] == [w["p_star"] for w in parallel["workloads"]] == [470] * 3


def test_tune_one_job_measures_one_value_at_a_time(tmp_path, fake_runner):
    # With one job, the leader climbs the grid and halves its interval one
    # value per step, and a workload below the candidate is not measured.
    exp = make_problem(tmp_path / "exp", nq=12)
    need = {"wide": 55, "narrow": 230, "point": 10}
    record = tune(tune_args(tmp_path, exp, fake_runner, need, budget_gb=1e-6))
    assert record["jobs"] == 1 and record["p_fix"] == 230
    tried = [(Path(c["problem"]).name, c["ef"][0]) for c in calls(fake_runner)[1:]]
    assert tried == [("wide", 20), ("wide", 40), ("wide", 80), ("wide", 60), ("wide", 50),
                     ("narrow", 60), ("narrow", 80), ("narrow", 160), ("narrow", 320),
                     ("narrow", 240), ("narrow", 200), ("narrow", 220), ("narrow", 230)]


def test_tune_in_shards_gives_the_unsharded_recall(tmp_path, fake_runner):
    # --shards splits each measured value into runner starts on blocks of the
    # queries; the merged recall and the result are those of unsharded runs.
    exp = make_problem(tmp_path / "exp", nq=12)
    need = {"wide": 55, "narrow": 230, "point": 10}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = tune(tune_args(tmp_path / "a", exp, fake_runner, need, budget_gb=1e-6))
    count = len(calls(fake_runner))
    sharded = tune(tune_args(tmp_path / "b", exp, fake_runner, need, extra=["--shards", "3"]))
    assert sharded["shards"] == 3 and plain["shards"] is None
    assert sharded["p_fix"] == plain["p_fix"] == 230
    assert [w["p_star"] for w in sharded["workloads"]] == [w["p_star"] for w in plain["workloads"]]
    by_value = {(m["workload_id"], m["value"]): m for m in plain["measurements"]}
    for m in sharded["measurements"]:
        if m["value"] == 10 or (m["workload_id"], m["value"]) == ("wide", 20):
            # The first run covers every workload; the next, after the build,
            # runs alone to measure the memory of one start: both unsharded.
            assert m["shards"] == 1
            continue
        assert m["shards"] == 3 and Path(m["run"]).name == "k3"
        if (m["workload_id"], m["value"]) in by_value:
            assert m["recall_tie"] == by_value[(m["workload_id"], m["value"])]["recall_tie"]
    starts = calls(fake_runner)[count + 1:]  # after the first run
    assert Path(starts[0]["problem"]).name == "wide" and starts[0]["ef"] == [20]  # alone
    assert all(Path(c["problem"]).parent.name == "k3" for c in starts[1:])
    # Run again: every run is reused.
    total = len(calls(fake_runner))
    assert tune(tune_args(tmp_path / "b", exp, fake_runner, need, extra=["--shards", "3"])) == sharded
    assert len(calls(fake_runner)) == total
    # With other shards, a value measured in 3 shards is not measured again.
    other = tune(tune_args(tmp_path / "b", exp, fake_runner, need, extra=["--shards", "2"]))
    assert other["p_fix"] == 230
    before = {(m["workload_id"], m["value"]) for m in sharded["measurements"]}
    assert all(m["shards"] != 2 for m in other["measurements"] if (m["workload_id"], m["value"]) in before)


def test_subset_shards_concatenate_to_the_subset(tmp_path):
    exp = make_problem(tmp_path / "exp", nq=12)
    whole = Problem(make_subset(exp.root, tmp_path / "whole", 5, workloads=["narrow"]))
    parts = [Problem(make_subset(exp.root, tmp_path / f"part{i}", 5, workloads=["narrow"], shard=(i, 3)))
             for i in range(3)]
    assert [p.query_rows("s00_narrow").size for p in parts] == [2, 2, 1]
    np.testing.assert_array_equal(np.concatenate([p.query_rows("s00_narrow") for p in parts]),
                                  whole.query_rows("s00_narrow"))
    assert parts[1].manifest["subset"]["shard"] == [1, 3] and "shard" not in whole.manifest["subset"]
    with pytest.raises(FormatError, match="cannot be split"):
        make_subset(exp.root, tmp_path / "too_many", 5, workloads=["narrow"], shard=(0, 6))


def test_parallel_jobs_fit_the_memory_budget():
    cpus = os.cpu_count() or 1
    # 1.1 x the measured peak RSS per run.
    assert parallel_jobs(11_000, 1000) == min(cpus, 10)
    assert parallel_jobs(10_999, 1000) == min(cpus, 9)
    assert parallel_jobs(500, 1000) == 1
    # Without a budget or a measurement, only the CPUs limit.
    assert parallel_jobs(None, 1000) == parallel_jobs(11_000, None) == cpus


def cost_model(search: dict[tuple[str, int], float], overheads: list[float], *, jobs: int = 8,
               shards: int | None = None, max_shards: int = 100) -> Tuning:
    """A Tuning with only the state of its cost model: measured search seconds, overheads and jobs.

    No run is started: the scheduling methods read only this state, the
    measurements (recall 0.5, below the target, at every measured value) and
    the shards of earlier runs (none).
    """

    t = Tuning.__new__(Tuning)
    t.args = argparse.Namespace(shards=shards, target=0.95, metric="recall_tie", step=10)
    t.jobs = jobs
    t.search_seconds = dict(search)
    t.overheads = list(overheads)
    t.measurements = {(w, v): {"recall_tie": 0.5} for w, v in search}
    t.max_shards = lambda workload: max_shards
    t.reused_shards = lambda workload, value: None
    return t


def test_shards_keep_each_search_as_long_as_the_overhead():
    # 10 s of search at 40 (20 s predicted at 80) against 2 s of overhead per runner start.
    t = cost_model({("w", 40): 10.0}, [1.0, 2.0, 3.0])
    assert t.shards_for("w", 40, slots=8) == 5
    assert t.shards_for("w", 80, slots=8) == 8  # 10 by the overhead, within the slots
    assert cost_model({("w", 40): 10.0}, [2.0], max_shards=3).shards_for("w", 40, slots=8) == 3
    # Without a positive overhead, or with --shards n, the cost model is not used.
    assert cost_model({("w", 40): 10.0}, [0.0]).shards_for("w", 40, slots=8) == 1
    assert cost_model({("w", 40): 10.0}, []).shards_for("w", 40, slots=8) == 1
    assert cost_model({("w", 40): 10.0}, [2.0], shards=2).shards_for("w", 40, slots=8) == 2


def test_check_tasks_give_spare_slots_to_the_longest_searches():
    search = {("a", 40): 12.0, ("b", 40): 4.0, ("c", 40): 0.5}
    # 8 slots for 3 tasks: the 5 spare ones go, one at a time, to the longest search per
    # shard (a: 12, 6, 4; then a and b at 4, the first by name; ...): a in 5 shards, b in 2.
    assert cost_model(search, [2.0]).check_tasks(["a", "b", "c"], 40) == [
        ("a", 40, 5, "check"), ("b", 40, 2, "check"), ("c", 40, 1, "check")]
    # Each shard still searches as long as the overhead (3 s): a takes 4 shards, b none, 2 slots stay spare.
    assert cost_model(search, [3.0]).check_tasks(["a", "b", "c"], 40) == [
        ("a", 40, 4, "check"), ("b", 40, 1, "check"), ("c", 40, 1, "check")]
    # An overhead of 0 (a run whose wall time is all search) splits nothing.
    assert cost_model(search, [0.0]).check_tasks(["a", "b", "c"], 40) == [
        ("a", 40, 1, "check"), ("b", 40, 1, "check"), ("c", 40, 1, "check")]


def test_leader_looks_ahead_on_the_grid_only_while_the_search_stays_short():
    grid = [10, 20, 40, 80, 160, 320]
    # 1 s of search at 10, so 2, 4, 8, 16 s predicted above: values are taken up to the
    # longer of the first one's search (2 s) and the overhead.
    assert cost_model({("w", 10): 1.0}, [2.5]).leader_values("w", 10, grid) == ("grid", [(20, 1)], None)
    assert cost_model({("w", 10): 1.0}, [10.0]).leader_values("w", 10, grid) == (
        "grid", [(20, 1), (40, 1), (80, 1)], None)
    # The shards of the values share the jobs: 16 s at 160 against 1 s of overhead takes 8 shards.
    assert cost_model({("w", 10): 1.0, ("w", 80): 8.0}, [1.0], jobs=8).leader_values("w", 80, grid) == (
        "grid", [(160, 8)], None)
    # With --shards n, jobs // n values, independent of the timing.
    assert cost_model({("w", 10): 1.0}, [100.0], shards=4).leader_values("w", 10, grid) == (
        "grid", [(20, 4), (40, 4)], None)
