"""Tests of dynamic problems: the generator's updates, the ground truth tool's replay,
the exact runner's updates and the evaluator's update times.

The reference replays ``ops.jsonl`` in Python and computes every checkpoint by
brute force, independently of the C++ replay (dynamic.h).
"""

from __future__ import annotations

import copy
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bfct_bench.evaluate import evaluate
from bfct_bench.generate import ConfigError, load_config
from bfct_bench.problem import FormatError, Problem, load_vectors
from bfct_bench.run import run
from synthetic import brute_force, brute_force_boundary, brute_force_ties
from test_generate import CONFIG, gen, write_config

STEPS = 3


def dynamic_config(operation: str, **dynamic) -> dict:
    cfg = copy.deepcopy(CONFIG)
    cfg["dynamic"] = {"operation": operation, "steps": STEPS, "final_ratio": 0.4, **dynamic}
    if operation == "update_attr":
        cfg["dynamic"].setdefault("attribute", "price")
    return cfg


def mutation_only(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    del cfg["predicates"], cfg["selectivities"]
    cfg["dynamic"]["search"] = False
    cfg["dynamic"].pop("query_mode", None)
    return cfg


def replay_states(exp: Problem):
    """Replay the operations in Python; yield ``(search op, live mask, attributes)`` at every search."""

    n = exp.dataset["base"]["count"]
    attrs = copy.copy(exp.attributes)
    attrs.numeric = {k: v.copy() for k, v in attrs.numeric.items()}
    live = np.zeros(n, dtype=bool)
    live[: exp.ops[0]["count"]] = True
    for op in exp.ops[1:]:
        if op["op"] == "insert":
            assert not live[op["first_id"]:].any()
            live[op["first_id"]: op["first_id"] + op["count"]] = True
        elif op["op"] == "delete":
            ids, _ = exp.update_inputs(op)
            assert live[ids].all()
            live[ids] = False
        elif op["op"] == "update_attr":
            ids, values = exp.update_inputs(op)
            assert live[ids].all()
            attrs.numeric[op["attribute"]][ids] = values
        else:
            yield op, live, attrs


def replay_reference(exp: Problem, base: np.ndarray, queries: np.ndarray) -> dict[str, dict]:
    """Per checkpoint, the ground truth, ties and match counts computed by brute force over the replay."""

    rows = np.arange(base.shape[0]) if exp.id_to_row is None else exp.id_to_row
    base_by_id = base[rows]
    all_ids = np.arange(base.shape[0])
    out = {}
    for op, live, attrs in replay_states(exp):
        conds = exp.conditions(op["workload"])
        gts, ties, boundary, matches = [], [], [], []
        for q in exp.query_rows(op["checkpoint"]):
            mask = conds[q].matches(all_ids, exp.predicates, attrs) & live
            g = brute_force(base_by_id, queries[q], mask, exp.top_k)
            gts.append(g)
            ties.append(brute_force_ties(base_by_id, queries[q], mask, g))
            boundary.append(brute_force_boundary(base_by_id, queries[q], g))
            matches.append(int(mask.sum()))
        out[op["checkpoint"]] = {"gt": np.stack(gts), "ties": ties, "boundary": np.array(boundary),
                                 "matches": np.array(matches),
                                 "live": int(live.sum())}
    return out


# ---------------------------------------------------------------------------
# Config


@pytest.mark.parametrize("dynamic,message", [
    ({"operation": "upsert", "steps": 2, "final_ratio": 0.5}, "dynamic.operation"),
    ({"operation": "insert", "steps": 2, "final_ratio": 1.0}, r"\(0, 1\) for insert"),
    ({"operation": "update_attr", "steps": 2, "final_ratio": 1.5, "attribute": "price"}, r"\(0, 1\] for update_attr"),
    ({"operation": "insert", "steps": 0, "final_ratio": 0.5}, "steps must be a positive integer"),
    ({"operation": "insert", "steps": 2, "final_ratio": 0.5, "attribute": "price"}, "unknown keys"),
    ({"operation": "update_attr", "steps": 2, "final_ratio": 0.5}, "missing keys"),
    ({"operation": "update_attr", "steps": 2, "final_ratio": 0.5, "attribute": "tag"}, "numeric attribute"),
    ({"operation": "update_attr", "steps": 2, "final_ratio": 0.5, "attribute": "price",
      "values": {"distribution": "uniform", "min": 0.5, "max": 3}}, "must be integers"),
    ({"operation": "update_attr", "steps": 2, "final_ratio": 0.5, "attribute": "price",
      "values": {"distribution": "normal", "min": 0, "max": 3}}, "missing keys"),
    # values cannot change the attribute's dtype (or identity): int32 price as float32.
    ({"operation": "update_attr", "steps": 2, "final_ratio": 0.5, "attribute": "price",
      "values": {"distribution": "uniform", "min": 0, "max": 3, "dtype": "float32"}}, r"keys \['dtype'\] are not allowed"),
    ({"operation": "update_attr", "steps": 2, "final_ratio": 0.5, "attribute": "price",
      "values": {"distribution": "uniform", "min": 0, "max": 3, "name": "x", "kind": "label"}},
     r"keys \['kind', 'name'\] are not allowed"),
    ({"operation": "delete", "steps": 2, "final_ratio": 0.5, "query_mode": "half"}, "query_mode"),
])
def test_dynamic_config_errors(tmp_path, dynamic, message):
    cfg = copy.deepcopy(CONFIG)
    cfg["dynamic"] = dynamic
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path / "c.yaml", cfg))


def test_mutation_only_config_has_no_condition(tmp_path):
    cfg = mutation_only(dynamic_config("delete"))
    loaded = load_config(write_config(tmp_path / "ok.yaml", cfg))
    assert loaded["predicates"] == [] and loaded["dynamic"]["query_mode"] is None
    cfg["predicates"] = CONFIG["predicates"]
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(write_config(tmp_path / "bad.yaml", cfg))


def test_update_values_default_to_the_attribute_distribution(tmp_path):
    loaded = load_config(write_config(tmp_path / "c.yaml", dynamic_config("update_attr")))
    price = CONFIG["attributes"][1]
    assert loaded["dynamic"]["values"] == {k: v for k, v in price.items() if k not in ("name", "kind", "dtype")}


# ---------------------------------------------------------------------------
# Generated dynamic problems


@pytest.mark.parametrize("operation,query_mode", [("insert", "chunked"), ("delete", "chunked"),
                                                  ("update_attr", "chunked"), ("insert", "full")])
def test_dynamic_ground_truth_matches_the_reference(tmp_path, ground_truth_tool, operation, query_mode):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, dynamic_config(operation, query_mode=query_mode))
    exp = Problem(out)
    exp.verify_files()
    assert not exp.is_static
    n, nq = exp.dataset["base"]["count"], exp.dataset["query"]["count"]
    t = int(np.floor(n * 0.4 + 0.5))
    dyn = exp.manifest["dynamic"]
    assert dyn["operation"] == operation and dyn["target_count"] == t
    assert dyn["initial_count"] == (n - t if operation == "insert" else n)
    assert exp.ops[0]["count"] == dyn["initial_count"]

    # Shape: build, then per stage the update (stages 1 ..) and one search per workload.
    workloads = [w["workload_id"] for w in exp.manifest["workloads"]]
    expected = [("build", 0)] + [("search", 0)] * len(workloads)
    for s in range(1, STEPS + 1):
        expected += [(operation, s)] + [("search", s)] * len(workloads)
    assert [(op["op"], op["stage"]) for op in exp.ops] == expected
    updates = exp.update_ops
    assert sum(op["count"] for op in updates) == t
    assert max(op["count"] for op in updates) - min(op["count"] for op in updates) <= 1
    chunks = np.array_split(np.arange(nq), STEPS + 1)
    for op in exp.search_ops:
        rows = exp.query_rows(op["checkpoint"])
        assert np.array_equal(rows, chunks[op["stage"]] if query_mode == "chunked" else np.arange(nq))
    ratios = [s["change_ratio"] for s in exp.manifest["stages"]]
    assert ratios[0] == 0.0 and ratios[-1] == t / n and np.all(np.diff(ratios) > 0)

    if operation == "insert":
        assert np.array_equal(np.sort(exp.id_to_row), np.arange(n))
        assert [op["first_id"] for op in updates] == list(np.cumsum([n - t] + [op["count"] for op in updates])[:-1])
    else:
        assert exp.id_to_row is None
        targets = np.concatenate([exp.update_inputs(op)[0] for op in updates])
        assert np.unique(targets).size == t
        for op in updates:
            assert np.all(np.diff(exp.update_inputs(op)[0]) > 0)
    if operation == "update_attr":
        current = np.asarray(exp.attributes.numeric["price"]).copy()
        for op in updates:
            ids, values = exp.update_inputs(op)
            assert values.dtype == np.int32 and np.all(values != current[ids])
            assert values.min() >= 0 and values.max() <= 99
            current[ids] = values

    base = np.asarray(load_vectors(base_path, "fvecs"))
    queries = np.asarray(load_vectors(query_path, "fvecs"))
    reference = replay_reference(exp, base, queries)
    assert set(reference) == {op["checkpoint"] for op in exp.search_ops}
    for cp, ref in reference.items():
        gt = exp.ground_truth(cp)
        offsets, ties = exp.ground_truth_ties(cp, gt)
        assert np.array_equal(gt, ref["gt"])
        for j, expected_ties in enumerate(ref["ties"]):
            assert np.array_equal(ties[offsets[j]:offsets[j + 1]], expected_ties)
        assert np.array_equal(exp.ground_truth_boundary(cp, gt, offsets), ref["boundary"])
        assert np.array_equal(exp.matches(cp), ref["matches"])
        stats = exp.manifest["ground_truth"][cp]
        assert stats["live_count"] == ref["live"]
        assert stats["selectivity"] == pytest.approx(float(np.mean(ref["matches"] / ref["live"])), abs=1e-12)


def test_update_values_follow_their_own_spec(tmp_path, ground_truth_tool):
    values = {"distribution": "uniform", "min": 200, "max": 300}
    out, _, _ = gen(tmp_path, ground_truth_tool, dynamic_config("update_attr", values=values))
    exp = Problem(out)
    decl = next(d for d in exp.manifest["attributes"] if d["name"] == "price")
    # The declared range covers the initial values and the update values.
    assert (decl["min"], decl["max"]) == (0, 300)
    for op in exp.update_ops:
        _, v = exp.update_inputs(op)
        assert v.min() >= 200 and v.max() <= 300


def test_mutation_only_shares_the_updates_of_the_dynamic_problem(tmp_path, ground_truth_tool):
    for operation in ("insert", "delete", "update_attr"):
        cfg = dynamic_config(operation)
        a, _, _ = gen(tmp_path, ground_truth_tool, cfg, name=f"{operation}_search")
        b, _, _ = gen(tmp_path, ground_truth_tool, mutation_only(cfg), name=f"{operation}_only")
        fa = json.loads((a / "manifest.json").read_text())["files"]
        fb = json.loads((b / "manifest.json").read_text())["files"]
        shared = {k for k in fb if k != "ops.jsonl"}
        assert shared and all(fa[k] == fb[k] for k in shared)
        ops_a, ops_b = Problem(a).ops, Problem(b).ops
        assert [op for op in ops_a if op["op"] != "search"] == ops_b
        assert not Problem(b).search_ops and Problem(b).manifest["workloads"] == []


# ---------------------------------------------------------------------------
# The exact runner and the evaluator


def run_exact(runner: Path, tmp_path: Path, exp_dir: Path, base_path: Path, query_path: Path, config: dict) -> Path:
    path = tmp_path / "exact.json"
    path.write_text(json.dumps(config))
    out = tmp_path / "runs/exact"
    assert run(runner, exp_dir, base_path, query_path, path, out, sha_cache=None, log=lambda _: None)["status"] == "ok"
    return out


@pytest.mark.parametrize("operation", ["insert", "delete", "update_attr"])
@pytest.mark.parametrize("execution", ["single", "batch"])
@pytest.mark.parametrize("condition_index", ["before_search", "after_update"])
def test_exact_runner_follows_the_updates(tmp_path, ground_truth_tool, exact_runner, operation, execution,
                                          condition_index):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, dynamic_config(operation))
    exp = Problem(out)
    # Search-parameter sets A, B, A at every checkpoint: the contract test, after updates too.
    config = {"name": "exact", "build": {}, "search": [{}, {}, {}],
              "update": {"execution": execution, "condition_index": condition_index}}
    runs = run_exact(exact_runner, tmp_path, out, base_path, query_path, config)
    for op in exp.search_ops:
        for k in range(3):
            ids = np.load(runs / f"search/{op['checkpoint']}/{k}/ids.npy")
            assert np.array_equal(ids, exp.ground_truth(op["checkpoint"]))
    rows = evaluate(out, [runs], tmp_path / "res")
    assert len(rows) == 3 * len(exp.search_ops)
    assert all(r["recall"] == 1.0 and r["recall_tie"] == 1.0 for r in rows)
    assert {r["live_count"] for r in rows} == {exp.manifest["ground_truth"][cp]["live_count"]
                                               for cp in exp.manifest["ground_truth"]}
    with (tmp_path / "res/update_times.csv").open() as f:
        times = list(csv.DictReader(f))
    expected = sum(op["count"] if execution == "single" else 1 for op in exp.update_ops)
    assert len(times) == expected
    assert {t["op"] for t in times} == {operation} and {t["execution"] for t in times} == {execution}
    eager = condition_index == "after_update"
    # Only a rebuild right after the operation has a time of its own.
    assert all((t["condition_index_seconds"] != "") == eager for t in times)
    run_summary = json.loads((runs / "summary.json").read_text())
    assert run_summary["condition_index_build_sec"] > 0 and run_summary["condition_index_bytes"] > 0
    # The condition index is rebuilt after an insert or update_attr only
    # (here every update is followed by a search, so both modes rebuild).
    assert (run_summary["condition_index_update_sec"] > 0.0) == (operation != "delete")
    if eager:
        assert run_summary["condition_index_update_sec"] == pytest.approx(sum(
            json.loads((runs / f"updates/{op['op_id']}/summary.json").read_text())["condition_index_seconds"]
            for op in exp.update_ops))
    for op in exp.update_ops:
        summary = json.loads((runs / f"updates/{op['op_id']}/summary.json").read_text())
        seconds = np.load(runs / f"updates/{op['op_id']}/seconds.npy")
        assert summary["count"] == op["count"] and summary["extra_seconds"] == 0.0
        if not eager:
            assert summary["condition_index_seconds"] is None
        elif operation == "delete":
            assert summary["condition_index_seconds"] == 0.0
        else:
            assert summary["condition_index_seconds"] > 0.0
        if execution == "single":
            assert seconds.shape == (op["count"],)
            assert summary["operation_seconds"] == pytest.approx(float(seconds.sum()))
        else:
            assert seconds.shape == (1,)
            assert seconds[0] == pytest.approx(summary["operation_seconds"] / op["count"])


@pytest.mark.parametrize("operation", ["insert", "delete", "update_attr"])
def test_problem_states_follow_the_replay(tmp_path, ground_truth_tool, operation):
    out, _, _ = gen(tmp_path, ground_truth_tool, dynamic_config(operation))
    exp = Problem(out)
    got = [(op, live.copy(), {k: v.copy() for k, v in attrs.numeric.items()}) for op, live, attrs in exp.states()]
    expected = [(op, live.copy(), {k: v.copy() for k, v in attrs.numeric.items()})
                for op, live, attrs in replay_states(Problem(out))]
    assert len(got) == len(expected) == len(exp.search_ops)
    for (op, live, numeric), (op2, live2, numeric2) in zip(got, expected):
        assert op == op2 and np.array_equal(live, live2)
        assert numeric.keys() == numeric2.keys() and all(np.array_equal(numeric[k], numeric2[k]) for k in numeric)
    # The problem's own attribute arrays are left as they are.
    assert np.array_equal(exp.attributes.numeric["price"], np.load(out / "attributes/price.npy"))


def _stale_id(exp: Problem, op: dict, live: np.ndarray, attrs) -> tuple[int, int] | None:
    """``(j, ID)``: an ID that the ``j``-th query of the search ``op`` must not return, though it looks valid.

    It satisfies the condition but is not live (deleted, or not inserted yet),
    or it is live and satisfies the condition only with the base attribute
    values, not with the current ones.
    """

    conds = exp.conditions(op["workload"])
    all_ids = np.arange(live.shape[0])
    for j, r in enumerate(exp.query_rows(op["checkpoint"]).tolist()):
        now = conds[r].matches(all_ids, exp.predicates, attrs)
        then = conds[r].matches(all_ids, exp.predicates, exp.attributes)
        candidates = np.flatnonzero((now & ~live) | (live & then & ~now))
        if candidates.size:
            return j, int(candidates[0])
    return None


@pytest.mark.parametrize("operation", ["insert", "delete", "update_attr"])
def test_evaluator_marks_ids_that_are_not_live_or_no_longer_match(tmp_path, ground_truth_tool, exact_runner,
                                                                   operation):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, dynamic_config(operation))
    exp = Problem(out)
    config = {"name": "exact", "build": {}, "search": [{}, {}], "update": {"execution": "batch"}}
    runs = run_exact(exact_runner, tmp_path, out, base_path, query_path, config)
    assert all(r["status"] == "ok" and r["invalid_ids"] == 0 and r["invalid_id_rate"] == 0.0
               for r in evaluate(out, [runs], tmp_path / "ok"))

    # Replace one entry of the second parameter set by such an ID: at the
    # first checkpoint for an insert (IDs not inserted yet), at the last one
    # otherwise (deleted IDs, or values rewritten by every update).
    target = exp.search_ops[0 if operation == "insert" else -1]
    for op, live, attrs in exp.states():
        if op == target:
            j, stale = _stale_id(exp, op, live, attrs)
            stale_live = bool(live[stale])
    assert stale_live == (operation == "update_attr")
    path = runs / f"search/{target['checkpoint']}/1/ids.npy"
    ids = np.load(path)
    ids[j, 0] = stale
    np.save(path, ids)

    rows = evaluate(out, [runs], tmp_path / "res")
    assert {r["status"] for r in rows} == {"invalid"}
    assert all(r["error"].startswith("1 returned IDs") for r in rows)
    bad = [r for r in rows if r["invalid_ids"]]
    assert len(bad) == 1 and bad[0]["checkpoint_id"] == target["checkpoint"] and bad[0]["invalid_ids"] == 1
    assert bad[0]["invalid_id_rate"] == 1 / np.count_nonzero(ids >= 0)
    # An invalid run has no update times, like a run that did not end ok.
    with (tmp_path / "res/update_times.csv").open() as f:
        assert list(csv.DictReader(f)) == []


def test_exact_runner_runs_a_mutation_only_problem(tmp_path, ground_truth_tool, exact_runner):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, mutation_only(dynamic_config("delete")))
    runs = run_exact(exact_runner, tmp_path, out, base_path, query_path, {"name": "exact", "build": {}, "search": []})
    assert not (runs / "search").exists()
    assert len(list((runs / "updates").iterdir())) == STEPS
    assert evaluate(out, [runs], tmp_path / "res") == []


@pytest.mark.parametrize("condition_index", ["before_search", "after_update"])
def test_condition_index_is_rebuilt_only_when_needed(tmp_path, ground_truth_tool, exact_runner, condition_index):
    # Without searches, the default (before_search) never rebuilds the
    # condition index; after_update rebuilds it after every update_attr.
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, mutation_only(dynamic_config("update_attr")))
    config = {"name": "exact", "build": {}, "search": [], "update": {"condition_index": condition_index}}
    runs = run_exact(exact_runner, tmp_path, out, base_path, query_path, config)
    seconds = [json.loads((d / "summary.json").read_text())["condition_index_seconds"]
               for d in sorted((runs / "updates").iterdir())]
    update_sec = json.loads((runs / "summary.json").read_text())["condition_index_update_sec"]
    if condition_index == "before_search":
        assert seconds == [None] * STEPS and update_sec == 0.0
    else:
        assert all(s > 0.0 for s in seconds) and update_sec == pytest.approx(sum(seconds))


def test_runner_rejects_an_unknown_condition_index_mode(tmp_path, ground_truth_tool, exact_runner):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, mutation_only(dynamic_config("delete")))
    path = tmp_path / "exact.json"
    path.write_text(json.dumps({"name": "exact", "search": [], "update": {"condition_index": "never"}}))
    assert run(exact_runner, out, base_path, query_path, path, tmp_path / "runs/exact", sha_cache=None,
               log=lambda _: None)["status"] == "failed"
    error = json.loads((tmp_path / "runs/exact/summary.json").read_text())["error"]
    assert "update.condition_index" in error


def test_runner_rejects_an_empty_search_list_when_there_are_searches(tmp_path, ground_truth_tool, exact_runner):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, dynamic_config("delete"))
    config = tmp_path / "c.json"
    config.write_text(json.dumps({"name": "exact", "build": {}, "search": []}))
    proc = subprocess.run([str(exact_runner), "--problem", str(out), "--base", str(base_path), "--query",
                           str(query_path), "--config", str(config), "--out", str(tmp_path / "o")],
                          capture_output=True, text=True, check=False)
    assert proc.returncode != 0 and "non-empty" in proc.stderr


def test_runner_rejects_an_unknown_operation_before_any_work(tmp_path, ground_truth_tool, exact_runner):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, dynamic_config("delete"))
    # A typo in the last update: the runner must fail before the build and the
    # earlier searches, not when it reaches that operation.
    ops = [json.loads(line) for line in (out / "ops.jsonl").read_text().splitlines()]
    last = max(i for i, op in enumerate(ops) if op["op"] == "delete")
    ops[last]["op"] = "deletes"
    (out / "ops.jsonl").write_text("".join(json.dumps(op) + "\n" for op in ops))
    config = tmp_path / "c.json"
    config.write_text(json.dumps({"name": "exact", "build": {}, "search": [{}]}))
    proc = subprocess.run([str(exact_runner), "--problem", str(out), "--base", str(base_path), "--query",
                           str(query_path), "--config", str(config), "--out", str(tmp_path / "o")],
                          capture_output=True, text=True, check=False)
    assert proc.returncode != 0 and "unknown operation deletes" in proc.stderr
    assert not (tmp_path / "o/search").exists() and not (tmp_path / "o/updates").exists()


def test_evaluator_rejects_update_outputs_of_another_operation(tmp_path, ground_truth_tool, exact_runner):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, dynamic_config("delete"))
    runs = run_exact(exact_runner, tmp_path, out, base_path, query_path,
                     {"name": "exact", "build": {}, "search": [{}]})
    op_id = Problem(out).update_ops[0]["op_id"]
    path = runs / f"updates/{op_id}/summary.json"
    summary = json.loads(path.read_text())
    summary["op"] = "insert"
    path.write_text(json.dumps(summary))
    with pytest.raises(FormatError, match="op 'insert' != 'delete'"):
        evaluate(out, [runs], tmp_path / "res")


@pytest.mark.parametrize("tamper,message", [
    ("repeat", "appears twice"),
    ("dead", "is not live"),
])
def test_ground_truth_tool_rejects_updates_that_break_the_state(tmp_path, ground_truth_tool, tamper, message):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, dynamic_config("update_attr"))
    exp = Problem(out)
    first, second = exp.update_ops[:2]
    path = out / f"updates/{second['op_id']}/ids.npy"
    ids = np.load(path)
    if tamper == "repeat":
        ids[1] = ids[0]
    np.save(path, ids)
    if tamper == "dead":
        # Turn the problem into a delete problem whose second delete
        # repeats a target of the first one.
        ops = [json.loads(line) for line in (out / "ops.jsonl").read_text().splitlines()]
        for op in ops:
            if op["op"] == "update_attr":
                op["op"] = "delete"
                op.pop("attribute")
        (out / "ops.jsonl").write_text("".join(json.dumps(op) + "\n" for op in ops))
        ids = np.sort(np.concatenate([np.load(out / f"updates/{first['op_id']}/ids.npy")[:1], ids[1:]]))
        np.save(path, ids)
    proc = subprocess.run([str(ground_truth_tool), "--problem", str(out), "--base", str(base_path), "--query",
                           str(query_path), "--out", str(tmp_path / "gt")], capture_output=True, text=True, check=False)
    assert proc.returncode == 1 and message in proc.stderr
