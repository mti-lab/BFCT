"""Tests of the pipeline with a fake runner, and of the figure's point classes."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from bfct_bench.config import load_experiment, load_paths
from bfct_bench.pipeline import FAILURE_COLUMNS, Pipeline, main, parse_args
from bfct_bench.plot import (
    draw,
    line_pieces,
    log_midpoint,
    method_style,
    oracle_methods,
    percent_label,
    point_class,
    segments,
    shade,
)
from bfct_bench.plot_costs import (
    TIMER_FLOOR_SEC,
    Group,
    bar_limits,
    draw_bars,
    plot_update_times,
    series_columns,
    series_label,
    slot_layout,
    update_groups,
)
from bfct_bench.plot_drift import (
    BATCH_SHADE,
    drift_layout,
    drift_value,
    line_label,
    progress,
    series_style,
)
from bfct_bench.problem import FormatError, Problem
from synthetic import write_vectors

# A runner whose results depend on one search parameter "ef": for workload w,
# a query gets its ground truth when ef >= need[w] (+ full_bump[w] on a full,
# not subset, problem) and nothing otherwise. It reports its progress, sleeps
# build.sleep seconds in the build (build.load_sleep when it loads a saved
# index) and update.sleep seconds in every update operation, saves an empty index, writes the outputs of every update
# operation, and records every run. With search.invalid ("all", "full" or
# "dynamic": on every problem, on full problems only, or on dynamic problems
# only), it returns for the first query an ID that does not match its condition.
FAKE_RUNNER = f"""#!{sys.executable}
import hashlib, json, os, sys, time
import numpy as np
args = sys.argv[1:]
if args == ["--version"]:
    print(json.dumps({{"name": "fake", "version": "0", "index_version": "0",
                      "index_env": os.environ.get("FAKE_INDEX_ENV"), "capabilities": {{"save_index": True}}}}))
    sys.exit(0)
if args[0] == "--index-key":
    print(json.dumps({{"status": "ok", "index_key": {{}}}}))
    sys.exit(0)
opts = dict(zip(args[::2], args[1::2]))
exp, out = opts["--problem"], opts["--out"]
config = json.load(open(opts["--config"]))
manifest = json.load(open(os.path.join(exp, "manifest.json")))
os.makedirs(out, exist_ok=True)

def progress(op_id, op):
    with open(os.path.join(out, "progress.jsonl"), "a") as f:
        f.write(json.dumps({{"op_id": op_id, "op": op, "started_at": time.time()}}) + "\\n")

progress("build", "build")
time.sleep(config["build"].get("load_sleep" if "--index-in" in opts else "sleep", 0))
if "--index-out" in opts:
    os.makedirs(opts["--index-out"])
with open(os.path.join(os.path.dirname(sys.argv[0]), "calls.log"), "a") as f:
    f.write(json.dumps({{"problem": exp, "subset": "subset" in manifest, "ef": [s["ef"] for s in config["search"]],
                        "update": config.get("update"), "index_in": "--index-in" in opts}}) + "\\n")
for line in open(os.path.join(exp, "ops.jsonl")):
    op = json.loads(line)
    if op["op"] == "build":
        continue
    progress(op["op_id"], op["op"])
    if op["op"] == "search":
        gt = np.load(os.path.join(exp, "checkpoints", op["checkpoint"], "gt.npy"))
        for k, params in enumerate(config["search"]):
            d = os.path.join(out, "search", op["checkpoint"], str(k))
            os.makedirs(d)
            need = params["need"][op["workload"]]
            if "subset" not in manifest:
                need += params.get("full_bump", {{}}).get(op["workload"], 0)
            ids = gt if params["ef"] >= need else np.full_like(gt, -1)
            invalid = params.get("invalid")
            if invalid == "all" or (invalid == "full" and "subset" not in manifest) or \\
                    (invalid == "dynamic" and manifest["dynamic"] is not None):
                from bfct_bench.problem import Problem
                p = Problem(exp)
                cond = p.conditions(op["workload"])[int(p.query_rows(op["checkpoint"])[0])]
                miss = ~cond.matches(np.arange(p.dataset["base"]["count"]), p.predicates, p.attributes)
                ids = ids.copy()
                ids[0, 0] = int(np.flatnonzero(miss)[0])
            np.save(os.path.join(d, "ids.npy"), ids)
            np.save(os.path.join(d, "latency_ms.npy"), np.full(gt.shape[0], 1.0 + params["ef"] / 100))
    else:
        time.sleep(config.get("update", {{}}).get("sleep", 0))
        execution = config.get("update", {{}}).get("execution", "single")
        d = os.path.join(out, "updates", op["op_id"])
        os.makedirs(d)
        n = op["count"] if execution == "single" else 1
        np.save(os.path.join(d, "seconds.npy"), np.full(n, 0.001))
        json.dump({{"op": op["op"], "count": op["count"], "execution": execution}},
                  open(os.path.join(d, "summary.json"), "w"))
digest = hashlib.sha256(open(os.path.join(exp, "manifest.json"), "rb").read()).hexdigest()
json.dump({{"status": "ok", "error": None, "runner": {{"name": "fake", "version": "0"}}, "config": config,
           "manifest_sha256": digest, "peak_rss_bytes": 3 * 2**20, "search_rss_bytes": 2 * 2**20,
           "build_time_sec": 0.5, "index_size_bytes": 2**20, "aux_size_bytes": 2**10, "index_source": "built"}}, open(os.path.join(out, "summary.json"), "w"))
"""

WIDE, NARROW = "range_sel_0p5", "range_sel_0p1"
PROBLEM = {
    "seed": 1, "dataset": {"name": "synthetic", "metric": "l2"}, "top_k": 5,
    "attributes": [{"name": "price", "kind": "numeric", "dtype": "int32", "distribution": "uniform",
                    "min": 0, "max": 999}],
    "predicates": [{"id": "A", "attribute": "price"}],
    "selectivities": [0.5, 0.1],
}
DRIFT = {**PROBLEM, "dynamic": {"operation": "insert", "steps": 2, "final_ratio": 0.5}}
UPDATE_ONLY = {k: v for k, v in PROBLEM.items() if k not in ("predicates", "selectivities")}
UPDATE_ONLY["dynamic"] = {"operation": "delete", "steps": 2, "final_ratio": 0.5, "search": False}


def method(need: dict, full_bump: dict | None = None, invalid: str | None = None, **extra) -> dict:
    search = {"need": need, "full_bump": full_bump or {}, **({"invalid": invalid} if invalid else {})}
    return {"runner": "fake", "build": {"M": 4}, "search": search, "param": "ef", "min": 10, "max": 80, **extra}


METHODS = {
    # Tuning finds 30 (wide) and 50 (narrow): p_fix 50, production 50, 60.
    "good": method({WIDE: 30, NARROW: 50}),
    # On all queries, narrow needs 75: production 50, 60 miss, extra 70 misses, 80 (max) reaches.
    "late": method({WIDE: 30, NARROW: 50}, {NARROW: 25}),
    # Narrow never reaches the target: excluded, p_fix 20 from wide alone.
    "never": method({WIDE: 20, NARROW: 1000}),
    # Narrow is excluded in the tuning (p_fix 30); on all queries wide misses the
    # target up to max as well, so it is excluded too and max (80) is used.
    "lost": method({WIDE: 30, NARROW: 1000}, {WIDE: 1000}),
}


def write_yaml(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


class Setup:
    """A paths.yaml with a fake runner, the ground truth tool and a dataset, and experiment YAMLs."""

    def __init__(self, root: Path, ground_truth_tool: Path) -> None:
        self.root = root
        runners = root / "runners"
        (runners / "fake").mkdir(parents=True)
        self.runner = runners / "fake/fake_runner"
        self.runner.write_text(FAKE_RUNNER, encoding="utf-8")
        self.runner.chmod(0o755)
        (runners / "ground_truth").mkdir()
        (runners / "ground_truth/ground_truth").symlink_to(ground_truth_tool)

        rng = np.random.default_rng(0)
        data = root / "data"
        data.mkdir()
        write_vectors(data / "base.fvecs", rng.integers(0, 50, size=(600, 4)).astype("float32"), "fvecs")
        write_vectors(data / "query.fvecs", rng.integers(0, 50, size=(30, 4)).astype("float32"), "fvecs")
        # Relative paths resolve against the directory of paths.yaml.
        self.paths = write_yaml(root / "paths.yaml", {
            "cache": "cache", "work": "work", "runners": "runners",
            "datasets": {"synthetic": {"base": "data/base.fvecs", "query": "data/query.fvecs"}}})
        self.cache, self.work = root / "cache", root / "work"
        self.experiments = root / "experiments"
        self.experiments.mkdir()
        self.write("static", {"problem": PROBLEM, "tuning": {"remeasure": True, "queries": 10, "step": 10}, "methods": METHODS})
        self.write("drift", {"problem": DRIFT, "tuned_on": "static.yaml", "methods": METHODS})
        self.write("update", {"problem": UPDATE_ONLY, "methods": {
            "good": {"runner": "fake", "build": {"M": 4}, "update": [{"execution": "single"}, {"execution": "batch"}]}}})

    def write(self, name: str, payload: dict) -> Path:
        return write_yaml(self.experiments / f"{name}.yaml", payload)

    def read(self, name: str) -> dict:
        return yaml.safe_load((self.experiments / f"{name}.yaml").read_text())

    def main(self, command: str, name: str, *extra: str) -> int:
        return main([command, str(self.experiments / f"{name}.yaml"), "--paths", str(self.paths), *extra])

    def calls(self) -> list[dict]:
        log = self.runner.parent / "calls.log"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def pipeline(self, name: str) -> Pipeline:
        return Pipeline(load_experiment(self.experiments / f"{name}.yaml"), load_paths(self.paths))

    def status(self, name: str) -> dict[str, tuple[str, str]]:
        return {m: (state, detail) for m, state, detail in self.pipeline(name).status()}

    def selection(self, name: str) -> dict:
        return json.loads((self.work / name / "results/selection.json").read_text())


@pytest.fixture
def setup(tmp_path, ground_truth_tool) -> Setup:
    return Setup(tmp_path, ground_truth_tool)


def test_pipeline_end_to_end(setup, capsys):
    assert setup.main("run", "static") == 0
    work = setup.work / "static"

    selection = setup.selection("static")
    by_name = {x["method_name"]: x for x in selection["methods"]}
    assert [x["method_name"] for x in selection["methods"]] == ["good", "late", "never", "lost"]
    assert by_name["good"]["p_fix"] == 50 and by_name["good"]["chosen"] == 50
    assert by_name["good"]["reaches_target"] and not by_name["good"]["tuning_capped"]
    assert by_name["late"]["chosen"] == 80 and by_name["late"]["reaches_target"]
    assert sorted(by_name["late"]["min_recall"]) == ["50", "60", "70", "80"]
    assert by_name["good"]["excluded"] == [] and by_name["late"]["excluded"] == []
    assert by_name["never"]["p_fix"] == 20 and not by_name["never"]["tuning_capped"]
    assert by_name["never"]["chosen"] == 20 and by_name["never"]["reaches_target"]
    assert by_name["never"]["excluded"] == [NARROW] and by_name["never"]["excluded_full"] == []
    assert by_name["lost"]["p_fix"] == 30 and not by_name["lost"]["tuning_capped"]
    assert by_name["lost"]["chosen"] == 80 and not by_name["lost"]["reaches_target"]
    assert by_name["lost"]["excluded"] == sorted([WIDE, NARROW]) and by_name["lost"]["excluded_full"] == [WIDE]
    assert by_name["lost"]["min_recall"] == {}
    # The recall of every workload, excluded or not, stays on record.
    assert sorted(by_name["lost"]["recall"]) == ["30", "40", "50", "70", "80"]
    assert by_name["lost"]["recall"]["80"] == {NARROW: 0.0, WIDE: 0.0}
    assert by_name["never"]["recall"] == {"20": {NARROW: 0.0, WIDE: 1.0}}

    # Static full runs: one value per start in ascending order from p_fix, on every query, up to
    # the first that reaches the target ("good" stops at 50 and never runs 60).
    static = [c for c in setup.calls() if not c["subset"]]
    assert [c["ef"] for c in static] == [[50], [50], [60], [70], [80], [20], [30], [40], [50], [70], [80]]
    # Every output of a method is in its own directory.
    good = work / "methods/good"
    assert sorted(p.name for p in good.iterdir()) == ["configs", "method.json", "runs", "selection.json", "tuning"]
    assert [p.name for p in (good / "runs").iterdir()] == ["ef_50"]

    # Each run was evaluated when it ended: its results.csv, and a line per search in the log.
    with (good / "runs/ef_50/results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {(r["workload_id"], float(r["recall_tie"])) for r in rows} == {(WIDE, 1.0), (NARROW, 1.0)}
    assert all(float(r["qps"]) > 0 for r in rows)
    assert any((p / "results.csv").exists() for p in (good / "tuning/runs/workloads").glob("*/*"))
    assert f"{rows[0]['checkpoint_id']} " in capsys.readouterr().out
    assert "recall_tie 1.0000" in (work / "run.log").read_text()

    # The combined results, the figure and its points: "never" misses the target on the narrow workload.
    with (work / "results/results.csv").open() as f:
        assert {r["method_name"] for r in csv.DictReader(f)} == {"good", "late", "never", "lost"}
    for stem in ("static", "static_search_only"):
        assert (work / f"figures/{stem}.pdf").stat().st_size > 0
        assert (work / f"figures/{stem}.png").stat().st_size > 0
    with (work / "figures/static_points.csv").open() as f:
        points = {(r["method_name"], r["workload_id"]): r for r in csv.DictReader(f)}
    assert points[("good", NARROW)]["value"] == "50" and points[("good", NARROW)]["point"] == "filled"
    assert points[("never", NARROW)]["point"] == "hidden" and points[("never", WIDE)]["point"] == "filled"
    assert points[("never", NARROW)]["excluded"] == "True" and points[("never", WIDE)]["excluded"] == "False"
    # The build time, index size and memory figures, from the run at each chosen value.
    for stem in ("static_build_time", "static_index_size", "static_memory"):
        assert (work / f"figures/{stem}.pdf").stat().st_size > 0
    with (work / "figures/static_costs.csv").open() as f:
        costs = list(csv.DictReader(f))
    assert [(r["method_name"], r["value"], r["search_rss_bytes"]) for r in costs] == [
        ("good", "50", str(2 * 2**20)), ("late", "80", str(2 * 2**20)), ("never", "20", str(2 * 2**20)),
        ("lost", "80", str(2 * 2**20))]
    assert all(r["aux_size_bytes"] == str(2**10) for r in costs)

    # The problem is in the cache under a name made from its content.
    problem = Problem(Path(json.loads((work / "problem.json").read_text())["path"]))
    assert problem.root.parent == setup.cache / "problems" and problem.root.name.startswith("synthetic-")
    assert problem.name == problem.root.name

    # Running again reuses every output.
    before = len(setup.calls())
    assert setup.main("run", "static") == 0
    assert len(setup.calls()) == before

    # The drift experiment measures p, p + 10, p + 20, p + 40 within [10, 80] of the static experiment.
    assert setup.main("run", "drift") == 0
    drift = setup.selection("drift")["methods"]
    assert {x["method_name"]: x["values"] for x in drift} == {"good": [50, 60, 70], "late": [80],
                                                              "never": [20, 30, 40, 60], "lost": [80]}
    assert {x["method_name"]: x["p_capped"] for x in drift} == {"good": False, "late": False, "never": False,
                                                                "lost": True}
    assert {x["method_name"]: x["excluded"] for x in drift}["never"] == [NARROW]
    assert (setup.work / "drift/methods/good/runs/execution_single/update_times.csv").exists()

    # The update-only experiment runs once per update setting, without searches.
    before = len(setup.calls())
    assert setup.main("run", "update") == 0
    update = setup.calls()[before:]
    assert [(c["ef"], c["update"]) for c in update] == [([], {"execution": "single"}), ([], {"execution": "batch"})]
    with (setup.work / "update/results/update_times.csv").open() as f:
        assert {r["execution"] for r in csv.DictReader(f)} == {"single", "batch"}
    # The update-time figures: one slot per method, and one per method at each of the two stages.
    for name in ("drift", "update"):
        for stem in (f"{name}_update_time", f"{name}_update_time_by_stage"):
            assert (setup.work / f"{name}/figures/{stem}.pdf").stat().st_size > 0
    with (setup.work / "update/figures/update_update_time.csv").open() as f:
        stats = {(r["series"], r["execution"], r["stage"]): r for r in csv.DictReader(f)}
    assert stats[("good", "batch", "")]["n"] == "2" and stats[("good", "batch", "1")]["n"] == "1"
    assert float(stats[("good", "single", "")]["median"]) == pytest.approx(0.001)
    # A skipped method is left out of the figures (none remain here), not of the statistics.
    out = setup.work / "skipped"
    assert plot_update_times(setup.work / "update/results/update_times.csv", out, "u", skip={"good"}) == []
    assert (out / "u_update_time.csv").read_text() == (setup.work / "update/figures/update_update_time.csv").read_text()
    # The drift figures (recall and QPS per stage) for the experiment with searches only.
    for stem in ("drift_drift_recall", "drift_drift_qps"):
        assert (setup.work / f"drift/figures/{stem}.pdf").stat().st_size > 0
    assert not list((setup.work / "update/figures").glob("*_drift_*"))
    # Nothing failed: failures.csv has its header only.
    for name in ("static", "drift", "update"):
        assert (setup.work / f"{name}/results/failures.csv").read_text().splitlines() == [",".join(FAILURE_COLUMNS)]
    # Three problems, all in the cache.
    assert len(list((setup.cache / "problems").glob("synthetic-*"))) == 3


def test_capped_tuning_is_judged_on_all_queries(setup):
    # Every workload misses the target at max on the subset (capped), so the
    # tuning excludes none: max is measured on all queries, and the workloads
    # that miss it there are excluded by the same rule as in the tuning.
    setup.write("capped", {"problem": PROBLEM, "tuning": {"remeasure": True, "queries": 10, "step": 10}, "methods": {
        # On all queries both workloads need 70: max reaches the target.
        "both": method({WIDE: 1000, NARROW: 1000}, {WIDE: -930, NARROW: -930}),
        # On all queries wide needs 70 and narrow still misses: narrow is excluded.
        "one": method({WIDE: 1000, NARROW: 1000}, {WIDE: -930}),
        # On all queries both still miss: max is a fallback.
        "none": method({WIDE: 1000, NARROW: 1000}),
    }})
    assert setup.main("run", "capped") == 0
    by_name = {x["method_name"]: x for x in setup.selection("capped")["methods"]}
    for name in ("both", "one", "none"):
        assert by_name[name]["tuning_capped"] and by_name[name]["p_fix"] == 80 and by_name[name]["chosen"] == 80
    assert by_name["both"]["reaches_target"] and by_name["both"]["excluded"] == []
    assert by_name["both"]["min_recall"] == {"80": 1.0}
    assert by_name["one"]["reaches_target"]
    assert by_name["one"]["excluded"] == [NARROW] and by_name["one"]["excluded_full"] == [NARROW]
    assert not by_name["none"]["reaches_target"]
    assert by_name["none"]["excluded"] == sorted([WIDE, NARROW]) and by_name["none"]["min_recall"] == {}
    assert by_name["none"]["recall"] == {"80": {NARROW: 0.0, WIDE: 0.0}}


def test_experiments_share_the_problem_and_the_index(setup):
    assert setup.main("run", "static", "--methods", "good") == 0
    # The same problem written another way (other comments, order and explicit defaults) with another method.
    text = "# another experiment\n" + yaml.safe_dump({
        "methods": {"other": METHODS["good"]}, "tuning": {"remeasure": True, "queries": 10},
        "problem": {**dict(reversed(list(PROBLEM.items()))), "queries": None}})
    (setup.experiments / "other.yaml").write_text(text)
    before = len(setup.calls())
    assert setup.main("run", "other") == 0
    paths = [json.loads((setup.work / n / "problem.json").read_text())["path"] for n in ("static", "other")]
    assert paths[0] == paths[1]
    # Every run of the other experiment loads the index the first one built.
    assert all(c["index_in"] for c in setup.calls()[before:])


def test_problem_queries_evaluate_the_first_rows(setup):
    setup.write("few", {"problem": {**PROBLEM, "queries": 12}, "tuning": {"remeasure": True, "queries": 10, "step": 10},
                        "methods": {"good": METHODS["good"]}})
    assert setup.main("generate", "few") == 0
    assert setup.main("generate", "static") == 0
    few, full = setup.pipeline("few").problem(), setup.pipeline("static").problem()
    assert few.root != full.root
    for op in few.search_ops:
        cp = op["checkpoint"]
        assert few.query_rows(cp).tolist() == list(range(12))
        # The conditions and the ground truth of the first rows do not depend on the number of queries.
        assert np.array_equal(few.ground_truth(cp), full.ground_truth(cp)[:12])
    with pytest.raises(FormatError, match="tuning.queries"):
        # With remeasure, tuning.queries defaults to 1000.
        load_experiment(setup.write("bad", {"problem": {**PROBLEM, "queries": 5}, "tuning": {"remeasure": True},
                                            "methods": METHODS}))


def test_methods_are_rerun_one_at_a_time(setup, capsys):
    assert setup.main("run", "static", "--methods", "good", "late") == 0
    assert setup.main("status", "static") == 0
    assert "ok, ef = 50" in capsys.readouterr().out
    status = setup.status("static")
    assert status["good"] == ("done", "ok, ef = 50") and status["never"] == ("new", "")

    # A method added later (here: one not run yet) is the only one run.
    before = len(setup.calls())
    assert setup.main("run", "static") == 0
    assert len(setup.calls()) > before
    assert [x["method_name"] for x in setup.selection("static")["methods"]] == ["good", "late", "never", "lost"]

    # A changed method is stale: an error until rerun; the other methods go on.
    payload = setup.read("static")
    payload["methods"]["good"]["build"] = {"M": 8}
    setup.write("static", payload)
    before = len(setup.calls())
    assert setup.main("run", "static") == 1
    assert "method changed" in capsys.readouterr().err
    assert len(setup.calls()) == before
    # The report leaves the stale method out.
    assert [x["method_name"] for x in setup.selection("static")["methods"]] == ["late", "never", "lost"]
    with pytest.raises(SystemExit):
        parse_args(["run", "x.yaml", "--rerun"])
    assert setup.main("run", "static", "--methods", "good", "--rerun") == 0
    assert len(list((setup.work / "static/trash").glob("good-*"))) == 1
    assert {c["ef"][0] for c in setup.calls()[before:]} >= {10, 50}
    assert [x["method_name"] for x in setup.selection("static")["methods"]] == ["good", "late", "never", "lost"]


def test_rerun_keeps_the_outputs_when_the_runner_is_missing(setup, capsys):
    assert setup.main("run", "static", "--methods", "good") == 0
    away = setup.runner.with_name("away")
    setup.runner.rename(away)
    assert setup.main("run", "static", "--methods", "good", "--rerun") == 1
    assert "runner fake not found" in capsys.readouterr().err
    assert not (setup.work / "static/trash").exists()
    away.rename(setup.runner)
    assert setup.status("static")["good"][0] == "done"


def test_rerun_keeps_the_outputs_when_tuned_on_is_not_done(setup, capsys):
    assert setup.main("run", "static", "--methods", "good") == 0
    assert setup.main("run", "drift", "--methods", "good") == 0
    for name in ("static", "drift"):
        payload = setup.read(name)
        payload["methods"]["good"]["search"]["need"][NARROW] = 60
        setup.write(name, payload)
    capsys.readouterr()
    assert setup.main("run", "drift", "--methods", "good", "--rerun") == 0
    assert "skipped, the old outputs stay: good is stale in static" in capsys.readouterr().out
    assert not (setup.work / "drift/trash").exists()
    assert (setup.work / "drift/methods/good/selection.json").exists()


def test_methods_command_prints_the_names_without_paths(setup, capsys):
    capsys.readouterr()
    assert main(["methods", str(setup.experiments / "static.yaml")]) == 0
    assert capsys.readouterr().out.split() == ["good", "late", "never", "lost"]
    assert main(["methods", str(setup.experiments / "missing.yaml")]) == 1


def test_stopped_method_resumes(setup):
    assert setup.main("run", "static", "--methods", "late") == 0
    late = setup.work / "static/methods/late"
    # As if the pipeline had stopped after the runs, before the selection: the runs are reused.
    (late / "selection.json").unlink()
    (late / "error.txt").write_text("stopped\n")
    assert setup.status("static")["late"] == ("failed", "stopped")
    before = len(setup.calls())
    assert setup.main("run", "static", "--methods", "late") == 0
    assert len(setup.calls()) == before
    assert not (late / "error.txt").exists() and (late / "selection.json").exists()


def test_dynamic_experiment_starts_from_the_static_experiment(setup, capsys):
    # The static method is not run: the dynamic one is skipped.
    assert setup.main("run", "drift", "--methods", "good") == 0
    assert "skipped: good is new in static" in capsys.readouterr().out
    assert not (setup.work / "drift/methods/good").exists()

    assert setup.main("run", "static", "--methods", "good") == 0
    assert setup.main("run", "drift", "--methods", "good") == 0
    assert setup.selection("drift")["methods"][0]["values"] == [50, 60, 70]

    # A changed static method makes the dynamic one stale, also once the static one is run again.
    for name in ("static", "drift"):
        payload = setup.read(name)
        payload["methods"]["good"]["search"]["need"][NARROW] = 60
        setup.write(name, payload)
    assert setup.status("drift")["good"][0] == "stale"
    assert "tuned_on: good is stale in static" in setup.status("drift")["good"][1]
    assert setup.main("run", "static", "--methods", "good", "--rerun") == 0
    assert setup.status("drift")["good"] == ("stale", "method, tuned_on changed")
    assert setup.main("run", "drift", "--methods", "good") == 1
    assert setup.main("run", "drift", "--methods", "good", "--rerun") == 0
    assert setup.selection("drift")["methods"][0]["values"] == [60, 70, 80]

    # A method defined differently from the static experiment is an error.
    payload = setup.read("drift")
    payload["methods"]["good"]["max"] = 70
    setup.write("drift", payload)
    assert setup.main("run", "drift", "--methods", "good") == 1
    assert "max differ from the tuned_on experiment static" in capsys.readouterr().err


def test_tuned_on_needs_the_same_dataset_and_metric(setup, capsys):
    # The method definitions match, but the value would be chosen under L2 and measured under IP.
    assert setup.main("run", "static", "--methods", "good") == 0
    payload = setup.read("drift")
    payload["problem"] = {**payload["problem"], "dataset": {"name": "synthetic", "metric": "ip"}}
    setup.write("drift", payload)
    assert setup.main("run", "drift", "--methods", "good") == 1
    assert "differs from {'name': 'synthetic', 'metric': 'l2'} of the tuned_on experiment static" in capsys.readouterr().err


def test_timeouts(setup):
    # The build of the first tuning run takes too long: the method is not run further.
    slow = method({WIDE: 30, NARROW: 50})
    slow["build"] = {"M": 4, "sleep": 60}
    setup.write("static", {"problem": PROBLEM, "tuning": {"remeasure": True, "queries": 10}, "timeout": {"build_hours": 0.001},
                           "methods": {"slow": slow, "good": METHODS["good"]}})
    assert setup.main("run", "static") == 0
    by_name = {x["method_name"]: x for x in setup.selection("static")["methods"]}
    assert by_name["slow"]["status"] == "timeout" and "exceeded the build timeout" in by_name["slow"]["error"]
    assert by_name["good"]["status"] == "ok"
    first = setup.work / "static/methods/slow/tuning/runs/all/ef_10"
    assert json.loads((first / "summary.json").read_text())["status"] == "timeout"
    # A stopped run keeps no index.
    assert len(list((setup.cache / "indexes/fake").iterdir())) == 1
    # It is not run again.
    before = len(setup.calls())
    assert setup.main("run", "static") == 0
    assert len(setup.calls()) == before

    # One update operation takes too long: the whole run ends timeout.
    drift = {"problem": DRIFT, "tuned_on": "static.yaml", "timeout": {"update_hours": 0.001},
             "methods": {"good": {**METHODS["good"], "update": [{"execution": "single", "sleep": 60},
                                                                {"execution": "batch"}]}}}
    setup.write("drift", drift)
    assert setup.main("run", "drift") == 0
    entries = setup.selection("drift")["methods"]
    assert [(x["run"], x["status"]) for x in entries] == [("execution_single_sleep_60", "timeout"),
                                                           ("execution_batch", "ok")]
    assert "exceeded the update timeout" in entries[0]["error"]
    with (setup.work / "drift/results/results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["status"] for r in rows if json.loads(r["update_params"]).get("sleep")] == ["timeout"]


def test_timeout_after_the_first_tuning_run(setup):
    # The first tuning run builds the index; loading it in the next run takes too
    # long. The tuning ends timeout, as on the first run, and is not run again.
    slow = method({WIDE: 30, NARROW: 50})
    slow["build"] = {"M": 4, "load_sleep": 60}
    setup.write("static", {"problem": PROBLEM, "tuning": {"remeasure": True, "queries": 10}, "timeout": {"build_hours": 0.001},
                           "methods": {"slow": slow}})
    assert setup.main("run", "static") == 0
    [entry] = setup.selection("static")["methods"]
    assert entry["status"] == "timeout" and "exceeded the build timeout" in entry["error"]
    assert setup.status("static")["slow"][0] == "done"
    before = len(setup.calls())
    assert setup.main("run", "static") == 0
    assert len(setup.calls()) == before


def test_invalid_results_are_not_compared(setup):
    # "tune_bad" is invalid on the tuning subsets, "full_bad" only on the full
    # problem, "drift_bad" only after the updates.
    methods = {"good": METHODS["good"], "tune_bad": method({WIDE: 30, NARROW: 50}, invalid="all"),
               "full_bad": method({WIDE: 30, NARROW: 50}, invalid="full"),
               "drift_bad": method({WIDE: 30, NARROW: 50}, invalid="dynamic")}
    setup.write("static", {"problem": PROBLEM, "tuning": {"remeasure": True, "queries": 10, "step": 10}, "methods": methods})
    assert setup.main("run", "static") == 0
    by_name = {x["method_name"]: x for x in setup.selection("static")["methods"]}
    assert {n: x["status"] for n, x in by_name.items()} == {
        "good": "ok", "tune_bad": "invalid", "full_bad": "invalid", "drift_bad": "ok"}
    assert "2 returned IDs" in by_name["tune_bad"]["error"] and by_name["full_bad"]["run"] == "ef_50"
    work = setup.work / "static"
    tuning = json.loads((work / "methods/tune_bad/tuning/tuning.json").read_text())
    assert tuning["status"] == "invalid"
    # The invalid run is in results.csv, marked; the figures leave it out.
    with (work / "results/results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["status"] for r in rows if r["method_name"] == "full_bad"} == {"invalid"}
    assert sum(int(r["invalid_ids"]) for r in rows if r["method_name"] == "full_bad") == 2
    assert {r["status"] for r in rows if r["method_name"] != "full_bad"} == {"ok"}
    with (work / "figures/static_points.csv").open() as f:
        assert {r["method_name"] for r in csv.DictReader(f)} == {"good", "drift_bad"}
    with (work / "figures/static_costs.csv").open() as f:
        assert {r["method_name"] for r in csv.DictReader(f)} == {"good", "drift_bad"}
    # A done method is not run again.
    before = len(setup.calls())
    assert setup.main("run", "static") == 0
    assert len(setup.calls()) == before

    # A selection written before the evaluator checked the IDs is corrected by the report.
    path = work / "methods/full_bad/selection.json"
    stale = json.loads(path.read_text())
    stale["entries"] = [{**by_name["good"], "method_name": "full_bad"}]
    path.write_text(json.dumps(stale))
    assert setup.main("report", "static") == 0
    entry = next(x for x in setup.selection("static")["methods"] if x["method_name"] == "full_bad")
    assert entry["status"] == "invalid" and "returned IDs" in entry["error"]

    # Dynamic: the run of each update setting is marked on its own.
    drift = {"problem": DRIFT, "tuned_on": "static.yaml",
             "methods": {"good": METHODS["good"], "drift_bad": {**methods["drift_bad"], "update": [
                 {"execution": "single"}, {"execution": "batch"}]}}}
    setup.write("drift", drift)
    assert setup.main("run", "drift") == 0
    entries = setup.selection("drift")["methods"]
    assert [(x["method_name"], x["status"]) for x in entries] == [
        ("good", "ok"), ("drift_bad", "invalid"), ("drift_bad", "invalid")]
    with (setup.work / "drift/results/update_times.csv").open() as f:
        assert {r["method_name"] for r in csv.DictReader(f)} == {"good"}

    # results/failures.csv: one row per failed measurement, with the run that failed.
    def failures(name: str) -> list[tuple[str, str, str]]:
        with (setup.work / name / "results/failures.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert all(r["error"] for r in rows)
        return [(r["method"], r["run"], r["status"]) for r in rows]

    assert failures("static") == [("tune_bad", "tuning", "invalid"), ("full_bad", "production", "invalid")]
    assert failures("drift") == [("drift_bad", "execution_single", "invalid"),
                                 ("drift_bad", "execution_batch", "invalid")]
    assert "report: 2 failed measurements" in (setup.work / "drift/run.log").read_text()


def test_run_script_returns_and_records_the_invalid_outcome(setup, capsys):
    # The run script itself decides a run's outcome: the CLI fails on an
    # invalid run, run_info.json records it, and a reused run returns it.
    from bfct_bench.run import main as run_main
    from bfct_bench.run import run

    assert setup.main("run", "static", "--methods", "good") == 0
    problem = setup.pipeline("static").problem()
    config = setup.root / "bad.json"
    config.write_text(json.dumps({"name": "bad", "build": {"M": 4},
                                  "search": [{"ef": 80, "need": {WIDE: 0, NARROW: 0}, "invalid": "all"}]}))
    out = setup.root / "runs/bad"
    args = ["--runner", str(setup.runner), "--problem", str(problem.root), "--base", str(setup.root / "data/base.fvecs"),
            "--query", str(setup.root / "data/query.fvecs"), "--config", str(config), "--out", str(out),
            "--sha-cache", str(setup.root / "sha.json")]
    assert run_main(args) == 1
    assert f"run: {out}: invalid" in capsys.readouterr().out
    outcome = json.loads((out / "run_info.json").read_text())["outcome"]
    assert outcome["status"] == "invalid" and "returned IDs" in outcome["error"]
    # The runner's own summary is left as it wrote it.
    assert json.loads((out / "summary.json").read_text())["status"] == "ok"
    reused = run(setup.runner, problem.root, setup.root / "data/base.fvecs", setup.root / "data/query.fvecs",
                 config, out, sha_cache=None, log=lambda _: None)
    assert (reused["status"], reused["error"]) == (outcome["status"], outcome["error"])
    assert run_main(args) == 1


def test_report_correction_reaches_tuned_on_experiments(setup):
    # A selection written before the evaluator checked the IDs says ok; the
    # drift experiment tuned on it is done with it.
    methods = {"good": METHODS["good"], "full_bad": method({WIDE: 30, NARROW: 50}, invalid="full")}
    setup.write("static", {"problem": PROBLEM, "tuning": {"remeasure": True, "queries": 10, "step": 10}, "methods": methods})
    setup.write("drift", {"problem": DRIFT, "tuned_on": "static.yaml", "methods": {"full_bad": methods["full_bad"]}})
    assert setup.main("run", "static") == 0
    good = json.loads((setup.work / "static/methods/good/selection.json").read_text())["entries"][0]
    path = setup.work / "static/methods/full_bad/selection.json"
    selection = json.loads(path.read_text())
    assert selection["entries"][0]["status"] == "invalid"
    selection["entries"] = [{**good, "method_name": "full_bad"}]
    path.write_text(json.dumps(selection))
    assert setup.main("run", "drift") == 0
    assert setup.status("drift")["full_bad"][0] == "done"
    # The report corrects the method's own selection.json, which the drift
    # experiment reads, so the drift method becomes stale.
    assert setup.main("report", "static") == 0
    assert json.loads(path.read_text())["entries"][0]["status"] == "invalid"
    state, detail = setup.status("drift")["full_bad"]
    assert state == "stale" and "ended invalid" in detail


def test_runner_env_change_makes_methods_stale(setup, monkeypatch):
    # The same executable loading another BLAS library or dispatching to
    # another SIMD level (index_env of --version) measures anew.
    assert setup.main("run", "static", "--methods", "good") == 0
    assert setup.status("static")["good"][0] == "done"
    monkeypatch.setenv("FAKE_INDEX_ENV", "other")
    assert setup.status("static")["good"] == ("stale", "runner_env changed")


@pytest.mark.parametrize("change", ["runner", "method"])
def test_report_includes_stale_without_changing_saved_measurements(setup, change):
    assert setup.main("run", "static", "--methods", "good", "never") == 0
    if change == "runner":
        setup.runner.write_text(setup.runner.read_text() + "\n# Another runner version.\n")
        stale = {"good": "runner_sha256 changed", "never": "runner_sha256 changed"}
    else:
        payload = setup.read("static")
        payload["methods"]["good"]["build"] = {"M": 8}
        setup.write("static", payload)
        stale = {"good": "method changed"}
    assert setup.main("report", "static") == 0
    assert {x["method_name"] for x in setup.selection("static")["methods"]} == {"good", "never"} - stale.keys()

    work = setup.work / "static"
    # Missing and outdated per-run CSVs must stay as they are: inspection
    # evaluates the raw outputs without changing files used for resuming.
    per_run = work / "methods/good/runs/ef_50/results.csv"
    per_run.unlink()
    outdated = work / "methods/never/runs/ef_20/results.csv"
    outdated.write_text("old evaluator's results\n")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns)
              for directory in ("methods", "results", "figures")
              for p in (work / directory).rglob("*") if p.is_file()}
    calls = setup.calls()
    assert setup.main("report", "static", "--include-stale", "--no-oracle") == 0
    assert setup.calls() == calls
    after = {p: (p.read_bytes(), p.stat().st_mtime_ns)
             for directory in ("methods", "results", "figures")
             for p in (work / directory).rglob("*") if p.is_file()}
    assert after == before
    assert not per_run.exists()
    report = work / "reports/include_stale"
    selection = json.loads((report / "results/selection.json").read_text())
    assert selection["include_stale"] is True and selection["stale_methods"] == stale
    assert {x["method_name"] for x in selection["methods"]} == {"good", "never"}
    with (report / "figures/static_including_stale_points.csv").open() as f:
        assert {r["method_name"] for r in csv.DictReader(f)} == {"good", "never"}
    assert (report / "figures/static_including_stale.pdf").stat().st_size > 0
    assert (report / "figures/static_including_stale_build_time.pdf").stat().st_size > 0
    assert all(setup.status("static")[name][0] == "stale" for name in stale)
    # An inspection report also replaces its figures as a whole.
    leftover = report / "figures/old.pdf"
    leftover.write_text("old figure")
    assert setup.main("report", "static", "--include-stale") == 0
    assert not leftover.exists()


def test_report_includes_stale_dynamic_results(setup):
    assert setup.main("run", "static", "--methods", "good") == 0
    payload = setup.read("drift")
    payload["methods"] = {"good": {**METHODS["good"], "update": [{"execution": "single"}, {"execution": "batch"}]}}
    setup.write("drift", payload)
    assert setup.main("run", "drift") == 0
    setup.runner.write_text(setup.runner.read_text() + "\n# Another runner version.\n")
    assert setup.status("drift")["good"][0] == "stale"
    assert setup.main("report", "drift", "--include-stale") == 0
    report = setup.work / "drift/reports/include_stale"
    selection = json.loads((report / "results/selection.json").read_text())
    assert "tuned_on: good is stale in static" in selection["stale_methods"]["good"]
    assert {x["p"] for x in selection["methods"]} == {50}
    assert (report / "figures/drift_including_stale_drift_recall.pdf").stat().st_size > 0
    assert (report / "figures/drift_including_stale_update_time.pdf").stat().st_size > 0
    with (report / "results/update_times.csv").open() as f:
        assert {r["execution"] for r in csv.DictReader(f)} == {"single", "batch"}


def test_report_includes_stale_update_only_results(setup):
    assert setup.main("run", "update") == 0
    setup.runner.write_text(setup.runner.read_text() + "\n# Another runner version.\n")
    assert setup.main("report", "update", "--include-stale") == 0
    report = setup.work / "update/reports/include_stale"
    assert (report / "figures/update_including_stale_update_time.pdf").stat().st_size > 0
    with (report / "results/update_times.csv").open() as f:
        assert {r["execution"] for r in csv.DictReader(f)} == {"single", "batch"}


def test_inspection_corrects_invalid_only_in_its_own_selection(setup):
    methods = {"good": METHODS["good"], "bad": method({WIDE: 30, NARROW: 50}, invalid="full")}
    setup.write("static", {"problem": PROBLEM, "tuning": {"remeasure": True, "queries": 10, "step": 10}, "methods": methods})
    assert setup.main("run", "static") == 0
    good = json.loads((setup.work / "static/methods/good/selection.json").read_text())["entries"][0]
    path = setup.work / "static/methods/bad/selection.json"
    # A selection made before the evaluator checked the IDs claims ok.
    path.write_text(json.dumps({"entries": [{**good, "method_name": "bad"}]}))
    before = path.read_bytes()
    setup.runner.write_text(setup.runner.read_text() + "\n# Another runner version.\n")
    assert setup.main("report", "static", "--include-stale") == 0
    assert path.read_bytes() == before
    report = setup.work / "static/reports/include_stale"
    selection = json.loads((report / "results/selection.json").read_text())
    assert [(x["method_name"], x["status"]) for x in selection["methods"]] == [("good", "ok"), ("bad", "invalid")]
    with (report / "figures/static_including_stale_points.csv").open() as f:
        assert {r["method_name"] for r in csv.DictReader(f)} == {"good"}


@pytest.mark.parametrize("change", ["metric", "queries"])
def test_include_stale_rejects_other_problems(setup, capsys, change):
    assert setup.main("run", "static", "--methods", "good") == 0
    payload = setup.read("static")
    if change == "metric":
        payload["problem"]["dataset"]["metric"] = "ip"
    else:
        payload["problem"]["queries"] = 12
    setup.write("static", payload)
    assert setup.main("generate", "static") == 0
    assert setup.main("report", "static", "--include-stale") == 1
    assert "--include-stale requires the same problem" in capsys.readouterr().err
    with (setup.work / "static/reports/include_stale/results/results.csv").open() as f:
        assert list(csv.DictReader(f)) == []


def test_include_stale_leaves_out_only_the_unreadable_method(setup, capsys):
    # Saved outputs in an older format stop only their own method: here the
    # update summaries of good lack execution, and late is still reported.
    assert setup.main("run", "static", "--methods", "good", "late") == 0
    assert setup.main("run", "drift", "--methods", "good", "late") == 0
    setup.runner.write_text(setup.runner.read_text() + "\n# Another runner version.\n")
    for path in (setup.work / "drift/methods/good/runs").glob("*/updates/*/summary.json"):
        summary = json.loads(path.read_text())
        del summary["execution"]
        path.write_text(json.dumps(summary))
    capsys.readouterr()
    assert setup.main("report", "drift", "--include-stale") == 1
    assert "report: good: left out: its saved outputs cannot be evaluated" in capsys.readouterr().err
    report = setup.work / "drift/reports/include_stale"
    selection = json.loads((report / "results/selection.json").read_text())
    assert set(selection["stale_methods"]) == {"late"}
    assert {x["method_name"] for x in selection["methods"]} == {"late"}
    for name in ("results.csv", "update_times.csv"):
        with (report / "results" / name).open() as f:
            assert {r["method_name"] for r in csv.DictReader(f)} == {"late"}
    assert (report / "figures/drift_including_stale_drift_recall.pdf").stat().st_size > 0


def test_include_stale_checks_the_selection_keys(setup, capsys):
    # A selection without a key the figures read leaves out its method before the figures.
    assert setup.main("run", "static", "--methods", "good", "never") == 0
    setup.runner.write_text(setup.runner.read_text() + "\n# Another runner version.\n")
    path = setup.work / "static/methods/good/selection.json"
    selection = json.loads(path.read_text())
    del selection["entries"][0]["tuning_capped"]
    path.write_text(json.dumps(selection))
    capsys.readouterr()
    assert setup.main("report", "static", "--include-stale") == 1
    assert "good: a selection entry lacks tuning_capped" in capsys.readouterr().err
    report = setup.work / "static/reports/include_stale"
    assert set(json.loads((report / "results/selection.json").read_text())["stale_methods"]) == {"never"}
    with (report / "figures/static_including_stale_points.csv").open() as f:
        assert {r["method_name"] for r in csv.DictReader(f)} == {"never"}


def test_include_stale_needs_no_current_inputs(setup):
    # Without the runner, the methods are stale, not failures: their saved
    # outputs are evaluated without it.
    assert setup.main("run", "static", "--methods", "good") == 0
    assert setup.main("run", "drift", "--methods", "good") == 0
    setup.runner.unlink()
    assert setup.main("report", "static") == 1
    assert setup.main("report", "static", "--include-stale") == 0
    selection = json.loads((setup.work / "static/reports/include_stale/results/selection.json").read_text())
    assert "current inputs cannot be computed: runner fake not found" in selection["stale_methods"]["good"]
    # A dynamic method defined differently from its tuned_on experiment as well.
    payload = setup.read("drift")
    payload["methods"]["good"]["max"] = 70
    setup.write("drift", payload)
    assert setup.main("report", "drift", "--include-stale") == 0
    selection = json.loads((setup.work / "drift/reports/include_stale/results/selection.json").read_text())
    assert "current inputs cannot be computed" in selection["stale_methods"]["good"]
    assert {x["p"] for x in selection["methods"]} == {50}


def test_report_needs_the_problem(setup, capsys):
    assert setup.main("run", "static", "--methods", "good") == 0
    assert setup.main("report", "static", "--include-stale") == 0
    report = setup.work / "static/reports/include_stale"
    assert report.exists()
    payload = setup.read("static")
    payload["problem"]["queries"] = 12
    setup.write("static", payload)
    capsys.readouterr()
    for extra in ((), ("--include-stale",)):
        assert setup.main("report", "static", *extra) == 1
        assert "the problem is not in the cache" in capsys.readouterr().err
    # The inspection of the earlier problem must not stay as this one's.
    assert not report.exists()
    assert (setup.work / "static/results/results.csv").exists()


def test_include_stale_leaves_out_methods_without_selection(setup, capsys):
    assert setup.main("run", "static", "--methods", "good", "never") == 0
    # never stopped before its selection (partial).
    (setup.work / "static/methods/never/selection.json").unlink()
    setup.runner.write_text(setup.runner.read_text() + "\n# Another runner version.\n")
    capsys.readouterr()
    assert setup.main("report", "static", "--include-stale") == 0
    assert "never is stale (runner_sha256 changed) and has no selection, left out" in capsys.readouterr().out
    report = setup.work / "static/reports/include_stale/results"
    assert set(json.loads((report / "selection.json").read_text())["stale_methods"]) == {"good"}
    with (report / "results.csv").open() as f:
        assert {r["method_name"] for r in csv.DictReader(f)} == {"good"}


def test_report_leaves_out_unfinished_runs_and_failed_methods(setup, capsys):
    assert setup.main("run", "static", "--methods", "good") == 0
    results = setup.work / "static/results/results.csv"
    rows = results.read_text()
    # The temporary output of a run stopped before its move into place is not a run.
    runs = setup.work / "static/methods/good/runs"
    leftover = runs / ".ef_50.tmp-1"
    leftover.mkdir()
    (leftover / "summary.json").write_text((runs / "ef_50/summary.json").read_text())
    assert setup.main("report", "static") == 0
    assert results.read_text() == rows and not (leftover / "results.csv").exists()

    # A method whose state cannot be read is a failure; the others are still reported.
    assert setup.main("run", "static", "--methods", "late") == 0
    assert setup.main("run", "drift", "--methods", "good", "late") == 0
    payload = setup.read("drift")
    payload["methods"]["good"]["max"] = 70
    setup.write("drift", payload)
    (setup.work / "drift/results/results.csv").unlink()
    capsys.readouterr()
    assert setup.main("report", "drift") == 1
    assert "report: good: left out" in capsys.readouterr().err
    with (setup.work / "drift/results/results.csv").open() as f:
        assert {r["method_name"] for r in csv.DictReader(f)} == {"late"}


def test_report_replaces_the_figures(setup):
    assert setup.main("run", "static", "--methods", "good") == 0
    figures = setup.work / "static/figures"
    drawn = sorted(p.name for p in figures.iterdir())
    assert "static.pdf" in drawn
    # A figure of an earlier report that this one does not draw disappears.
    (figures / "static_old_method.pdf").write_text("stale")
    assert setup.main("report", "static") == 0
    assert sorted(p.name for p in figures.iterdir()) == drawn
    assert not list((setup.work / "static").glob(".figures*"))
    # Without a method that ended ok, no figure is drawn and none stays.
    path = setup.work / "static/methods/good/selection.json"
    selection = json.loads(path.read_text())
    selection["entries"] = [{**selection["entries"][0], "status": "failed", "error": "boom"}]
    path.write_text(json.dumps(selection))
    assert setup.main("report", "static") == 0
    assert list(figures.iterdir()) == []
    with (setup.work / "static/results/failures.csv").open() as f:
        assert list(csv.DictReader(f)) == [{"method": "good", "run": "production", "status": "failed",
                                            "error": "boom"}]


def test_problem_key_holds_the_problem_files_version(setup, monkeypatch):
    # A problem cached by an older generator or ground truth tool is generated again.
    before = setup.pipeline("static").problem_dir()
    monkeypatch.setattr("bfct_bench.pipeline.PROBLEM_FILES_VERSION", 1)
    assert setup.pipeline("static").problem_dir() != before


def test_drift_figure_lines(setup):
    # One line per method and execution, at the value p chosen in the static experiment.
    assert setup.main("run", "static", "--methods", "good") == 0
    payload = setup.read("drift")
    payload["methods"] = {"good": {**METHODS["good"], "update": [{"execution": "single"}, {"execution": "batch"}]}}
    setup.write("drift", payload)
    assert setup.main("run", "drift") == 0
    with (setup.work / "drift/figures/drift_drift_points.csv").open() as f:
        points = list(csv.DictReader(f))
    assert {(r["execution"], r["value"]) for r in points} == {("single", "50"), ("batch", "50")}
    assert {(r["workload_id"], r["stage"]) for r in points} == {(w, str(s)) for w in (WIDE, NARROW) for s in range(3)}
    assert len(points) == 2 * 2 * 3
    # Panels (workloads) in ascending selectivity; x is the update progress of each stage.
    sels = [float(r["selectivity_target"]) for r in points if r["execution"] == "single" and r["stage"] == "0"]
    assert sels == sorted(sels)
    # Every point has its class in the QPS figure, from the recall target of the static experiment.
    assert {r["point"] for r in points} <= {"filled", "hollow", "hidden"}
    target = setup.pipeline("static").e.tuning["target"]
    assert all(r["point"] == point_class(float(r["recall_tie"]), target) for r in points)
    # An insert of half the base set: 50%, 75%, 100% of N live.
    assert {(r["stage"], float(r["progress"])) for r in points} == {("0", 0.5), ("1", 0.75), ("2", 1.0)}
    # The legend gives the items of one batch operation (B).
    point = {"method_name": "good", "update_params": '{"execution":"batch"}', "execution": "batch",
             "param": "ef", "value": 50, "value_capped": False}
    assert line_label(point, [150, 150]) == "good batch, B=150 (ef=50)"
    assert line_label({**point, "execution": "single", "update_params": '{"execution":"single"}',
                       "value_capped": True}, [150, 151]) == "good single (ef=50, capped)"
    assert line_label(point, [1000, 1001]) == "good batch, B=1,000-1,001 (ef=50)"


def test_update_time_columns():
    # A slot has one column per execution of its series, the single box first.
    def group(series: str, execution: str, stage: int | None = None) -> Group:
        return Group(series=series, method_name=series, update_params="{}", op="insert", execution=execution,
                     stage=stage, values=np.ones(1), clipped=0, batch_sizes=(1,))

    groups = [group("a", "batch", 1), group("a", "single", 2), group("b", "single"), group("c", "batch")]
    assert series_columns(groups) == {"a": [True, False], "b": [True], "c": [False]}
    # The figure over every stage: each slot as wide as its columns (0.4 each), 0.2 between two slots.
    layout = slot_layout([group("a", "batch"), group("a", "single"), group("b", "single"), group("c", "batch")])
    assert layout.order == ["a", "b", "c"]
    assert layout.x == pytest.approx({("a", True): 0.3, ("a", False): 0.7, ("b", True): 1.3, ("c", False): 1.9})
    assert layout.ticks == pytest.approx([0.5, 1.3, 1.9])
    assert layout.width == pytest.approx(2.2)


def test_pipeline_without_remeasure(setup):
    # remeasure: false (the default): the tuning evaluates every query and the
    # production runs measure p_fix alone; the drift experiment measures p alone.
    # edge: wide reaches the target first at max (80) in the tuning and narrow
    # never does, so p_fix is max without the tuning being capped; on all
    # queries wide needs 90 (full_bump).
    methods = {**METHODS, "capped": method({WIDE: 1000, NARROW: 1000}),
               "edge": method({WIDE: 80, NARROW: 1000}, {WIDE: 10})}
    setup.write("static", {"problem": PROBLEM, "tuning": {"step": 10}, "methods": methods})
    setup.write("drift", {"problem": DRIFT, "tuned_on": "static.yaml", "methods": methods})
    assert setup.pipeline("static").e.tuning == {"target": 0.95, "metric": "recall_tie", "queries": None,
                                                 "seed": 0, "step": 10, "remeasure": False}
    assert setup.main("run", "static") == 0
    work = setup.work / "static"
    by_name = {x["method_name"]: x for x in setup.selection("static")["methods"]}
    assert all(x["remeasure"] is False for x in by_name.values())
    assert by_name["good"]["chosen"] == 50 and by_name["good"]["reaches_target"]
    assert by_name["never"]["chosen"] == 20 and by_name["never"]["excluded"] == [NARROW]
    # The fake runner needs more on the full problem than on a subset (full_bump):
    # p_fix misses there, as a non-deterministic runner would. It is used
    # anyway, recorded as missing the target, and no larger value is run.
    assert by_name["late"]["p_fix"] == 50 and by_name["late"]["chosen"] == 50
    assert not by_name["late"]["reaches_target"] and by_name["late"]["excluded_full"] == []
    assert by_name["lost"]["chosen"] == 30 and not by_name["lost"]["reaches_target"]
    assert "late: warning: ef = 50 misses 0.95" in (work / "run.log").read_text()
    # Every workload misses the target at max in the tuning: max is measured
    # and judged by the same rule as with remeasure.
    assert by_name["capped"]["tuning_capped"] and by_name["capped"]["chosen"] == 80
    assert not by_name["capped"]["reaches_target"]
    assert by_name["capped"]["excluded_full"] == sorted([WIDE, NARROW])
    # p_fix is max but the tuning was not capped: the miss is reported as not
    # deterministic, like late, and wide, which reached the target in the
    # tuning, is not excluded.
    assert not by_name["edge"]["tuning_capped"] and by_name["edge"]["p_fix"] == 80
    assert by_name["edge"]["chosen"] == 80 and not by_name["edge"]["reaches_target"]
    assert by_name["edge"]["excluded"] == [NARROW] and by_name["edge"]["excluded_full"] == []
    assert "edge: warning: ef = 80 misses 0.95" in (work / "run.log").read_text()
    # One full run per method, at p_fix.
    assert [c["ef"] for c in setup.calls() if not c["subset"]] == [[50], [50], [20], [30], [80], [80]]
    # The tuning evaluated every query (30 query rows): its subsets keep them all.
    tuning = json.loads((work / "methods/good/tuning/tuning.json").read_text())
    assert tuning["queries"] is None and tuning["production_values"] == [50]
    assert tuning["remeasure"] is False
    subset = Problem(work / f"methods/good/tuning/subsets/workloads/{NARROW}")
    source = Problem(Path(json.loads((work / "problem.json").read_text())["path"]))
    checkpoint = subset.search_ops[0]["checkpoint"]
    assert np.array_equal(subset.query_rows(checkpoint), source.query_rows(checkpoint))

    assert setup.main("run", "drift") == 0
    drift = {x["method_name"]: x for x in setup.selection("drift")["methods"]}
    assert {m: x["values"] for m, x in drift.items()} == {"good": [50], "late": [50], "never": [20], "lost": [30],
                                                          "capped": [80], "edge": [80]}
    assert all(x["remeasure"] is False for x in drift.values())
    assert drift["late"]["p_capped"] and not drift["good"]["p_capped"]
    # The drift figure draws p.
    with (setup.work / "drift/figures/drift_drift_points.csv").open() as f:
        assert {(r["method_name"], r["value"], r["value_capped"]) for r in csv.DictReader(f)} == {
            ("good", "50", "False"), ("late", "50", "False"), ("never", "20", "False"), ("lost", "30", "False"),
            ("capped", "80", "False"), ("edge", "80", "False")}

    # Changing remeasure makes the static methods stale, and their drift methods with them.
    setup.write("static", {"problem": PROBLEM, "tuning": {"step": 10, "remeasure": True, "queries": 10},
                           "methods": methods})
    assert {m: state for m, (state, _) in setup.status("static").items()} == dict.fromkeys(methods, "stale")
    assert {m: state for m, (state, _) in setup.status("drift").items()} == dict.fromkeys(methods, "stale")


def test_drift_value():
    # The smallest measured value reaching the target at stage 0 on every workload not excluded.
    def row(value: int, workload: str, recall: float, stage: int = 0) -> dict:
        return {"search_params": json.dumps({"ef": value}), "workload_id": workload, "stage": str(stage),
                "recall_tie": str(recall)}

    entry = {"param": "ef", "remeasure": True, "p": 50, "excluded": []}
    rows = [row(50, "w1", 0.96), row(50, "w2", 0.94), row(60, "w1", 0.97), row(60, "w2", 0.95),
            row(80, "w1", 0.99), row(80, "w2", 0.99),
            # A later stage does not raise the value.
            row(60, "w2", 0.90, stage=1)]
    assert drift_value(entry, rows, 0.95) == (60, False)
    # p when it reaches the target; an excluded workload is not judged.
    assert drift_value(entry, rows, 0.94) == (50, False)
    assert drift_value({**entry, "excluded": ["w2"]}, rows, 0.95) == (50, False)
    # The largest measured value when none reaches it; p without a target.
    assert drift_value(entry, rows, 0.999) == (80, True)
    assert drift_value(entry, rows, None) == (50, False)
    # A value not measured on every workload at stage 0 cannot be judged: refused.
    with pytest.raises(ValueError, match="not measured on the same workloads"):
        drift_value({**entry, "method_name": "m"}, rows + [row(40, "w1", 0.99)], 0.95)
    # Without remeasure, p alone was measured: p, never a fallback, even when it misses at stage 0.
    alone = {**entry, "remeasure": False}
    assert drift_value(alone, [r for r in rows if r["search_params"] == json.dumps({"ef": 50})], 0.95) == (50, False)


def test_drift_layout():
    # Panels in ascending selectivity whatever the order of the points; single before batch.
    def point(method: str, execution: str, workload: str, selectivity: float, progress: float,
              update: dict | None = None) -> dict:
        return {"method_name": method, "execution": execution, "workload_id": workload,
                "selectivity_target": selectivity, "progress": progress,
                "update_params": json.dumps(update or {"execution": execution})}

    points = [point("BFCT", "batch", "w10", 0.1, 0.5), point("BFCT", "single", "w01", 0.01, 1.0),
              point("BFCT", "single", "w001", 0.001, 0.5)]
    layout = drift_layout(points)
    assert layout.workloads == ["w001", "w01", "w10"]
    assert [layout.execution[s] for s in layout.series] == ["single", "batch"]
    assert layout.with_single == {"BFCT"} and layout.xs == [0.5, 1.0]
    # Two settings of one method with the same execution would be drawn alike: refused.
    alike = points + [point("BFCT", "batch", "w10", 0.1, 0.5, {"execution": "batch", "threads": 8})]
    with pytest.raises(ValueError, match="same execution 'batch'"):
        drift_layout(alike)


def test_drift_series_style():
    # Batch is shaded, with smaller markers, and above single only when the method also has a single line.
    st = {"color": "#2a7ae2", "marker": "o", "linewidth": 2.0, "markersize": 10.0, "zorder": 3, "order": 0}
    assert series_style(st, "single", True) == (st, "#2a7ae2", 0.0)
    assert series_style(st, "batch", False) == (st, "#2a7ae2", 0.0)
    batch, color, zshift = series_style(st, "batch", True)
    assert color == shade("#2a7ae2", BATCH_SHADE) and zshift > 0
    assert batch["markersize"] < st["markersize"] and batch["linewidth"] == st["linewidth"]


def test_line_pieces_linear_x():
    # On a linear x-axis the midpoint is the arithmetic mean of x (a log y-axis keeps the geometric mean).
    pieces = line_pieces([0.5, 0.6], [1.0, 4.0], ["filled", "hollow"], xlog=False)
    assert pieces[0][1][-1] == pytest.approx((0.55, 2.0))
    # On a linear y-axis too (the recall figure of drift): the midpoint of 1.0 and 0.0 is 0.5, not 0.0.
    pieces = line_pieces([0.5, 0.6], [1.0, 0.0], ["filled", "hollow"], xlog=False, ylog=False)
    assert pieces[0][1][-1] == pytest.approx((0.55, 0.5))


def test_drift_progress():
    # insert and delete: live IDs over N (50%..100%, 100%..50%); update_attr: change_ratio (0%..100%).
    assert progress("insert", 0.1, 600_000, 1_000_000) == pytest.approx(0.6)
    assert progress("delete", 0.1, 900_000, 1_000_000) == pytest.approx(0.9)
    assert progress("update_attr", 0.3, 1_000_000, 1_000_000) == pytest.approx(0.3)
    with pytest.raises(ValueError):
        progress("build", 0.0, 1, 1)


def test_drift_experiments_search_a_fixed_query_set():
    # Every stage of the drift experiments searches the same queries (no chunked
    # query mode). SIFT1M runs both executions only when their update
    # algorithms or insertion orders differ, and ACORN inserts with batch only.
    root = Path(__file__).resolve().parents[1] / "experiments"
    dual_execution_runners = {
        "insert": set(),
        "delete": {"ema"},
        "update_attr": {"bfct", "ema"},
    }
    # SIFT1M (operation, runner) pairs that run with batch only.
    batch_only = {("insert", "acorn")}
    paths = sorted(root.glob("*_drift_*.yaml"))
    assert paths
    for path in paths:
        e = load_experiment(path)
        assert e.problem["dynamic"]["query_mode"] == "full", path.name
        assert e.problem["queries"] == (2000 if path.name.startswith("sift1m") else None), path.name
        for name, m in e.methods.items():
            expected = [{"execution": "single"}]
            operation = e.problem["dynamic"]["operation"]
            if not path.name.startswith("sift1m") or m["runner"] in dual_execution_runners[operation]:
                expected.append({"execution": "batch"})
            elif (operation, m["runner"]) in batch_only:
                expected = [{"execution": "batch"}]
            assert m["update"] == expected, (path.name, name)


def test_experiment_checks(setup):
    def bad(payload: dict, match: str) -> None:
        with pytest.raises(FormatError, match=match):
            load_experiment(setup.write("bad", payload))

    bad({"problem": {**PROBLEM, "name": "x"}, "methods": METHODS}, "without a name")
    bad({"problem": PROBLEM, "methods": {"m": {**METHODS["good"], "min": 0}}}, "min and max")
    bad({"problem": PROBLEM, "methods": {"m": {**METHODS["good"], "update": {}}}}, "unknown")
    bad({"problem": PROBLEM, "methods": {"a/b": METHODS["good"]}}, "method name")
    bad({"problem": PROBLEM, "methods": METHODS, "timeout": {"build_hours": 0}}, "positive")
    bad({"problem": PROBLEM, "methods": METHODS, "timeout": 5}, "timeout must be a mapping")
    bad({"problem": PROBLEM, "methods": METHODS, "tuning": ["target", 0.9]}, "tuning must be a mapping")
    # Without remeasure the tuning evaluates every query: no subset can be given.
    bad({"problem": PROBLEM, "methods": METHODS, "tuning": {"queries": 10}}, "only with remeasure: true")
    bad({"problem": PROBLEM, "methods": METHODS, "tuning": {"remeasure": False, "seed": 1}}, "only with remeasure")
    bad({"problem": PROBLEM, "methods": METHODS, "tuning": {"remeasure": "no"}}, "remeasure must be true or false")
    bad({"problem": PROBLEM, "methods": METHODS, "tuning": {"remeasure": True, "queries": 0}}, "integer >= 1")
    # An explicit null is not read as the default of 1000, and true is not an integer.
    bad({"problem": PROBLEM, "methods": METHODS, "tuning": {"remeasure": True, "queries": None}}, "tuning.queries")
    bad({"problem": PROBLEM, "methods": METHODS, "tuning": {"remeasure": True, "queries": True}}, "tuning.queries")
    bad({"problem": PROBLEM, "methods": METHODS, "tuning": {"step": True}}, "tuning.step")
    for seed in (-1, 1.5, True):
        bad({"problem": PROBLEM, "methods": METHODS, "tuning": {"remeasure": True, "queries": 10, "seed": seed}},
            "tuning.seed must be an integer >= 0")
    bad({"problem": PROBLEM, "methods": METHODS, "tuning": {"step": 0}}, "tuning.step")
    bad({"problem": PROBLEM, "methods": METHODS, "tuned_on": "static.yaml"}, "tuned_on is for dynamic")
    bad({"problem": DRIFT, "methods": METHODS}, "needs tuned_on")
    bad({"problem": DRIFT, "methods": METHODS, "tuned_on": "nowhere.yaml"}, "not found")
    bad({"problem": DRIFT, "methods": METHODS, "tuned_on": "static.yaml", "tuning": {}}, "static experiments only")
    bad({"problem": UPDATE_ONLY, "methods": {"m": METHODS["good"]}}, "unknown")
    drift = {"problem": DRIFT, "methods": METHODS, "tuned_on": "static.yaml"}
    bad({**drift, "plot": {"skip_update_time": ["nobody"]}}, "unknown methods")
    bad({**drift, "plot": {"skip_update_time": "good"}}, "list of method names")
    bad({**drift, "plot": {"skip_drift": ["good"]}}, "unknown")
    bad({"problem": PROBLEM, "methods": METHODS, "plot": {"skip_update_time": ["good"]}}, "dynamic experiments only")
    assert load_experiment(setup.write("skip", {**drift, "plot": {"skip_update_time": ["good"]}})).skip_update_time \
        == ("good",)
    e = load_experiment(setup.experiments / "drift.yaml")
    assert e.name == "drift" and e.methods["good"]["update"] == [{"execution": "single"}]
    assert e.timeout == {"build_hours": 10.0, "update_hours": 2.0}
    assert e.work_dir(setup.work) == setup.work / "drift"
    # The output directory is set by paths.yaml alone (the studies give a copy of it).
    bad({"problem": PROBLEM, "methods": METHODS, "work_subdir": "ablation/study"}, "unknown")


def test_work_directory_must_not_overlap_the_cache(setup, capsys):
    setup.write("cache", setup.read("static"))
    write_yaml(setup.paths, {**yaml.safe_load(setup.paths.read_text()), "cache": "work/cache"})
    assert setup.main("status", "cache") == 1
    assert "overlaps the cache" in capsys.readouterr().err
    # A work directory inside the cache.
    write_yaml(setup.paths, {**yaml.safe_load(setup.paths.read_text()), "work": "work/cache/inner"})
    assert setup.main("status", "static") == 1
    assert "overlaps the cache" in capsys.readouterr().err


def test_point_classes_and_segments():
    assert [point_class(r, 0.95) for r in (0.95, 0.94, 0.9, 0.89)] == ["filled", "hollow", "hollow", "hidden"]
    # Each half of a segment takes the style of the point it touches; no segment touches a hidden point.
    assert segments(["filled", "filled", "hollow", "hidden", "filled", "hollow", "hollow"]) == [
        (0, "solid", "solid"), (1, "solid", "dotted"), (4, "solid", "dotted"), (5, "dotted", "dotted")]
    assert log_midpoint(0.1, 0.001) == pytest.approx(0.01)
    assert [percent_label(v) for v in (0.5, 0.1, 0.01, 0.001, 0.0001, 0.25, 1.0, 0.3)] == [
        "50%", "10%", "1%", "0.1%", "0.01%", "25%", "100%", "30%"]
    # Halves of one style are joined into one path across points and midpoints.
    pieces = line_pieces([1.0, 4.0, 16.0], [1.0, 1.0, 1.0], ["filled", "filled", "hollow"])
    assert pieces == [("solid", [(1.0, 1.0), (2.0, 1.0), (4.0, 1.0), (8.0, 1.0)]),
                      ("dotted", [(8.0, 1.0), (16.0, 1.0)])]
    assert shade("#2a78d6", 1.0) == "#2a78d6" and shade("#2a78d6", 0.0) == "#ffffff"


def test_method_styles_do_not_depend_on_the_other_methods():
    # Known and unknown names keep their color and marker whatever shares the figure.
    for name in ("Curator", "my_method"):
        alone, mixed = method_style(name, [name]), method_style(name, ["BFCT", "zzz", name, "aaa"])
        assert (alone["color"], alone["marker"]) == (mixed["color"], mixed["marker"])
    assert method_style("my_method", ["my_method"])["color"] != method_style("BFCT", ["BFCT"])["color"]


def test_oracle_series(tmp_path):
    def point(method, sel, qps, search_only, cls="filled"):
        return {"method_name": method, "selectivity_target": sel, "qps": qps, "search_only_qps": search_only,
                "point": cls}

    points = [point("BFCT", 0.5, 100.0, 100.0), point("BFCT", 0.1, 200.0, 200.0),
              point("Curator", 0.5, 10.0, 30.0), point("Curator", 0.1, 20.0, 40.0, "hollow"),
              point("ACORN", 0.5, 5.0, 5.0), point("ACORN", 0.1, 4.0, 9.0, "hidden")]
    # Only a drawn point whose search-only QPS differs makes an Oracle series.
    assert oracle_methods(points) == ["Curator"]
    selection = {"target": 0.95, "methods": [
        {"method_name": m, "param": "ef", "chosen": 10, "reaches_target": True} for m in ("BFCT", "Curator", "ACORN")]}
    for oracle in (True, False):
        pdf = draw(points, selection, "qps", "QPS", tmp_path / f"oracle_{oracle}", "t", oracle=oracle)
        assert pdf.stat().st_size > 0


def test_cost_figure_helpers(tmp_path):
    # Bar limits: the powers of ten around the bars, at least 0.1 decade from both ends.
    assert bar_limits([1.0, 50.0]) == (0.1, 100.0)
    assert bar_limits([2.0, 9.9]) == (1.0, 100.0)
    # The keys of an update setting other than execution name the series.
    assert series_label("BFCT", '{"execution":"batch"}') == "BFCT"
    assert series_label("BFCT", '{"condition_index":"after_update","execution":"single"}') == \
        'BFCT (condition_index="after_update")'
    # A method without a positive value is left out of that bar figure, with a warning.
    rows = [{"method_name": "BFCT", "build_time_sec": "1.5"}, {"method_name": "exact", "build_time_sec": "0"}]
    with pytest.warns(UserWarning, match="exact has no positive build_time_sec"):
        assert draw_bars(rows, "build_time_sec", 1.0, "s", tmp_path / "bars", "t").stat().st_size > 0
    # Samples that are not positive are raised to the timer floor and counted.
    sample = {"method_name": "m", "update_params": '{"execution":"single"}', "op": "insert", "op_id": "a",
              "count": "4", "execution": "single", "stage": "1"}
    groups = update_groups([{**sample, "seconds": s} for s in ("0", "-1", "0.5")], by_stage=False)
    assert groups[0].clipped == 2 and groups[0].values.min() == TIMER_FLOOR_SEC
