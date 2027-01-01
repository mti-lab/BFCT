"""Tests of the studies (studies/README.md): their experiments and figure scripts, on small inputs written here.

A study's script is not part of the bfct_bench package, so it is loaded from
its file. The inputs have the columns that the pipeline writes, so these tests
do not run the pipeline.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType

import pytest

from bfct_bench.bfct_params import flat_build, flat_search
from bfct_bench.config import load_experiment
from bfct_bench.search_param import with_param

PROJECT = Path(__file__).resolve().parents[1]
STUDIES = PROJECT / "studies"
SELECTIVITIES = (0.001, 0.1)
TARGET = 0.95



def flat_methods(experiment) -> dict[str, dict]:
    """The methods of ``experiment`` with BFCT's parameters in the flat view the study scripts read (bfct_params)."""
    out = {}
    for name, m in experiment.methods.items():
        m = dict(m)
        if isinstance(m.get("build"), dict):
            m["build"] = flat_build(m["build"])
        if isinstance(m.get("search"), dict):
            m["search"] = flat_search(m["search"])
        out[name] = m
    return out


def load_script(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"study_{path.parent.name}_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BUILD = {"K": 16, "max_leaf_size": 1024}
SEARCH = {"beam_width": 32}


stopping_rule = load_script(STUDIES / "stopping_rule" / "plot.py")

# The search parameters of the four rules of the study, and the parameter each tunes.
RULE_SEARCH = {
    "ef-search": ({**SEARCH, "experimental": {"stopping": "ef_search"}}, "experimental.ef_search"),
    "patience": ({**SEARCH, "rerank_k": 20, "stop_gamma": 0, "patience_row_ref": 0}, "patience"),
    "stop-gamma": ({**SEARCH, "rerank_k": 20, "stop_gamma": 1.75, "patience_row_ref": 0}, "patience"),
    "row-weight": ({**SEARCH, "rerank_k": 20, "stop_gamma": 1.75, "patience_row_ref": 16,
                    "patience_row_exp": 0.3}, "patience"),
}


def write_rule_experiment(directory: Path, methods: dict[str, tuple[dict, str]] | None = None,
                          builds: dict[str, dict] | None = None,
                          resolved: dict[str, dict] | None = None, dataset: str = "sift1m") -> Path:
    """An experiment directory of stopping_rule: one method per rule, two values each, the larger chosen.

    Each run has a summary.json, whose resolved_params hold the search
    parameters of ``resolved`` (method -> search), or else those the method writes.

    Method i has the QPS 100 * (i + 1) + value and data_dists_count 1000 // (i + 1)
    per query; the first rule misses the target at the lowest selectivity. Each
    method has a tuning.json with p_fix 80 and p_star 80 and 40 (the second
    workload unreachable for the first method), which plot.py does not read.
    """

    methods = methods or RULE_SEARCH
    results = directory / "results"
    results.mkdir(parents=True)
    (directory / "experiment.yaml").write_text(json.dumps({"problem": {"dataset": {"name": dataset, "metric": "l2"}}}))
    rows, entries = [], []
    for i, (name, (search, param)) in enumerate(methods.items()):
        build = (builds or {}).get(name, BUILD)
        for value in (40, 80):
            run = directory / "methods" / name / "runs" / f"{param}_{value}"
            run.mkdir(parents=True)
            ran = (resolved or {}).get(name) or flat_search(with_param(search, param, value))
            (run / "summary.json").write_text(json.dumps({
                "index_stats": {"rotation_bytes": 0}, "resolved_params": {"build": build, "search": [ran]}}))
            for j, sel in enumerate(SELECTIVITIES):
                recall = 0.92 if (i == 0 and j == 0) else 0.97
                checkpoint = f"s00_w{j}"
                rows.append({"problem": "p", "method_name": name, "runner": "bfct", "status": "ok",
                             "build_params": json.dumps(build, sort_keys=True),
                             "search_params": json.dumps(with_param(search, param, value), sort_keys=True),
                             "checkpoint_id": checkpoint, "workload_id": f"w{j}", "selectivity_target": sel,
                             "selectivity_realized": sel, "recall": recall, "recall_tie": recall,
                             "qps": 100.0 * (i + 1) + value, "search_only_qps": 1.0, "build_time_sec": 3.0,
                             "index_size_bytes": 1000, "search_rss_bytes": 5000, "live_count": 1000})
                stats = directory / "methods" / name / "runs" / f"{param}_{value}" / "search" / checkpoint / "0"
                stats.mkdir(parents=True)
                counters = dict.fromkeys(stopping_rule.COUNTERS, 10)
                counters["data_dists_count"] = 10 * (1000 // (i + 1))
                (stats / "stats.json").write_text(json.dumps({"searched_queries": 10, "sum": counters}))
        tuning = directory / "methods" / name / "tuning"
        tuning.mkdir(parents=True)
        workloads = [{"workload_id": "w0", "p_star": 80}, {"workload_id": "w1", "p_star": None if i == 0 else 40}]
        (tuning / "tuning.json").write_text(json.dumps({"status": "ok", "p_fix": 80, "workloads": workloads}))
        entries.append({"method_name": name, "param": param, "status": "ok", "chosen": 80,
                        "reaches_target": True, "tuning_capped": False, "excluded": []})
    with (results / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (results / "selection.json").write_text(json.dumps({"target": TARGET, "metric": "recall_tie",
                                                        "methods": entries}))
    return directory


def test_stopping_rule_points_and_figure(tmp_path: Path) -> None:
    pdfs = stopping_rule.plot_stopping_rule([write_rule_experiment(tmp_path / "e")], tmp_path / "out", "sr")
    assert [p.name for p in pdfs] == ["sr.pdf", "sr_leaf_dists.pdf"]
    assert all(p.is_file() and p.with_suffix(".png").is_file() for p in pdfs)
    with (tmp_path / "out" / "sr_points.csv").open(newline="", encoding="utf-8") as f:
        points = list(csv.DictReader(f))
    assert list(points[0]) == stopping_rule.COLUMNS
    assert {(p["dataset"], p["metric"]) for p in points} == {("sift1m", "l2")}
    # Sorted by rule, in the order the parts are added, then selectivity.
    assert [(p["rule"], float(p["selectivity_target"])) for p in points] == [
        (r, s) for r in stopping_rule.RULES for s in SELECTIVITIES]
    assert [p["param"] for p in points[::2]] == ["experimental.ef_search", "patience", "patience", "patience"]
    assert {p["value"] for p in points} == {"80"}
    assert [float(p["qps"]) for p in points[::2]] == [180.0, 280.0, 380.0, 480.0]
    assert [p["point"] for p in points[:2]] == ["hollow", "filled"]
    assert [p["stop_gamma"] for p in points[::2]] == ["", "0", "1.75", "1.75"]
    # Ratios against the previous rule of the same selectivity; empty for the first rule.
    assert [p["qps_ratio"] for p in points[::2]] == ["", str(280 / 180), str(380 / 280), str(480 / 380)]
    assert float(points[2]["data_dists_ratio"]) == pytest.approx(500 / 1000)
    assert float(points[0]["data_dists_count_per_query"]) == 1000.0
    # The tuned value; p_star is not written (an upper bound for a workload settled by a check).
    assert {p["p_fix"] for p in points} == {"80"}
    assert "p_star" not in points[0]


def test_stopping_rule_refuses_other_differences(tmp_path: Path) -> None:
    methods = dict(RULE_SEARCH)
    methods["patience"] = ({**RULE_SEARCH["patience"][0], "rerank_k": 40}, "patience")
    with pytest.raises(ValueError, match="differ in more than the stopping rule"):
        stopping_rule.load_points(write_rule_experiment(tmp_path / "e", methods))
    with pytest.raises(ValueError, match="differ in more than the stopping rule"):
        stopping_rule.load_points(write_rule_experiment(tmp_path / "f", builds={"patience": {**BUILD, "K": 8}}))
    methods = dict(RULE_SEARCH)
    methods["patience"] = ({**RULE_SEARCH["patience"][0], "beam_width": 8}, "patience")
    with pytest.raises(ValueError, match="differ in more than the stopping rule"):
        stopping_rule.load_points(write_rule_experiment(tmp_path / "g", methods))


def test_stopping_rule_reads_the_defaults_the_runs_resolved(tmp_path: Path) -> None:
    """A missing stop_gamma or patience_row_ref is BFCT's default (1.75, 16), and
    stop_gamma may be auto: the rules are read from summary.json's resolved_params."""
    common = {"beam_width": 32, "exact_leaf_scan": False, "partial_reject": False, "rerank_k": 20}
    patience = {**common, "stopping": "patience", "patience_row_exp": 0.3}
    methods = {
        "ef-search": ({**SEARCH, "experimental": {"stopping": "ef_search"}}, "experimental.ef_search"),
        "patience": ({**SEARCH, "rerank_k": 20, "stop_gamma": 0, "patience_row_ref": 0}, "patience"),
        "stop-gamma": ({**SEARCH, "rerank_k": 20, "stop_gamma": "auto", "patience_row_ref": 0}, "patience"),
        # The defaults alone: the whole rule.
        "row-weight": ({**SEARCH, "rerank_k": 20}, "patience"),
    }
    resolved = {
        "ef-search": {**common, "stopping": "ef_search", "ef_search": 80},
        "patience": {**patience, "patience": 80, "stop_gamma": 0.0, "patience_row_ref": 0.0},
        "stop-gamma": {**patience, "patience": 80, "stop_gamma": 1.75, "patience_row_ref": 0.0},
        "row-weight": {**patience, "patience": 80, "stop_gamma": 1.75, "patience_row_ref": 16.0},
    }
    del resolved["ef-search"]["rerank_k"]
    _, points = stopping_rule.load_points(write_rule_experiment(tmp_path / "e", methods, resolved=resolved))
    assert [(p["rule"], p["stop_gamma"], p["patience_row_ref"]) for p in points[::2]] == [
        ("ef_search", "", ""), ("patience", 0.0, 0.0), ("stop_gamma", 1.75, 0.0), ("row_weight", 1.75, 16.0)]
    # A run without resolved_params cannot be read.
    summary = tmp_path / "e" / "methods" / "patience" / "runs" / "patience_40" / "summary.json"
    summary.write_text(json.dumps({"index_stats": {"rotation_bytes": 0}}))
    with pytest.raises(ValueError, match="no resolved_params"):
        stopping_rule.load_points(tmp_path / "e")


def test_stopping_rule_refuses_missing_or_doubled_rule(tmp_path: Path) -> None:
    methods = {k: v for k, v in RULE_SEARCH.items() if k != "stop-gamma"}
    with pytest.raises(ValueError, match="rule stop_gamma, got 0"):
        stopping_rule.load_points(write_rule_experiment(tmp_path / "e", methods))
    methods = {**RULE_SEARCH, "patience-2": RULE_SEARCH["patience"]}
    with pytest.raises(ValueError, match="rule patience, got 2"):
        stopping_rule.load_points(write_rule_experiment(tmp_path / "f", methods))


def test_stopping_rule_refuses_other_rules() -> None:
    with pytest.raises(ValueError, match="ef_search is tuned with patience"):
        stopping_rule.rule_of({"stopping": "ef_search", "stop_gamma": 1.75}, "experimental.ef_search")
    with pytest.raises(ValueError, match="ef_search is tuned without stopping: ef_search"):
        stopping_rule.rule_of({}, "experimental.ef_search")
    with pytest.raises(ValueError, match="patience is tuned with stopping: ef_search"):
        stopping_rule.rule_of({"stopping": "ef_search"}, "patience")
    with pytest.raises(ValueError, match="without stop_gamma"):
        stopping_rule.rule_of({"patience_row_ref": 16}, "patience")
    with pytest.raises(ValueError, match="neither ef_search nor patience"):
        stopping_rule.rule_of({}, "beam_width")


@pytest.mark.parametrize("dataset", ["sift1m", "sift10m"])
def test_stopping_rule_experiment_matches_static_range(dataset: str) -> None:
    """Each study uses its static range problem and BFCT, with the stopping rule taken apart."""

    study = load_experiment(STUDIES / "stopping_rule" / f"{dataset}_stopping_rule.yaml")
    base = load_experiment(PROJECT / "experiments" / f"{dataset}_static_range.yaml")
    assert study.problem_source == base.problem_source
    assert study.tuning == base.tuning
    bfct = flat_methods(base)["BFCT"]
    assert study.methods == load_experiment(STUDIES / "stopping_rule" / "sift1m_stopping_rule.yaml").methods
    rules = []
    for m in flat_methods(study).values():
        assert m["build"] == bfct["build"] and m["runner"] == bfct["runner"]
        assert (m["min"], m["max"]) == (bfct["min"], bfct["max"])
        rule = stopping_rule.rule_of(m["search"], m["param"])
        # The original rule takes no rerank_k; the patience rules have BFCT's.
        ignored = (*stopping_rule.RULE_KEYS, *((stopping_rule.RERANK_KEY,) if rule == "ef_search" else ()))
        assert {k: v for k, v in m["search"].items() if k not in ignored} == {
            k: v for k, v in bfct["search"].items() if k not in ignored}
        rules.append(rule)
    assert rules == list(stopping_rule.RULES)
    # The last rule is the experiment's BFCT itself.
    assert flat_methods(study)["row-weight"]["search"] == bfct["search"]
    assert flat_methods(study)["row-weight"]["param"] == bfct["param"]


def test_stopping_rule_two_panels(tmp_path: Path, monkeypatch) -> None:
    """Both datasets have labeled panels and distinct CSV rows; ratios stay within each experiment."""

    directories = [write_rule_experiment(tmp_path / d, dataset=d) for d in ("sift1m", "sift10m")]
    results = directories[1] / "results" / "results.csv"
    with results.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["qps"] = str(float(row["qps"]) * 2)
    with results.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    frames = []
    finish = stopping_rule.finish

    def capture(fig, *args, **kwargs):
        frames.append(([ax.get_title() for ax in fig.axes], fig.get_size_inches()[0],
                       [[list(line.get_ydata()) for line in ax.lines] for ax in fig.axes]))
        return finish(fig, *args, **kwargs)

    monkeypatch.setattr(stopping_rule, "finish", capture)
    assert stopping_rule.main(["--dir", *map(str, directories), "--out", str(tmp_path / "out")]) == 0
    assert len(frames) == 2
    assert all(titles == ["SIFT1M (L2)", "SIFT10M (L2)"] and width == 7.0 for titles, width, _ in frames)
    assert [{y for line in panel for y in line} for panel in frames[0][2]] == [
        {180.0, 280.0, 380.0, 480.0}, {360.0, 560.0, 760.0, 960.0}]
    with (tmp_path / "out" / "stopping_rule_points.csv").open(newline="", encoding="utf-8") as f:
        points = list(csv.DictReader(f))
    assert [p["dataset"] for p in points] == ["sift1m"] * 8 + ["sift10m"] * 8
    assert [p["qps_ratio"] for p in points[:8]] == [p["qps_ratio"] for p in points[8:]]


def test_stopping_rule_refuses_incomparable_panels(tmp_path: Path) -> None:
    directories = [write_rule_experiment(tmp_path / d, dataset=d) for d in ("sift1m", "sift10m")]
    with pytest.raises(ValueError, match="same dataset and metric"):
        stopping_rule.load_experiments([directories[0], directories[0]])
    selection_path = directories[1] / "results" / "selection.json"
    selection = json.loads(selection_path.read_text())
    selection["target"] = 0.99
    selection_path.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="tuning target differs"):
        stopping_rule.load_experiments(directories)


leaf_scan = load_script(STUDIES / "leaf_scan" / "plot.py")

# The build and search parameters of the four leaf scans of the study.
SCAN_SEARCH = {**SEARCH, "rerank_k": 20}
SCAN_PARTIAL = {**SCAN_SEARCH, "partial_reject": True, "partial_z": 2}
LEAF_SCANS = {
    "float32": ({**BUILD, "leaf_codec": "none"}, SEARCH),
    "sq8": ({**BUILD, "leaf_codec": "sq8", "rotation": "none", "partial_dims": 0}, SCAN_SEARCH),
    "partial-reject": ({**BUILD, "leaf_codec": "sq8", "rotation": "none", "partial_dims": 64}, SCAN_PARTIAL),
    "rotation": ({**BUILD, "leaf_codec": "sq8", "rotation": "auto", "partial_dims": 64}, SCAN_PARTIAL),
}


def write_scan_experiment(directory: Path, dataset: str = "sift1m", metric: str = "l2",
                          methods: dict[str, tuple[dict, dict]] | None = None, target: float = TARGET,
                          resolved: dict[str, tuple[dict, dict]] | None = None) -> Path:
    """An experiment directory of leaf_scan: one method per leaf scan, two patience values each, the larger chosen.

    Method i has the QPS 100 * (i + 1) + patience; the first misses the target
    at the lowest selectivity. The runs rotate and reject as the runner
    resolves the parameters for the dataset's dimension (leaf_scan.resolve_scan):
    a rotated index has rotation_bytes in its summary.json, and the rejecting
    scans have full_dists_count 250 per query of their data_dists_count 1000.
    Each run's resolved_params hold the build and search parameters of
    ``resolved`` (method -> build and search), or else those the method writes.
    """

    methods = methods or LEAF_SCANS
    results = directory / "results"
    results.mkdir(parents=True)
    (directory / "experiment.yaml").write_text(
        f"problem:\n  dataset: {{name: {dataset}, metric: {metric}}}\n", encoding="utf-8")
    rows, entries = [], []
    for i, (name, (build, search)) in enumerate(methods.items()):
        ran = (resolved or {}).get(name) or (build, search)
        scan = leaf_scan.resolve_scan(*ran, leaf_scan.DIMS[dataset])
        for patience in (40, 80):
            run = directory / "methods" / name / "runs" / f"patience_{patience}"
            run.mkdir(parents=True)
            rotation_bytes = 17 if scan["rotation"] != "none" else 0
            (run / "summary.json").write_text(json.dumps({
                "index_stats": {"rotation_bytes": rotation_bytes},
                "resolved_params": {"build": ran[0], "search": [{**ran[1], "patience": patience}]}}))
            for j, sel in enumerate(SELECTIVITIES):
                recall = 0.92 if (i == 0 and j == 0) else 0.97
                checkpoint = f"s00_w{j}"
                rows.append({"problem": "p", "method_name": name, "runner": "bfct", "status": "ok",
                             "build_params": json.dumps(build, sort_keys=True),
                             "search_params": json.dumps({**search, "patience": patience}, sort_keys=True),
                             "checkpoint_id": checkpoint, "workload_id": f"w{j}", "selectivity_target": sel,
                             "selectivity_realized": sel, "recall": recall, "recall_tie": recall,
                             "qps": 100.0 * (i + 1) + patience, "search_only_qps": 1.0, "build_time_sec": 3.0,
                             "index_size_bytes": 1000, "search_rss_bytes": 5000, "live_count": 1000})
                stats = directory / "methods" / name / "runs" / f"patience_{patience}" / "search" / checkpoint / "0"
                stats.mkdir(parents=True)
                counters = {c: 10 for c in leaf_scan.COUNTERS if c != "full_dists_count"}
                counters["data_dists_count"] = 10_000
                if scan["rejects"]:
                    counters["full_dists_count"] = 2_500
                (stats / "stats.json").write_text(json.dumps({"searched_queries": 10, "sum": counters}))
        entries.append({"method_name": name, "param": "patience", "status": "ok", "chosen": 80,
                        "reaches_target": True, "tuning_capped": False, "excluded": []})
    with (results / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (results / "selection.json").write_text(json.dumps({"target": target, "metric": "recall_tie",
                                                        "methods": entries}))
    return directory


def test_leaf_scan_points_and_figures(tmp_path: Path) -> None:
    dirs = [write_scan_experiment(tmp_path / "a"), write_scan_experiment(tmp_path / "b", "youtube_rgb1m", "l2"),
            write_scan_experiment(tmp_path / "c", "youtube_rgb1m", "ip")]
    pdfs = leaf_scan.plot_leaf_scan(dirs, tmp_path / "out", "ls")
    assert [p.name for p in pdfs] == ["ls.pdf", "ls_speedup.pdf"]
    assert all(p.is_file() and p.with_suffix(".png").is_file() for p in pdfs)
    with (tmp_path / "out" / "ls_points.csv").open(newline="", encoding="utf-8") as f:
        points = list(csv.DictReader(f))
    assert list(points[0]) == leaf_scan.COLUMNS
    # The experiments in the order given, each sorted by variant, in the order the parts are added, then selectivity.
    assert [(p["dataset"], p["metric"], p["variant"], float(p["selectivity_target"])) for p in points] == [
        (d, m, v, s) for d, m in (("sift1m", "l2"), ("youtube_rgb1m", "l2"), ("youtube_rgb1m", "ip"))
        for v in leaf_scan.VARIANTS for s in SELECTIVITIES]
    first = points[:8]
    assert [float(p["qps"]) for p in first[::2]] == [180.0, 280.0, 380.0, 480.0]
    assert [p["point"] for p in first[:2]] == ["hollow", "filled"]
    # The resolved rotation: rotation auto with partial norms is Hadamard for SIFT1M's 128 dimensions.
    assert [(p["leaf_codec"], p["rotation"], p["partial_dims"], p["partial_z"]) for p in first[::2]] == [
        ("none", "none", "", ""), ("sq8", "none", "", ""), ("sq8", "none", "64", "2"), ("sq8", "hadamard", "64", "2")]
    # Ratios against the previous variant and float32 of the same selectivity.
    assert [p["qps_ratio"] for p in first[::2]] == ["", str(280 / 180), str(380 / 280), str(480 / 380)]
    assert [p["qps_over_float32"] for p in first[::2]] == ["1.0", str(280 / 180), str(380 / 180), str(480 / 180)]
    # full_dists_count is only in the stats of the partial scans.
    assert [(p["full_dists_count_per_query"], p["full_dists_share"]) for p in first[::2]] == [
        ("", ""), ("", ""), ("250.0", "0.25"), ("250.0", "0.25")]


def test_leaf_scan_names_a_variant_hidden_everywhere(tmp_path: Path, monkeypatch) -> None:
    """A variant below the hollow floor at every selectivity draws nothing; the panel names it in a note."""

    directory = write_scan_experiment(tmp_path / "e")
    results = directory / "results" / "results.csv"
    with results.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["method_name"] == "partial-reject":
            r["recall"] = r["recall_tie"] = 0.8
    with results.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _, experiments = leaf_scan.load_experiments([directory])
    import matplotlib.figure

    texts = []
    original = matplotlib.figure.Figure.savefig

    def record(fig, *args, **kwargs):
        # The notes of the panels, read when the figure is written.
        texts.extend(t.get_text() for ax in fig.axes for t in ax.texts)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", record)
    leaf_scan.draw(experiments, "qps", "QPS", TARGET, tmp_path / "f", 7.0)
    assert texts and all(t == "+ partial reject: recall < 0.9" for t in texts)


def test_leaf_scan_refuses_other_differences(tmp_path: Path) -> None:
    methods = dict(LEAF_SCANS)
    methods["sq8"] = (LEAF_SCANS["sq8"][0], {**SCAN_SEARCH, "rerank_k": 40})
    with pytest.raises(ValueError, match="differ in more than the leaf scan"):
        leaf_scan.load_points(write_scan_experiment(tmp_path / "e", methods=methods))
    methods = dict(LEAF_SCANS)
    methods["float32"] = ({**LEAF_SCANS["float32"][0], "K": 8}, SEARCH)
    with pytest.raises(ValueError, match="differ in more than the leaf scan"):
        leaf_scan.load_points(write_scan_experiment(tmp_path / "f", methods=methods))
    # The two partial scans must agree in partial_dims and partial_z.
    methods = dict(LEAF_SCANS)
    methods["rotation"] = (LEAF_SCANS["rotation"][0], {**SCAN_PARTIAL, "partial_z": 3})
    with pytest.raises(ValueError, match="partial_dims and partial_z"):
        leaf_scan.load_points(write_scan_experiment(tmp_path / "g", methods=methods))


def test_leaf_scan_reads_the_defaults_the_runs_resolved(tmp_path: Path) -> None:
    """A method without leaf_codec, rotation or partial_dims runs BFCT's defaults
    (sq8, auto, auto): the variants are read from summary.json's resolved_params."""
    hadamard = {"rotation": "hadamard", "rotation_seed": 12345}
    methods = {
        "float32": ({**BUILD, "leaf_codec": "none"}, SEARCH),
        "sq8": (BUILD, SCAN_SEARCH),  # the defaults: SQ8, and nothing partial below 256 dimensions
        "partial-reject": ({**BUILD, "rotation": "none", "partial_dims": 64}, SCAN_PARTIAL),
        "rotation": ({**BUILD, "partial_dims": 64}, SCAN_PARTIAL),
    }
    resolved = {
        "float32": ({**BUILD, "leaf_codec": "none", "rotation": "none", "partial_dims": 0},
                    {**SEARCH, "partial_reject": False}),
        "sq8": ({**BUILD, "leaf_codec": "sq8", "rotation": "none", "partial_dims": 0},
                {**SCAN_SEARCH, "exact_leaf_scan": False, "partial_reject": False}),
        "partial-reject": ({**BUILD, "leaf_codec": "sq8", "rotation": "none", "partial_dims": 64},
                           {**SCAN_PARTIAL, "exact_leaf_scan": False}),
        "rotation": ({**BUILD, "leaf_codec": "sq8", **hadamard, "partial_dims": 64},
                     {**SCAN_PARTIAL, "exact_leaf_scan": False}),
    }
    _, points = leaf_scan.load_points(write_scan_experiment(tmp_path / "e", methods=methods, resolved=resolved))
    assert [(p["variant"], p["leaf_codec"], p["rotation"]) for p in points[::2]] == [
        ("float32", "none", "none"), ("sq8", "sq8", "none"), ("partial", "sq8", "none"),
        ("rotation", "sq8", "hadamard")]
    # A run without resolved_params cannot be read.
    summary = tmp_path / "e" / "methods" / "sq8" / "runs" / "patience_40" / "summary.json"
    summary.write_text(json.dumps({"index_stats": {"rotation_bytes": 0}}))
    with pytest.raises(ValueError, match="no resolved_params"):
        leaf_scan.load_points(tmp_path / "e")


def test_leaf_scan_refuses_missing_or_doubled_variant(tmp_path: Path) -> None:
    methods = {k: v for k, v in LEAF_SCANS.items() if k != "partial-reject"}
    with pytest.raises(ValueError, match="leaf scan partial, got 0"):
        leaf_scan.load_points(write_scan_experiment(tmp_path / "e", methods=methods))
    methods = {**LEAF_SCANS, "sq8-2": LEAF_SCANS["sq8"]}
    with pytest.raises(ValueError, match="leaf scan sq8, got 2"):
        leaf_scan.load_points(write_scan_experiment(tmp_path / "f", methods=methods))


def test_leaf_scan_refuses_other_experiments(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="same dataset and metric"):
        leaf_scan.load_experiments([write_scan_experiment(tmp_path / "a"), write_scan_experiment(tmp_path / "b")])
    with pytest.raises(ValueError, match="tuning target differs"):
        leaf_scan.load_experiments([write_scan_experiment(tmp_path / "c"),
                                    write_scan_experiment(tmp_path / "d", "youtube_rgb1m", target=0.9)])


def test_leaf_scan_refuses_other_variants() -> None:
    with pytest.raises(ValueError, match="leaf_codec none with a rotation"):
        leaf_scan.variant_of({"leaf_codec": "none", "rotation": "hadamard"}, {}, 128)
    with pytest.raises(ValueError, match="partial_dims without partial_reject"):
        leaf_scan.variant_of({"leaf_codec": "sq8", "partial_dims": 64}, {"partial_reject": False}, 128)
    with pytest.raises(ValueError, match="partial_dims without partial_reject"):
        leaf_scan.variant_of({"leaf_codec": "sq8", "partial_dims": 64}, {"exact_leaf_scan": True}, 128)
    with pytest.raises(ValueError, match="a rotation without partial rejection"):
        leaf_scan.variant_of({"leaf_codec": "sq8", "rotation": "hadamard"}, {}, 128)
    with pytest.raises(ValueError, match="neither none nor sq8"):
        leaf_scan.variant_of({"leaf_codec": "pq"}, {}, 128)
    # Absent keys are the runner's defaults: sq8, with the rotation and the rejection by BFCT's rule.
    assert leaf_scan.variant_of({}, {}, 128) == "sq8"
    assert leaf_scan.variant_of({}, {}, 1024) == "rotation"
    assert leaf_scan.variant_of({"leaf_codec": "sq8", "rotation": "none"}, {}, 128) == "sq8"


def test_leaf_scan_resolves_auto_values() -> None:
    """The variants are those of the resolved values: auto follows BFCT's rule, a missing partial_reject is auto."""

    auto = {"leaf_codec": "sq8", "rotation": "auto", "partial_dims": "auto"}
    # Below 256 dimensions auto keeps no partial norms and no rotation: the plain SQ8 scan.
    assert leaf_scan.variant_of(auto, {"partial_reject": "auto"}, 128) == "sq8"
    assert leaf_scan.resolve_scan(auto, {}, 128) == {"rotation": "none", "partial_dims": 0, "rejects": False}
    assert leaf_scan.variant_of(auto, {}, 1024) == "rotation"
    assert leaf_scan.resolve_scan(auto, {}, 1024) == {"rotation": "hadamard", "partial_dims": 256, "rejects": True}
    assert leaf_scan.resolve_scan(auto, {}, 384) == {"rotation": "dense", "partial_dims": 96, "rejects": True}
    # A Hadamard rotation pads 200 dimensions to 256, which the rule decides on.
    padded = {"leaf_codec": "sq8", "rotation": "hadamard", "partial_dims": "auto"}
    assert leaf_scan.resolve_scan(padded, {}, 200) == {"rotation": "hadamard", "partial_dims": 64, "rejects": True}
    # partial norms without a partial_reject key reject (auto).
    assert leaf_scan.variant_of({"leaf_codec": "sq8", "rotation": "none", "partial_dims": 64}, {}, 128) == "partial"


def test_leaf_scan_refuses_runs_that_are_not_the_resolved_scan(tmp_path: Path) -> None:
    """A run whose rotation or rejection is not what its parameters resolve to stops the script."""

    directory = write_scan_experiment(tmp_path / "e")
    summary = directory / "methods" / "rotation" / "runs" / "patience_80" / "summary.json"
    summary.write_text(json.dumps({**json.loads(summary.read_text()), "index_stats": {"rotation_bytes": 0}}))
    with pytest.raises(ValueError, match="resolve_scan differs from the runner"):
        leaf_scan.load_points(directory)
    directory = write_scan_experiment(tmp_path / "f")
    for stats in (directory / "methods" / "partial-reject" / "runs" / "patience_80" / "search").rglob("stats.json"):
        data = json.loads(stats.read_text())
        del data["sum"]["full_dists_count"]
        stats.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="resolve_scan differs from the runner"):
        leaf_scan.load_points(directory)


@pytest.mark.parametrize(("study_yaml", "base_yaml", "default"), [
    ("sift1m_leaf_scan.yaml", "sift1m_static_range.yaml", "sq8"),
    ("youtube_rgb1m_leaf_scan.yaml", "youtube_rgb1m_static_range.yaml", "rotation"),
    ("youtube_rgb1m_ip_leaf_scan.yaml", "youtube_rgb1m_ip_static_range.yaml", "rotation"),
])
def test_leaf_scan_experiments_match_static_range(study_yaml: str, base_yaml: str, default: str) -> None:
    """Each experiment is its static_range's problem and BFCT, with the leaf scan taken apart.

    The static_range BFCT leaves the leaf scan to BFCT's automatic rule (rotation,
    partial_dims and partial_reject auto: all on from 256 dimensions, all off
    below, docs/methods.md); ``default`` is the variant it resolves to.
    """

    study = load_experiment(STUDIES / "leaf_scan" / study_yaml)
    base = load_experiment(PROJECT / "experiments" / base_yaml)
    dim = leaf_scan.DIMS[study.problem_source["dataset"]["name"]]
    assert study.problem_source == base.problem_source
    assert study.tuning == base.tuning
    bfct = flat_methods(base)["BFCT"]
    variants = []
    for m in flat_methods(study).values():
        assert m["runner"] == bfct["runner"] and m["param"] == bfct["param"]
        assert (m["min"], m["max"]) == (bfct["min"], bfct["max"])
        assert {k: v for k, v in m["build"].items() if k not in leaf_scan.BUILD_KEYS} == {
            k: v for k, v in bfct["build"].items() if k not in leaf_scan.BUILD_KEYS}
        # float32 takes no rerank_k; the SQ8 scans have BFCT's.
        ignored = (*leaf_scan.SEARCH_KEYS, *(() if m["build"].get("leaf_codec") == "sq8" else (leaf_scan.RERANK_KEY,)))
        assert {k: v for k, v in m["search"].items() if k not in ignored} == {
            k: v for k, v in bfct["search"].items() if k not in ignored}
        variants.append(leaf_scan.variant_of(m["build"], m["search"], dim))
    assert variants == list(leaf_scan.VARIANTS)
    # The experiment's BFCT leaves the leaf scan to the rule, which resolves to ``default`` (YouTube-RGB: d = 1024,
    # SIFT1M: d = 128); that variant has the margin of the BFCT.
    assert (bfct["build"]["rotation"], bfct["build"]["partial_dims"], bfct["search"]["partial_reject"]) == (
        "auto", "auto", "auto")
    assert leaf_scan.variant_of(bfct["build"], bfct["search"], dim) == default
    method = list(flat_methods(study).values())[list(leaf_scan.VARIANTS).index(default)]
    assert method["search"].get("partial_z", bfct["search"]["partial_z"]) == bfct["search"]["partial_z"]
    # plot.py's default experiments are the study's YAMLs.
    assert sorted(leaf_scan.EXPERIMENTS) == sorted(p.name for p in (STUDIES / "leaf_scan").glob("*.yaml"))



# The build identity that the runners of write_ip_experiment report.
RUNNER_BUILD = {"compiler": "GNU 13.3.0", "cxx_flags": "-O3", "build_type": "Release", "target_hash": "t",
                "faiss_opt_level": "dd", "blas": "openblas", "profile_phases": False}

ip_design = load_script(STUDIES / "ip_design" / "plot.py")
ip_variants = load_script(STUDIES / "ip_design" / "ip_trees.py")
IP_SELECTIVITIES = (0.001, 0.1, 0.5)
IP_SEARCH = {**SEARCH, "rerank_k": 20}
# The node score of each method of an ip_design experiment.
IP_COEFS = {"centroid": 0.0, "spread": 0.7}


def write_ip_experiment(directory: Path, tree: str, reported: str | None = None, coefs: dict | None = None,
                        build: dict | None = None, recall: float = 0.97, dataset: str = "youtube_rgb1m",
                        metric: str = "ip", seed: int = 42) -> Path:
    """An experiment directory of one tree of ``dataset``: the methods of ``coefs`` (default ``IP_COEFS``),
    one chosen patience (80), runs whose runner reports the tree ``reported`` (default ``tree``) and
    stats.json. With ``metric`` l2 it is an L2 reference, whose one method (``l2``) has no ``ip_score_coef``.

    The QPS rises with the tree's position and the score; the leaf distances fall with them.
    """

    rank = list(ip_variants.TREES).index(tree)
    results = directory / "results"
    results.mkdir(parents=True)
    (directory / "experiment.yaml").write_text(
        f"name: {dataset}_ip_design_{tree}\nproblem: {{seed: {seed}, dataset: {{name: {dataset}, metric: {metric}}}}}\n"
        f"tuning: {{target: {TARGET}}}\n")
    if metric == "l2" and coefs is None:
        coefs = {"l2": None}
    runner_build = {**RUNNER_BUILD, "node_test_thresholds": {"summary_min_total_words": 40},
                    "ip_tree": reported or tree, **(build or {})}
    rows, entries = [], []
    for i, (name, coef) in enumerate((coefs or IP_COEFS).items()):
        run = directory / "methods" / name / "runs" / "patience_80"
        run.mkdir(parents=True)
        (run / "run_info.json").write_text(json.dumps({"runner": {"version": {"build": runner_build}}}))
        for j, sel in enumerate(IP_SELECTIVITIES):
            checkpoint = f"s00_w{j}"
            rows.append({"problem": "p", "method_name": name, "runner": "bfct", "status": "ok",
                         "build_params": json.dumps({**BUILD, "leaf_codec": "sq8"}, sort_keys=True),
                         "search_params": json.dumps({**IP_SEARCH, "patience": 80,
                                                      **({} if coef is None else {"ip_score_coef": coef})},
                                                     sort_keys=True),
                         "checkpoint_id": checkpoint, "workload_id": f"w{j}", "selectivity_target": sel,
                         "selectivity_realized": sel, "recall": recall, "recall_tie": recall,
                         "qps": 100.0 * (2 * rank + i + 1) + j, "search_only_qps": 1.0, "build_time_sec": 3.0 + rank,
                         "index_size_bytes": 700, "search_rss_bytes": 5000})
            search = run / "search" / checkpoint / "0"
            search.mkdir(parents=True)
            counters = dict.fromkeys(ip_design.COUNTERS, 10)
            counters["data_dists_count"] = 6000 // (2 * rank + i + 1)
            (search / "stats.json").write_text(json.dumps({"searched_queries": 10, "sum": counters}))
        entries.append({"method_name": name, "param": "patience", "status": "ok", "chosen": 80,
                        "reaches_target": True, "tuning_capped": False, "excluded": []})
    with (results / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (results / "selection.json").write_text(json.dumps({"target": TARGET, "metric": "recall_tie",
                                                        "methods": entries}))
    return directory


def ip_dirs(root: Path, dataset: str = "youtube_rgb1m", **changes: dict) -> list[Path]:
    """One experiment directory per tree of ``dataset``; ``changes[tree]`` are keyword arguments of its writer."""

    return [write_ip_experiment(root / t, t, dataset=dataset, **changes.get(t, {})) for t in ip_variants.TREES]


def ip_reference(root: Path, **changes) -> Path:
    """The L2 reference of arXiv, run with the default build."""

    return write_ip_experiment(root / "l2_metric", "capped", dataset="arxiv2m", metric="l2", **changes)


def test_ip_design_variants(capsys) -> None:
    # The trees in the order the parts of BFCT's tree are added; the default sets the variable to empty.
    assert list(ip_variants.TREES) == ["l2", "spherical", "capped"]
    assert ip_variants.cmake_args("l2") == ["-DBFCT_IP_TREE=l2"]
    assert ip_variants.cmake_args("capped") == ["-DBFCT_IP_TREE="]
    assert ip_variants.main(["names"]) == 0
    assert capsys.readouterr().out.split() == list(ip_variants.TREES)
    # The values are those runners/bfct/CMakeLists.txt accepts.
    cmake = (PROJECT / "runners" / "bfct" / "CMakeLists.txt").read_text(encoding="utf-8")
    for value in ip_variants.TREES.values():
        assert value == "" or f'"${{BFCT_IP_TREE}}" STREQUAL "{value}"' in cmake


def test_ip_design_points_and_figure(tmp_path: Path) -> None:
    pdf = ip_design.plot_ip_design(ip_dirs(tmp_path / "e"), tmp_path / "out", "ip")
    assert pdf.is_file() and pdf.with_suffix(".png").is_file()
    with (tmp_path / "out" / "ip_points.csv").open(newline="", encoding="utf-8") as f:
        points = list(csv.DictReader(f))
    # Every tree and score, in that order; the spread term on the L2 tree and the norm steps with the
    # centroid score are no steps.
    assert [(p["tree"], p["score"], p["stage"]) for p in points[::3]] == [
        ("l2", "centroid", "l2+centroid"), ("l2", "spread", ""), ("spherical", "centroid", "spherical+centroid"),
        ("spherical", "spread", "spherical+spread"), ("capped", "centroid", ""), ("capped", "spread", "capped+spread")]
    assert [float(p["ip_score_coef"]) for p in points[::3]] == [0.0, 0.7, 0.0, 0.7, 0.0, 0.7]
    # The ratios are to the step before (spherical, then the spread term, then the norm steps) and to the
    # first step, at the same selectivity.
    by = {(p["stage"], float(p["selectivity_target"])): p for p in points}
    assert by[("l2+centroid", 0.1)]["qps_ratio"] == "" and float(by[("l2+centroid", 0.1)]["qps_over_first"]) == 1.0
    assert float(by[("spherical+centroid", 0.1)]["qps_ratio"]) == 301.0 / 101.0
    assert float(by[("spherical+spread", 0.5)]["qps_ratio"]) == 402.0 / 302.0
    assert float(by[("capped+spread", 0.5)]["qps_ratio"]) == 602.0 / 402.0
    assert float(by[("capped+spread", 0.5)]["qps_over_first"]) == 602.0 / 102.0
    for no_step in (points[3], points[12]):
        assert no_step["qps_ratio"] == "" and no_step["qps_over_first"] == ""
    assert float(by[("capped+spread", 0.5)]["data_dists_count_per_query"]) == 100.0


def test_ip_design_two_datasets_and_the_l2_reference(tmp_path: Path) -> None:
    dirs = ip_dirs(tmp_path / "y") + ip_dirs(tmp_path / "a", dataset="arxiv2m") + [ip_reference(tmp_path)]
    _target, datasets, _ = ip_design.load_points(dirs)
    # One panel per dataset, in the order of the inputs.
    assert datasets == ["youtube_rgb1m", "arxiv2m"]
    pdf = ip_design.plot_ip_design(dirs, tmp_path / "out", "ip")
    assert pdf.is_file()
    with (tmp_path / "out" / "ip_points.csv").open(newline="", encoding="utf-8") as f:
        points = list(csv.DictReader(f))
    assert [p["dataset"] for p in points[::3]] == ["youtube_rgb1m"] * 6 + ["arxiv2m"] * 7
    reference = [p for p in points if p["stage"] == "l2_metric"]
    assert [p["metric"] for p in reference] == ["l2"] * 3 and points[-3:] == reference
    assert reference[0]["tree"] == "capped" and reference[0]["score"] == "" and reference[0]["ip_score_coef"] == ""
    # The reference is over BFCT with the inner product (capped+spread) of arXiv, and over its first step.
    by = {(p["dataset"], p["stage"], float(p["selectivity_target"])): p for p in points}
    assert float(by[("arxiv2m", "l2_metric", 0.5)]["qps_ratio"]) == 502.0 / 602.0
    assert float(by[("arxiv2m", "l2_metric", 0.5)]["qps_over_first"]) == 502.0 / 102.0
    # The steps of a dataset are over the steps of that dataset only.
    assert float(by[("arxiv2m", "spherical+centroid", 0.1)]["qps_ratio"]) == 301.0 / 101.0


def test_ip_design_refuses_no_experiment_and_labels_only_positive_ticks() -> None:
    with pytest.raises(ValueError, match="no experiment directory"):
        ip_design.load_points([])
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim(100, 3000)
    ip_design.plain_log_y(ax)
    label = ax.yaxis.get_major_formatter()
    assert (label(0.0, 0), label(-1.0, 0), label(200.0, 0)) == ("", "", "200")
    plt.close(fig)


def test_ip_design_refuses_wrong_l2_reference(tmp_path: Path) -> None:
    arxiv = ip_dirs(tmp_path / "a", dataset="arxiv2m")
    with pytest.raises(ValueError, match="in more than the metric"):
        ip_design.load_points(arxiv + [ip_reference(tmp_path / "e", seed=7)])
    with pytest.raises(ValueError, match="default build"):
        ip_design.load_points(arxiv + [ip_reference(tmp_path / "f", reported="spherical")])
    with pytest.raises(ValueError, match="one method"):
        ip_design.load_points(arxiv + [ip_reference(tmp_path / "g", coefs={"a": None, "b": None})])
    with pytest.raises(ValueError, match="both L2 references"):
        ip_design.load_points(arxiv + [ip_reference(tmp_path / "h"), ip_reference(tmp_path / "i")])
    # A reference alone is no dataset of the figure.
    with pytest.raises(ValueError, match=r"no experiment of arxiv2m with the trees"):
        ip_design.load_points([ip_reference(tmp_path / "j")])


def test_ip_design_refuses_datasets_of_other_methods(tmp_path: Path) -> None:
    # The methods of the experiment.yaml (the fake experiments have none): another max on arXiv.
    youtube = ip_dirs(tmp_path / "y")
    arxiv = ip_dirs(tmp_path / "a", dataset="arxiv2m")
    for directory in arxiv:
        with (directory / "experiment.yaml").open("a", encoding="utf-8") as f:
            f.write("methods: {spread: {max: 1000}}\n")
    with pytest.raises(ValueError, match="differ in their methods"):
        ip_design.load_points(youtube + arxiv)


def test_ip_design_names_a_step_hidden_everywhere(tmp_path: Path) -> None:
    # The L2 tree below the hollow floor at every selectivity still draws a figure.
    pdf = ip_design.plot_ip_design(ip_dirs(tmp_path / "e", l2={"recall": 0.5}), tmp_path / "out", "ip")
    assert pdf.is_file()


def test_ip_design_refuses_wrong_runner(tmp_path: Path) -> None:
    # The spherical experiment run with the default runner: two experiments of the tree capped.
    with pytest.raises(ValueError, match="both tree capped"):
        ip_design.load_points(ip_dirs(tmp_path / "e", spherical={"reported": "capped"}))
    with pytest.raises(ValueError, match="none of"):
        ip_design.load_points(ip_dirs(tmp_path / "f", l2={"reported": "other"}))
    with pytest.raises(ValueError, match="reports no ip_tree"):
        ip_design.load_points(ip_dirs(tmp_path / "g", l2={"build": {"ip_tree": None}}))


def test_ip_design_refuses_other_build(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="differ in cxx_flags"):
        ip_design.load_points(ip_dirs(tmp_path / "e", l2={"build": {"cxx_flags": "-O2"}}))
    with pytest.raises(ValueError, match="differ in node_test_thresholds"):
        ip_design.load_points(ip_dirs(tmp_path / "f", l2={"build": {
            "node_test_thresholds": {"summary_min_total_words": 20}}}))


def test_ip_design_refuses_methods_that_are_not_the_scores(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="one method with ip_score_coef 0 and one above 0"):
        ip_design.load_points(ip_dirs(tmp_path / "e", capped={"coefs": {"a": 0.5, "b": 0.7}}))


def test_ip_design_refuses_missing_tree(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"trees \['spherical'\]"):
        ip_design.load_points([d for d in ip_dirs(tmp_path / "e") if d.name != "spherical"])


@pytest.mark.parametrize("dataset", ["youtube_rgb1m", "arxiv2m"])
def test_ip_design_experiments_match_ip_static_range(dataset: str) -> None:
    """The three experiments of a dataset are identical, and are the problem, tuning and BFCT of
    <dataset>_ip_static_range with ip_score_coef 0 and 0.7."""

    studies = [load_experiment(STUDIES / "ip_design" / f"{dataset}_ip_design_{t}.yaml") for t in ip_variants.TREES]
    base = load_experiment(PROJECT / "experiments" / f"{dataset}_ip_static_range.yaml")
    bfct = flat_methods(base)["BFCT"]
    for study in studies:
        assert study.problem_source == base.problem_source
        assert study.tuning == base.tuning
        assert list(flat_methods(study)) == ["centroid", "spread"]
        for name, method in flat_methods(study).items():
            assert {k: v for k, v in method.items() if k != "search"} == {
                k: v for k, v in bfct.items() if k != "search"}
            assert method["search"] == {**bfct["search"], "ip_score_coef": IP_COEFS[name]}
        assert dict(flat_methods(study)) == dict(flat_methods(studies[0]))
    # Both datasets have the same methods.
    youtube = load_experiment(STUDIES / "ip_design" / "youtube_rgb1m_ip_design_capped.yaml")
    assert dict(flat_methods(studies[-1])) == dict(flat_methods(youtube))


def test_ip_design_l2_reference_matches() -> None:
    """The L2 reference of arXiv is the problem and tuning of its experiments as L2, and the BFCT of
    youtube_rgb1m_static_range (BFCT's L2 configuration)."""

    reference = load_experiment(STUDIES / "ip_design" / "arxiv2m_ip_design_l2_metric.yaml")
    study = load_experiment(STUDIES / "ip_design" / "arxiv2m_ip_design_capped.yaml")
    l2 = flat_methods(load_experiment(PROJECT / "experiments" / "youtube_rgb1m_static_range.yaml"))["BFCT"]
    assert reference.problem_source["dataset"] == {**study.problem_source["dataset"], "metric": "l2"}
    assert {k: v for k, v in reference.problem_source.items() if k != "dataset"} == {
        k: v for k, v in study.problem_source.items() if k != "dataset"}
    assert reference.tuning == study.tuning
    assert list(flat_methods(reference)) == ["l2"]
    assert dict(flat_methods(reference)["l2"]) == dict(l2)


study_paths = load_script(STUDIES / "study_paths.py")


def write_base_paths(tmp_path: Path) -> Path:
    base = tmp_path / "bench" / "paths.yaml"
    base.parent.mkdir()
    base.write_text("cache: work/cache\nwork: work\nrunners: runners/build\n"
                    "datasets:\n  sift1m: {base: ../data/b.fvecs, query: ../data/q.fvecs}\n")
    return base


def test_study_paths(tmp_path: Path, capsys) -> None:
    """The study's paths.yaml moves the work to <work>/ablation/<study> and keeps the rest, made absolute."""

    from bfct_bench.config import load_paths

    base = write_base_paths(tmp_path)
    bench = (tmp_path / "bench").resolve()
    assert study_paths.main(["stopping_rule", "--paths", str(base)]) == 0
    out = bench / "work" / "ablation" / "stopping_rule" / "paths.yaml"
    assert capsys.readouterr().out.strip() == str(out)
    paths = load_paths(out)
    assert paths.work == bench / "work" / "ablation" / "stopping_rule"
    # The cache, the runners and the datasets are those of the base, resolved against its directory.
    assert paths.cache == bench / "work" / "cache"
    assert paths.runners == bench / "runners" / "build"
    assert paths.datasets["sift1m"]["base"] == (tmp_path / "data" / "b.fvecs").resolve()
    # A tree build of ip_design: only the runners change, and the copy can live anywhere.
    variant = tmp_path / "variant" / "paths.yaml"
    assert study_paths.main(["ip_design", "--paths", str(base), "--runners", str(tmp_path / "r"),
                             "--out", str(variant)]) == 0
    paths = load_paths(variant)
    assert paths.work == bench / "work" / "ablation" / "ip_design"
    assert paths.runners == (tmp_path / "r").resolve() and paths.cache == bench / "work" / "cache"
    assert study_paths.main(["../x", "--paths", str(base)]) == 1
    assert "not a directory name" in capsys.readouterr().err


def test_every_study_runs_with_its_study_paths() -> None:
    """Every run.sh runs bfct-bench and plot.py with the study's paths.yaml, not the machine's."""

    scripts = sorted(STUDIES.glob("*/run.sh"))
    assert [s.parent.name for s in scripts] == sorted(p.parent.name for p in STUDIES.glob("*/plot.py"))
    for script in scripts:
        text = script.read_text(encoding="utf-8")
        assert 'study_paths.py" "$(basename "$STUDY_DIR")" --paths "$PATHS"' in text \
            or 'study_paths.py" "$STUDY" --paths "$PATHS"' in text, script
        for line in text.splitlines():
            if line.lstrip().startswith("uv run bfct-bench run") or "/plot.py\"" in line:
                assert "--paths \"$STUDY_PATHS\"" in line or "$(variant_paths" in line, (script, line)


@pytest.mark.parametrize("study", ["stopping_rule", "leaf_scan", "ip_design"])
def test_plot_needs_the_study_paths(study: str, tmp_path: Path, capsys) -> None:
    """Without --paths, plot.py --experiment would read and write the machine's work: it refuses."""

    module = load_script(STUDIES / study / "plot.py")
    experiments = sorted((STUDIES / study).glob("*.yaml"))
    with pytest.raises(SystemExit):
        module.main(["--experiment", *map(str, experiments)])
    assert "--paths (the study's paths.yaml) is required" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# hnsw_l2_ip: the tables of measure.py on small inputs, and the figures of plot.py.

hnsw_measure = load_script(STUDIES / "hnsw_l2_ip" / "measure.py")
hnsw_plot = load_script(STUDIES / "hnsw_l2_ip" / "plot.py")


def hnsw_experiments() -> dict:
    return {m: load_experiment(PROJECT / "experiments" / f) for m, f in hnsw_measure.EXPERIMENTS.items()}


def test_hnsw_l2_ip_experiments_differ_in_the_metric_only() -> None:
    """The study takes the two YouTube-RGB range experiments as they are: same problem but the metric, same hnswlib."""

    facts = hnsw_measure.experiment_facts(hnsw_experiments())
    assert facts["dataset"] == "youtube_rgb1m" and facts["predicate"] == "A"
    assert facts["build"] == {"M": 40, "ef_construction": 400, "seed": 100, "build_threads": 16}


def test_hnsw_l2_ip_refuses_other_experiments() -> None:
    import dataclasses

    experiments = hnsw_experiments()
    ip = experiments["ip"]
    queries = dataclasses.replace(ip, problem={**ip.problem, "queries": 100})
    with pytest.raises(ValueError, match="more than the metric"):
        hnsw_measure.experiment_facts({**experiments, "ip": queries})
    hnsw = dict(ip.methods["hnswlib"])
    hnsw["build"] = {**hnsw["build"], "M": 16}
    other_build = dataclasses.replace(ip, methods={**ip.methods, "hnswlib": hnsw})
    with pytest.raises(ValueError, match="builds of the two experiments differ"):
        hnsw_measure.experiment_facts({**experiments, "ip": other_build})
    with pytest.raises(ValueError, match="expected l2"):
        hnsw_measure.experiment_facts({"l2": ip, "ip": ip})


def test_hnsw_l2_ip_graph_tables() -> None:
    import numpy as np

    # 0 -> 1, 2; 1 -> 0; 2 -> none; 3 -> 0. The entry point reaches 0, 1 and 2.
    adj = np.array([[1, 2], [0, -1], [-1, -1], [0, -1]], dtype=np.int32)
    reach = np.array([True, True, True, False])
    norms = np.array([1.0, 2.0, 3.0, 4.0])
    stats, by_norm, hist, indeg = hnsw_measure.graph_tables("l2", adj, reach, norms, 2)
    assert indeg.tolist() == [2, 1, 1, 0]
    assert stats["outdeg_mean"] == 1.0 and stats["frac_outdeg_le1"] == 0.75 and stats["frac_outdeg_full"] == 0.25
    assert stats["reciprocity"] == 0.5  # 0 -> 1 and 1 -> 0; not 0 -> 2 nor 3 -> 0
    assert stats["frac_unreachable"] == 0.25 and stats["frac_indeg_zero"] == 0.25
    assert stats["frac_links_to_larger_norm"] == 0.5  # 0 -> 1, 0 -> 2
    assert [h["points"] for h in hist] == [1, 2, 1]
    assert [r["norm_decile"] for r in by_norm] == [0, 2, 5, 7]  # four points: four of the deciles
    assert by_norm[-1]["frac_unreachable"] == 1.0 and by_norm[0]["indeg_mean"] == 2.0
    gt = np.array([[0, 3], [3, -1]])
    row = hnsw_measure.ceiling_row("l2", "w", 0.5, gt, reach, np.array([True, False, False, False]), indeg,
                                   np.array([0]))
    assert row["recall_ceiling"] == 0.25 and row["recall_ceiling_searched"] == 0.5
    assert row["recall_ceiling_entry"] == 0.25
    assert math.isclose(row["gt_frac_unreachable"], 2 / 3) and math.isclose(row["gt_frac_indeg_zero"], 2 / 3)


def test_hnsw_l2_ip_query_gt_stats() -> None:
    import numpy as np

    ids = np.array([10, 11, 12, 13, 14])
    norms = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    scores = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    gt = np.array([10, 11])  # the two of smallest norm
    stats = hnsw_measure.query_gt_stats("l2", gt, scores, norms, scores[:2], norms[:2], np.array([0.5, 1.0]), 1.0, ids)
    assert stats["gt_norm_pct_median"] == 10.0  # 0% and 20% of the matching set have a smaller norm
    assert stats["norm_recall"] == 1.0
    assert stats["gt_cos_median"] == 0.5  # cos 0.5 / 1 and 1 / 2
    assert math.isclose(stats["z1"], 2.0 / scores.std())
    # With IP, the norm alone picks the largest norms, not these.
    assert hnsw_measure.query_gt_stats("ip", gt, scores, norms, scores[:2], norms[:2], np.ones(2), 1.0,
                                       ids)["norm_recall"] == 0.0


def test_hnsw_l2_ip_norm_table() -> None:
    """Equal-width bins of the norms: densities integrate to 1, the cumulative share ends at 1, the mean is kept."""
    import numpy as np


    norms = np.array([1.0, 2.0, 2.0, 3.0, 5.0])
    rows = hnsw_measure.norm_table(norms, bins=4)
    assert [r["count"] for r in rows] == [1, 2, 1, 1]
    assert rows[0]["bin_low"] == 1.0 and rows[-1]["bin_high"] == 5.0
    assert math.isclose(sum(r["density"] * (r["bin_high"] - r["bin_low"]) for r in rows), 1.0)
    assert [r["cdf_high"] for r in rows] == [0.2, 0.6, 0.8, 1.0]
    assert all(r["mean_norm"] == 2.6 for r in rows)


def test_hnsw_l2_ip_sample_and_intervals() -> None:
    import numpy as np

    assert hnsw_measure.sample_positions(5, 10).tolist() == [0, 1, 2, 3, 4]
    pos = hnsw_measure.sample_positions(100, 10)
    assert len(set(pos.tolist())) == 10 and pos.tolist() == sorted(pos.tolist())
    assert np.array_equal(pos, hnsw_measure.sample_positions(100, 10))
    # Both ends of a range condition are inclusive.
    assert hnsw_measure.interval_slice(np.array([1.0, 2.0, 2.0, 3.0, 4.0]), 2.0, 3.0) == (1, 4)


def hnsw_search_rows() -> list[dict]:
    rows = []
    for wid, recalls in (("a", (0.5, 0.92, 0.96)), ("b", (0.8, 0.85, 0.89))):
        for ef, recall in zip((10, 20, 40), recalls):
            for q in range(2):
                rows.append({"workload": wid, "pos": str(q), "ef": str(ef), "recall": str(recall),
                             "ndis": str(ef * 100 + q), "filter_calls": str(ef), "ms": "1.0"})
    return rows


def test_hnsw_l2_ip_summarize_search() -> None:
    summary, at = hnsw_measure.summarize_search(hnsw_search_rows(), "l2", {"a": 0.01, "b": 0.1})
    assert len(summary) == 6 and summary[0]["queries"] == 2 and summary[0]["ndis"] == 1000.5
    a, b = at
    assert a["ef@0.9"] == 20 and a["ef@0.95"] == 40 and a["ndis@0.95"] == 4000.5 and a["max_recall"] == 0.96
    assert b["ef@0.9"] == "" and b["ndis@0.95"] == "" and b["max_recall"] == 0.89


def test_hnsw_l2_ip_spearman_ranks_ties_by_their_mean() -> None:
    import numpy as np

    assert hnsw_measure.average_ranks(np.array([3, 1, 3, 2])).tolist() == [2.5, 0.0, 2.5, 1.0]
    # Ranks 0.5, 0.5, 2.5, 2.5 against 0..3: 4 / (2 * sqrt(5)). Ordinal ranks of the ties would give 1.
    assert math.isclose(hnsw_measure.spearman(np.array([0, 0, 1, 1]), np.array([1.0, 2.0, 3.0, 4.0])),
                        2 / math.sqrt(5))
    # The order of the IDs within a run of ties does not change rho (ordinal ranks would give 0.6 here).
    a = np.array([0, 0, 1, 1])
    assert math.isclose(hnsw_measure.spearman(a, np.array([2.0, 1.0, 4.0, 3.0])), 2 / math.sqrt(5))


def hnsw_fake_probe(tmp_path: Path, fail_search: str = "") -> Path:
    """An executable standing in for probe.cpp: it writes the files each step makes (search fails for ``fail_search``)."""

    import sys

    probe = tmp_path / "probe"
    probe.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
step, metric = sys.argv[1], sys.argv[2]
if step == "build":
    Path(sys.argv[4]).write_text("graph")
    print('{{"build": 1}}')
elif step == "graph":
    Path(sys.argv[5], "reach0_upper.npy").write_text("dump")
elif step == "search":
    if metric == {fail_search!r}:
        sys.exit(1)
    Path(sys.argv[9]).write_text("ef " + sys.argv[8])
""")
    probe.chmod(0o755)
    return probe


def hnsw_fake_inputs(tmp_path: Path):
    import types

    import numpy as np

    problem = tmp_path / "problem"
    (problem / "checkpoints" / "s00_w").mkdir(parents=True)
    np.save(problem / "checkpoints" / "s00_w" / "queries.npy", np.arange(4))
    return types.SimpleNamespace(
        build={"M": 4, "ef_construction": 8, "seed": 1, "build_threads": 1},
        dataset={"base": tmp_path / "base.npy", "query": tmp_path / "query.npy"},
        problems={"l2": problem, "ip": problem}, workloads=[("w", 0.5)])


def test_hnsw_l2_ip_rebuilt_graph_drops_its_search(tmp_path: Path) -> None:
    """A graph built again must not be paired with the searches of the old one."""

    inputs, work, probe = hnsw_fake_inputs(tmp_path), tmp_path / "work", hnsw_fake_probe(tmp_path)
    hnsw_measure.build_graphs(inputs, work, probe)
    hnsw_measure.search_graphs(inputs, work, probe, 2, [10, 20], None)
    for metric in hnsw_measure.METRICS:
        (work / "search" / f"{metric}.csv").write_text("old graph")
    (work / "graphs" / "l2" / "index.hnswlib").unlink()
    hnsw_measure.build_graphs(inputs, work, probe)
    assert not (work / "search" / "l2.csv").exists()
    assert (work / "search" / "ip.csv").read_text() == "old graph"
    hnsw_measure.search_graphs(inputs, work, probe, 2, [10, 20], None)
    assert (work / "search" / "l2.csv").read_text() == "ef 10,20"


def test_hnsw_l2_ip_interrupted_search_keeps_its_grid(tmp_path: Path) -> None:
    """A search interrupted after one metric refuses another ef grid on the rerun."""

    import subprocess

    inputs, work = hnsw_fake_inputs(tmp_path), tmp_path / "work"
    hnsw_measure.build_graphs(inputs, work, hnsw_fake_probe(tmp_path))
    with pytest.raises(subprocess.CalledProcessError):
        hnsw_measure.search_graphs(inputs, work, hnsw_fake_probe(tmp_path, fail_search="ip"), 2, [10, 20], None)
    assert (work / "search" / "l2.csv").exists() and not (work / "search" / "ip.csv").exists()
    probe = hnsw_fake_probe(tmp_path)
    with pytest.raises(ValueError, match="delete search/"):
        hnsw_measure.search_graphs(inputs, work, probe, 2, [10, 40], None)
    hnsw_measure.search_graphs(inputs, work, probe, 2, [10, 20], None)
    assert (work / "search" / "ip.csv").read_text() == "ef 10,20"


def test_hnsw_l2_ip_figures(tmp_path: Path) -> None:
    import numpy as np

    analysis = tmp_path / "analysis"
    sels = hnsw_plot.SEARCH_SELECTIVITIES
    gt, hist, deciles, ceiling, search = [], [], [], [], []
    for metric in ("l2", "ip"):
        for sel in sels:
            gt.append({"metric": metric, "selectivity": sel, "gt_norm_pct_median_p25": 1,
                       "gt_norm_pct_median_p50": 5, "gt_norm_pct_median_p75": 10})
            ceiling.append({"metric": metric, "selectivity": sel, "recall_ceiling": 0.96,
                            "recall_ceiling_searched": 0.95})
            for ef in (10, 1000):
                search.append({"metric": metric, "selectivity": sel, "ef": ef, "recall": 0.9, "ndis": ef * 10})
        hist += [{"metric": metric, "outdeg": d, "points": 10 - d} for d in range(5)]
        deciles += [{"metric": metric, "norm_decile": k, "indeg_mean": k + 1} for k in range(10)]
    norms = hnsw_measure.norm_table(np.array([1.0, 2.0, 2.0, 3.0, 5.0]), bins=4)
    for name, rows in (("norms.csv", norms), ("gt_summary.csv", gt), ("outdegree.csv", hist), ("graph_by_norm.csv", deciles),
                       ("ceiling.csv", ceiling), ("search_summary.csv", search)):
        hnsw_measure.write_csv(analysis / name, rows)
    out = tmp_path / "paper"
    assert hnsw_plot.main(["--dir", str(analysis), "--out", str(out)]) == 0
    stems = [f"hnsw_l2_ip_{suffix}" for suffix in hnsw_plot.PANELS] + ["hnsw_l2_ip_norms", "hnsw_l2_ip_search"]
    assert stems[:4] == ["hnsw_l2_ip_gt_norm", "hnsw_l2_ip_outdegree", "hnsw_l2_ip_indegree", "hnsw_l2_ip_ceiling"]
    for stem in stems:
        assert (out / f"{stem}.pdf").is_file() and (out / f"{stem}.png").is_file()
    # A metric missing from a table stops the figures.
    hnsw_measure.write_csv(analysis / "ceiling.csv", [r for r in ceiling if r["metric"] == "l2"])
    assert hnsw_plot.main(["--dir", str(analysis), "--out", str(out)]) == 1


def test_hnsw_l2_ip_outdegree_crosses_half_at_the_median(tmp_path: Path, monkeypatch) -> None:
    """The CCDF P(D >= d) is left-continuous (where='pre'), so its vertical drop crosses 50% at the median."""

    import itertools

    captured: list[tuple[float, float, float]] = []
    real_finish = hnsw_plot.finish

    def spy_finish(fig, *args, **kwargs):
        fig.canvas.draw()
        for line in fig.axes[0].lines:
            verts = line.get_path().vertices
            for (x0, y0), (x1, y1) in itertools.pairwise(verts):
                if x0 == x1 and y0 > 50 > y1:
                    captured.append((float(x0), float(y0), float(y1)))
        return real_finish(fig, *args, **kwargs)

    monkeypatch.setattr(hnsw_plot, "finish", spy_finish)
    # 40% at d=1, 20% at d=2, 40% at d=3 -> P(D >= 2) = 60%, P(D >= 3) = 40%, median = 2.
    hist = []
    for metric in ("l2", "ip"):
        hist += [{"metric": metric, "outdeg": d, "points": c} for d, c in ((0, 0), (1, 40), (2, 20), (3, 40))]
    hnsw_plot.draw_outdegree({"outdegree.csv": hist}, tmp_path / "outdeg", hnsw_plot.COLUMN_WIDTH)
    assert len(captured) == 2
    assert all(x == 2.0 for x, _, _ in captured)
