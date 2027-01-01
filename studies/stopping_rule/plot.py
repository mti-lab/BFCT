"""Stopping rule: QPS at the target recall of BFCT's stopping rules, added one part at a time (README.md).

Usage (from the repository root):

    uv run python studies/stopping_rule/plot.py --experiment studies/stopping_rule/{sift1m,sift10m}_stopping_rule.yaml \\
        --paths <study paths.yaml> [--out <dir>] [--name <name>] [--width <inches>]
    uv run python studies/stopping_rule/plot.py --dir <experiment dir> ... --out <dir> [--name <name>]

The inputs are the directories of the finished experiments, one panel each in input order:
``<work>/<experiment>`` of the study's paths.yaml with ``--experiment`` (the
``<work>/ablation/stopping_rule/paths.yaml`` that run.sh writes, studies/study_paths.py),
or the directories given to ``--dir``. The script reads each one's
``experiment.yaml`` (dataset and metric), ``results/`` (``results.csv``, ``selection.json``), the ``stats.json`` of each
chosen run under ``methods/``, and each method's ``tuning/tuning.json``. The
points are those of the experiment's own QPS figure
(``bfct_bench.plot.figure_points``): every selectivity at the value chosen for
each method, the smallest that reaches the tuning target at every selectivity.

Each method is one stopping rule (``RULES``), read from its search parameters:
the original rule tunes ``experimental.ef_search`` with ``experimental.stopping: ef_search``
and sets no ``patience``; the others tune
``patience``, without ``stop_gamma`` and the stale-leaf weight, with
``stop_gamma`` only, or with both. The methods must differ in nothing else, and
every rule must be there exactly once, or the script stops.

It writes two figures in the layout of the paper figures
(``bfct_bench.paper.common``), each one panel per experiment with one line per rule against
the target selectivity (``FIGURES``): ``<name>.pdf`` (and ``.png``) of the QPS;
and ``<name>_leaf_dists.pdf`` of the leaf distances per query (``data_dists_count``
of ``stats.json``, a count that does not depend on the timing).
The rules are colored by the steps of one sequential palette, light to dark in
the order the parts are added. A point is
filled when its ``recall_tie`` reaches the target, hollow from 0.9, and hidden
below, as in the pipeline's figures. It also writes ``<name>_points.csv`` with every point, its
search counters, the run's costs (build time, index size, search memory), the
tuned value ``p_fix`` of ``tuning.json``, and its QPS and leaf distances
relative to the previous rule of the same selectivity.

The ``p_star`` of ``tuning.json`` is not read: since the leader-based tuning
(docs/benchmark.md), it is the threshold of a selectivity only for a leader and an
upper bound of it for a selectivity settled by a check, so it does not give the
value each selectivity needs alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from bfct_bench.bfct_params import (
    flat_build,
    flat_search,
    method_resolved,
    with_resolved,
)
from bfct_bench.config import load_experiment, load_paths
from bfct_bench.paper.common import (
    FIGURE_WIDTH as PAGE_WIDTH,
)
from bfct_bench.paper.common import (
    LABEL_SIZE,
    LEGEND_ROWS,
    MARKER_SIZE,
    SMALL_SIZE,
    TITLE_PAD,
    finish,
    legend_handles,
    panel_row,
)
from bfct_bench.plot import (
    draw_series,
    figure_points,
    format_axes,
    recall_handles,
    write_points,
)
from bfct_bench.search_param import get_param

# The search parameters that make the stopping rule (docs/methods.md), by
# their flat names (bfct_params.flat_search): the methods must agree on every
# other parameter but rerank_k, which the original rule does not take, and the
# patience rules on rerank_k.
RULE_KEYS = ("ef_search", "patience", "stop_gamma", "patience_row_ref", "patience_row_exp", "stopping")
RERANK_KEY = "rerank_k"
# The stopping rules in the order the parts are added, with their tuned
# parameter, legend label, color and marker. The colors are
# steps of one sequential palette (ColorBrewer Blues), light to dark, so that the order in which the parts are added reads from the
# color: the darker, the more parts. The markers keep the rules apart in grayscale.
RULES = {
    "ef_search": ("ef_search", "ef_search (patience 0)", "#7fb9da", "o"),
    "patience": ("patience", "+ patience", "#3b8bc2", "s"),
    "stop_gamma": ("patience", "+ stop_gamma", "#0d57a1", "^"),
    "row_weight": ("patience", "+ leaf weight (default)", "#08306b", "D"),
}
# Width of each one-panel figure in inches (one column of a two-column page).
FIGURE_WIDTH = 3.4
DATASET_TITLES = {"sift1m": "SIFT1M", "sift10m": "SIFT10M"}

# Columns of results.csv copied into the points CSV as they are (empty when the run has none).
COST_COLUMNS = ("build_time_sec", "index_size_bytes", "search_rss_bytes")
# Counters of stats.json written per query into the points CSV, as <counter>_per_query.
COUNTERS = ("visited_nodes", "visited_leaf_nodes", "pruned_nodes", "data_dists_count", "centroid_dists_count")

COLUMNS = ["dataset", "metric", "method_name", "rule", "param", "value", "stop_gamma", "patience_row_ref", "patience_row_exp",
           "selectivity_target", "selectivity_realized", "reaches_target", "tuning_capped", "excluded",
           "recall", "recall_tie", "qps", "point", "qps_ratio", "data_dists_ratio",
           "p_fix", *(f"{c}_per_query" for c in COUNTERS), *COST_COLUMNS]

# The figures: file name suffix, plotted column of the points, and y label.
FIGURES = (("", "qps", "QPS"),
           ("_leaf_dists", "data_dists_count_per_query", "Leaf distances per query"))


def flat_param(param: str) -> str:
    """The flat name of a tuned parameter: ``experimental.ef_search`` is ``ef_search`` in flat_search."""

    return param.removeprefix("experimental.")


def rule_of(search: dict[str, Any], param: str) -> str:
    """The stopping rule of the flat search parameters ``search`` with tuned parameter ``param``.

    ``param`` is the tuned parameter as the experiment names it: ``patience``,
    or ``experimental.ef_search`` with ``stopping: ef_search``. ``search`` holds
    the values the run resolved (``bfct_params.with_resolved``): numbers, and
    ``stop_gamma`` and ``patience_row_ref`` only for the patience rule (0 when
    the part is off).
    """

    gamma = float(search.get("stop_gamma", 0)) > 0
    weight = float(search.get("patience_row_ref", 0)) > 0
    stopping = search.get("stopping", "patience")
    param = flat_param(param)
    if param == "ef_search":
        if stopping != "ef_search":
            raise ValueError(f"ef_search is tuned without stopping: ef_search: {search}")
        if "patience" in search or gamma or weight:
            raise ValueError(f"ef_search is tuned with patience, stop_gamma or patience_row_ref set: {search}")
        return "ef_search"
    if param != "patience":
        raise ValueError(f"the tuned parameter {param!r} is neither ef_search nor patience")
    if stopping != "patience":
        raise ValueError(f"patience is tuned with stopping: {stopping}: {search}")
    if weight and not gamma:
        raise ValueError(f"patience_row_ref without stop_gamma is not a rule of the study: {search}")
    return "row_weight" if weight else "stop_gamma" if gamma else "patience"


def method_rules(rows: list[dict[str, str]], params: dict[str, str],
                 resolved: dict[str, tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, tuple[str, dict[str, Any]]]:
    """The rule and the rule parameters of each method; raise if the methods do not isolate the rule.

    Every ``ok`` row of a method must have the same build parameters and, but
    for the tuned parameter, the same search parameters. Across methods, the
    build parameters, the search parameters without ``RULE_KEYS`` and the
    runner must be equal, the methods tuning ``patience`` must agree in
    ``rerank_k``, and every rule of ``RULES`` must be there exactly once.
    The rule is read from the parameters with the run's resolved values of
    ``resolved`` (``bfct_params.method_resolved``) laid over them; the comparisons use the
    parameters as the methods write them.
    """

    rules: dict[str, tuple[str, dict[str, Any]]] = {}
    shared: set[str] = set()
    reranks: dict[str, Any] = {}  # rerank_k of each method tuning patience (None: not set)
    for m, param in params.items():
        mine = [r for r in rows if r["method_name"] == m and r["status"] == "ok"]
        searches = {json.dumps({k: v for k, v in flat_search(json.loads(r["search_params"])).items()
                                if k != flat_param(param)},
                               sort_keys=True) for r in mine}
        if len({r["build_params"] for r in mine}) != 1 or len(searches) != 1:
            raise ValueError(f"{m}: expected one build- and search-parameter set in results.csv")
        search = json.loads(searches.pop())
        _, ran = with_resolved({}, search, resolved[m])
        rules[m] = (rule_of(ran, param), {k: ran.get(k, "") for k in RULE_KEYS[2:5]})
        rest = {k: v for k, v in search.items() if k not in RULE_KEYS and k != RERANK_KEY}
        shared.add(json.dumps({"runner": mine[0]["runner"], "build": flat_build(json.loads(mine[0]["build_params"])),
                               "search": rest}, sort_keys=True))
        if param == "patience":
            reranks[m] = search.get(RERANK_KEY)
    if len(shared) > 1:
        raise ValueError("the methods differ in more than the stopping rule:\n  " + "\n  ".join(sorted(shared)))
    if len(set(reranks.values())) > 1:
        raise ValueError(f"the methods differ in more than the stopping rule: rerank_k of the patience rules {reranks}")
    found = [rule for rule, _ in rules.values()]
    for rule in RULES:
        if found.count(rule) != 1:
            raise ValueError(f"expected one method with the rule {rule}, got {found.count(rule)}: {rules}")
    return rules


def search_stats(directory: Path, method: str, param: str, value: int, checkpoint: str) -> dict[str, Any]:
    """``stats.json`` of the search at ``checkpoint`` of the production run of ``method`` at ``param = value``.

    A production run holds one search-parameter set, so its index ``k`` is 0
    (runner contract: ``search/<checkpoint_id>/<k>/stats.json``).
    """

    path = directory / "methods" / method / "runs" / f"{param}_{value}" / "search" / checkpoint / "0" / "stats.json"
    stats = json.loads(path.read_text(encoding="utf-8"))
    if not stats.get("searched_queries"):
        raise ValueError(f"{path}: no searched queries")
    return stats


def tuned_value(directory: Path, method: str) -> int:
    """``p_fix`` of the tuning of ``method``.

    ``p_star`` is not read: for a workload settled by a check it is an upper
    bound of the workload's threshold, not the threshold (docs/benchmark.md).
    """

    path = directory / "methods" / method / "tuning" / "tuning.json"
    tuning = json.loads(path.read_text(encoding="utf-8"))
    if tuning.get("status") != "ok":
        raise ValueError(f"{path}: status {tuning.get('status')!r}")
    return tuning["p_fix"]


def add_ratios(points: list[dict[str, Any]]) -> None:
    """Set ``qps_ratio`` and ``data_dists_ratio`` of each point: its value over the previous rule's.

    The previous rule is the one before it in ``RULES``, at the same workload;
    the ratios are empty for the first rule, or when that point is missing.
    """

    order = list(RULES)
    by_key = {(p["rule"], p["workload_id"]): p for p in points}
    for p in points:
        i = order.index(p["rule"])
        prev = by_key.get((order[i - 1], p["workload_id"])) if i > 0 else None
        if prev is None:
            p["qps_ratio"] = p["data_dists_ratio"] = ""
            continue
        p["qps_ratio"] = p["qps"] / prev["qps"]
        p["data_dists_ratio"] = p["data_dists_count_per_query"] / prev["data_dists_count_per_query"]


def load_points(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The selection and the points of the experiment directory ``directory``, with rules, counters and costs."""

    experiment = yaml.safe_load((directory / "experiment.yaml").read_text(encoding="utf-8"))
    dataset = experiment["problem"]["dataset"]
    results = directory / "results"
    selection = json.loads((results / "selection.json").read_text(encoding="utf-8"))
    points = figure_points(results / "results.csv", selection)
    if not points:
        raise ValueError(f"{results}: no method has a chosen value")
    with (results / "results.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    params = {p["method_name"]: p["param"] for p in points}
    rules = method_rules(rows, params, method_resolved(directory, rows, params))
    # The row of each point, for its checkpoint and costs: figure_points takes the row at the chosen value.
    runs = {(r["method_name"], r["workload_id"], get_param(json.loads(r["search_params"]), params[r["method_name"]])): r
            for r in rows if r["status"] == "ok" and r["method_name"] in params}
    p_fixes = {m: tuned_value(directory, m) for m in params}
    out = []
    for p in points:
        m, param = p["method_name"], p["param"]
        run = runs[(m, p["workload_id"], p["value"])]
        stats = search_stats(directory, m, param, p["value"], run["checkpoint_id"])
        queries = stats["searched_queries"]
        rule, rule_params = rules[m]
        # workload_id pairs the points of the rules; it is not written to the CSV.
        out.append({**{k: p[k] for k in COLUMNS if k in p}, "workload_id": p["workload_id"], "rule": rule,
                    "dataset": dataset["name"], "metric": dataset["metric"],
                    **rule_params, "p_fix": p_fixes[m],
                    **{f"{c}_per_query": stats["sum"][c] / queries for c in COUNTERS},
                    **{k: run.get(k, "") for k in COST_COLUMNS}})
    add_ratios(out)
    order = list(RULES)
    out.sort(key=lambda p: (order.index(p["rule"]), p["selectivity_target"]))
    return selection, out


def load_experiments(directories: list[Path]) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """Load one panel per experiment, with a shared recall target and distinct datasets and metrics."""

    if not directories:
        raise ValueError("no experiment directory")
    loaded = [load_points(d) for d in directories]
    reference = loaded[0][0]
    keys = []
    for directory, (selection, points) in zip(directories, loaded):
        if (selection["target"], selection["metric"]) != (reference["target"], reference["metric"]):
            raise ValueError(f"{directory}: the tuning target differs from that of {directories[0]}")
        keys.append((points[0]["dataset"], points[0]["metric"]))
    if len(set(keys)) != len(keys):
        raise ValueError(f"two experiments have the same dataset and metric: {keys}")
    return reference, [points for _, points in loaded]


def draw(experiments: list[list[dict[str, Any]]], column: str, ylabel: str, target: float, stem: Path,
         width: float) -> Path:
    """One panel per experiment of ``column`` against selectivity, one line per rule, into ``<stem>.pdf``.

    The points are styled by their recall class, and the legend explains the classes.
    """

    from matplotlib.lines import Line2D

    fig, axes = panel_row(len(experiments), width=width)
    for ax, points in zip(axes, experiments):
        for rule, (_param, _label, color, marker) in RULES.items():
            series = sorted((p for p in points if p["rule"] == rule and p[column] != ""),
                            key=lambda p: p["selectivity_target"])
            st = {"color": color, "marker": marker, "markersize": MARKER_SIZE, "linewidth": 1.2, "zorder": 2}
            draw_series(ax, [p["selectivity_target"] for p in series], [p[column] for p in series],
                        [p["point"] for p in series], st)
        format_axes(ax, points)
        ax.tick_params(which="both", labelsize=SMALL_SIZE)
        ax.tick_params(axis="x", labelrotation=90)
        dataset, metric = points[0]["dataset"], points[0]["metric"]
        ax.set_title(f"{DATASET_TITLES.get(dataset, dataset)} ({metric.upper()})", fontsize=LABEL_SIZE, pad=TITLE_PAD)
    handles = [Line2D([], [], color=color, marker=marker, markersize=MARKER_SIZE, linewidth=1.2, label=label)
               for _param, label, color, marker in RULES.values()]
    legend = legend_handles(handles, recall_handles(target, MARKER_SIZE), rows=LEGEND_ROWS)
    return finish(fig, legend, "Selectivity", ylabel, stem, rows=LEGEND_ROWS)


def plot_stopping_rule(directories: list[Path], out_dir: Path, name: str, width: float | None = None) -> list[Path]:
    """Write the figures and points CSV of the experiment directories; return the PDF paths."""

    selection, experiments = load_experiments(directories)
    if width is None:
        width = FIGURE_WIDTH if len(experiments) == 1 else PAGE_WIDTH
    out_dir.mkdir(parents=True, exist_ok=True)
    write_points(out_dir / f"{name}_points.csv",
                 [{k: p[k] for k in COLUMNS} for points in experiments for p in points], COLUMNS)
    return [draw(experiments, column, ylabel, selection["target"], out_dir / f"{name}{suffix}", width)
            for suffix, column, ylabel in FIGURES]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--experiment", type=Path, nargs="+", help="the study's experiment YAMLs, one panel each")
    source.add_argument("--dir", type=Path, nargs="+", help="experiment directories (experiment.yaml, results/ and methods/)")
    parser.add_argument("--paths", type=Path,
                        help="the study's paths.yaml (<work>/ablation/stopping_rule/paths.yaml, written by run.sh), "
                             "whose work holds the experiment directories; required with --experiment")
    parser.add_argument("--out", type=Path,
                        help="output directory (default with --experiment: <work>/paper of --paths)")
    parser.add_argument("--name", default="stopping_rule", help="file name stem (default: stopping_rule)")
    parser.add_argument("--width", type=float,
                        help=f"figure width in inches (default: {FIGURE_WIDTH} for one panel, {PAGE_WIDTH} for several)")
    args = parser.parse_args(argv)
    if args.experiment is not None:
        if args.paths is None:
            parser.error("--paths (the study's paths.yaml) is required with --experiment")
        work = load_paths(args.paths).work
        directories = [load_experiment(e).work_dir(work) for e in args.experiment]
        # The study's work directory holds its experiments and its figures.
        out = args.out or work / "paper"
    else:
        if args.out is None:
            parser.error("--out is required with --dir")
        directories, out = args.dir, args.out
    try:
        pdfs = plot_stopping_rule(directories, out, args.name, args.width)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for pdf in pdfs:
        print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
