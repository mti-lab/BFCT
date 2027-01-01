"""Inner-product design: QPS at the target recall of BFCT's inner-product tree and node score, added one part at a time (README.md).

Usage (from the repository root):

    uv run python studies/ip_design/plot.py \\
        --experiment studies/ip_design/youtube_rgb1m_ip_design_{l2,spherical,capped}.yaml \\
                     studies/ip_design/arxiv2m_ip_design_{l2,spherical,capped,l2_metric}.yaml \\
        --paths <study paths.yaml> [--out <dir>] [--name <name>] [--width <inches>]
    uv run python studies/ip_design/plot.py --dir <experiment dir> ... --out <dir> [--name <name>]

The inputs are the directories of the finished experiments
(``<work>/<experiment>`` of the study's paths.yaml with ``--experiment``, the
``<work>/ablation/ip_design/paths.yaml`` that run.sh writes, or the
directories given to ``--dir``): for each dataset, the three experiments of the
inner product, one per tree of ip_trees.py, and at most one *L2 reference*, an
experiment of the same problem with the metric L2 (arXiv, whose rows are
normalized, so that the ground truth is that of the inner product up to ties).
The dataset and the metric of an experiment are those of its problem. The
figure has one panel per dataset, in the order the datasets first come in the
inputs. The script reads each one's
``experiment.yaml``, ``results/`` (``results.csv``, ``selection.json``) and,
for each chosen run under ``methods/``, its ``run_info.json`` (the runner's
``--version``) and the ``stats.json`` of its searches. The points are those of
each experiment's own QPS figure (``bfct_bench.plot.figure_points``): every
selectivity at the patience chosen for each method.

The tree of an experiment is the one its runner reports (``build.ip_tree``),
and the score of a method its ``ip_score_coef`` (0: the centroid alone).
The script stops unless, so that each line differs from the others in the tree
and the score alone:

- each dataset has the experiments of the three trees, one each, identical but
  for their names (problem, tuning, methods), and the experiments of all
  datasets have the same methods and tuning;
- an L2 reference has one method, the problem of its dataset's experiments
  but for the metric, and their tuning, and is run with the default build (the
  tree capped);
- every chosen run of an experiment was made by a runner of its tree, and every
  runner has the same build identity (compiler, flags, code target, faiss
  dispatch, BLAS, node-test thresholds, no phase profiling) and the
  same run environment (index_env);
- the methods of an experiment of the inner product differ only in
  ``ip_score_coef``, one with 0 and one above 0.

The study's figure follows the four steps of ``STAGES``, from the L2 tree with
the centroid score to BFCT (its tree with the spread term): the spherical
tree, then the spread term, then the norm steps. It writes ``<name>.pdf`` (and
``.png``): the QPS against the target selectivity in one panel per dataset, one
line per step, and a gray line for the L2 reference. A point is filled when
its ``recall_tie`` reaches the target, hollow from 0.9 and hidden below, as in
the pipeline's figures. It also writes ``<name>_points.csv`` with every point
of the six trees and scores of each dataset (the two that are not steps, the
spread term on the L2 tree and the norm steps with the centroid score, have an
empty ``stage``) and of the L2 references, with the QPS over the step before
and over the first step, and the search counters.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from bfct_bench.bfct_params import flat_build, flat_search
from bfct_bench.config import load_experiment, load_paths
from bfct_bench.paper.common import (
    FIGURE_WIDTH,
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
    HOLLOW_FLOOR,
    draw_series,
    figure_points,
    format_axes,
    recall_handles,
    write_points,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The study's own module, next to this script.
import ip_trees

PARAM = "patience"
SCORE_KEY = "ip_score_coef"
# The two node scores: the plain inner product with the centroid (coefficient
# 0), and the score with BFCT's spread term (a coefficient above 0).
SCORES = ("centroid", "spread")

# The steps of the study, in the order the parts are added: (tree, score),
# legend label, color and marker. The spread term comes before the norm steps:
# alone, the norm steps slow the centroid score down, while each step of this
# order adds QPS (the study's README). The colors are those of the other ablation
# studies (stopping_rule, leaf_scan): steps of one sequential
# palette (ColorBrewer Blues), light to dark, so that the order in which the
# parts are added reads from the color: the darker, the more parts. The
# markers keep the steps apart in grayscale.
STAGES = {
    ("l2", "centroid"): ("L2 k-means tree", "#7fb9da", "o"),
    ("spherical", "centroid"): ("+ spherical k-means", "#3b8bc2", "s"),
    ("spherical", "spread"): ("+ spread term", "#0d57a1", "^"),
    ("capped", "spread"): ("+ norm steps (BFCT)", "#08306b", "D"),
}
# The name of each step in the points CSV, e.g. capped+spread.
STAGE_NAMES = {key: "+".join(key) for key in STAGES}
# The L2 reference: its stage in the points CSV, legend label, color and
# marker. Gray, outside the palette of the steps: it is no step of the inner
# product's design but the same problem solved by BFCT as L2.
REFERENCE_STAGE = "l2_metric"
REFERENCE_STYLE = ("BFCT as L2 (reference)", "#969696", "v")
# The metrics of the experiments: those of the steps, and that of the reference.
IP_METRIC, REFERENCE_METRIC = "ip", "l2"
# The panel title of each dataset (default: its name).
DATASET_TITLES = {"youtube_rgb1m": "YouTube-RGB (not normalized)", "arxiv2m": "arXiv (normalized)"}

# Search counters of stats.json written per query into the points CSV.
COUNTERS = ("visited_nodes", "visited_leaf_nodes", "pruned_nodes", "data_dists_count", "full_dists_count",
            "centroid_dists_count")
# Columns of results.csv copied into the points CSV as they are.
COST_COLUMNS = ("build_time_sec", "index_size_bytes", "search_rss_bytes")
# Fields of the runner's --version build object that must agree between the trees.
BUILD_IDENTITY = ("compiler", "cxx_flags", "build_type", "target_hash", "faiss_opt_level", "blas",
                  "node_test_thresholds")
# Besides them, the runner's index_env (--version) must agree: the SIMD level
# that faiss's dynamic dispatch picks and the BLAS library loaded at run time.
RUN_ENVIRONMENT = "index_env"

# Default width of the figure, in inches: the page, for the two panels of YouTube-RGB and arXiv.
DEFAULT_WIDTH = FIGURE_WIDTH

COLUMNS = ["dataset", "metric", "stage", "tree", "score", SCORE_KEY, "method_name", PARAM, "selectivity_target", "selectivity_realized",
           "reaches_target", "excluded", "recall", "recall_tie", "qps", "point", "qps_ratio", "qps_over_first",
           *(f"{c}_per_query" for c in COUNTERS), *COST_COLUMNS]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def method_scores(rows: list[dict[str, str]], methods: list[str], where: Path) -> dict[str, tuple[str, float]]:
    """The score (``centroid`` or ``spread``) and ``ip_score_coef`` of each method; raise if the methods
    differ in anything else, or are not one of each score."""

    scores: dict[str, tuple[str, float]] = {}
    shared: set[str] = set()
    for m in methods:
        mine = [r for r in rows if r["method_name"] == m and r["status"] == "ok"]
        searches = {json.dumps({k: v for k, v in flat_search(json.loads(r["search_params"])).items() if k != PARAM},
                               sort_keys=True) for r in mine}
        if len({r["build_params"] for r in mine}) != 1 or len(searches) != 1:
            raise ValueError(f"{where}: {m}: expected one build- and search-parameter set")
        search = json.loads(searches.pop())
        if SCORE_KEY not in search:
            raise ValueError(f"{where}: {m}: the search parameters have no {SCORE_KEY}")
        coef = float(search.pop(SCORE_KEY))
        scores[m] = ("spread" if coef > 0 else "centroid", coef)
        shared.add(json.dumps({"runner": mine[0]["runner"], "build": flat_build(json.loads(mine[0]["build_params"])),
                               "search": search}, sort_keys=True))
    if len(shared) > 1:
        raise ValueError(f"{where}: the methods differ in more than {SCORE_KEY}:\n  " + "\n  ".join(sorted(shared)))
    found = sorted(s for s, _ in scores.values())
    if found != sorted(SCORES):
        raise ValueError(f"{where}: expected one method with {SCORE_KEY} 0 and one above 0, got {scores}")
    return scores


def run_dir(directory: Path, method: str, value: int) -> Path:
    return directory / "methods" / method / "runs" / f"{PARAM}_{value}"


def runner_tree(version: dict[str, Any], where: Path) -> str:
    """The tree the runner of ``version`` was built with (``build.ip_tree``)."""

    tree = version["build"].get("ip_tree")
    if tree is None:
        raise ValueError(f"{where}: the runner reports no ip_tree (rebuild it)")
    if tree not in ip_trees.TREES:
        raise ValueError(f"{where}: the runner's tree {tree!r} is none of {list(ip_trees.TREES)}")
    return tree


def runner_identity(version: dict[str, Any]) -> dict[str, Any]:
    """What must agree between the runners of every chosen run: ``BUILD_IDENTITY`` and ``RUN_ENVIRONMENT``."""

    build = version["build"]
    return {**{k: build.get(k) for k in BUILD_IDENTITY}, RUN_ENVIRONMENT: version.get(RUN_ENVIRONMENT)}


def read_experiment(directory: Path) -> dict[str, Any]:
    """The experiment's ``experiment.yaml`` without its name."""

    raw = yaml.safe_load((directory / "experiment.yaml").read_text(encoding="utf-8"))
    raw.pop("name", None)
    return raw


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def dataset_metric(experiment: dict[str, Any], directory: Path) -> tuple[str, str]:
    """The dataset and the metric of an experiment's problem."""

    dataset = experiment.get("problem", {}).get("dataset") or {}
    if "name" not in dataset or dataset.get("metric") not in (IP_METRIC, REFERENCE_METRIC):
        raise ValueError(f"{directory}: the problem names no dataset with the metric {IP_METRIC} or {REFERENCE_METRIC}")
    return dataset["name"], dataset["metric"]


def problem_but_metric(experiment: dict[str, Any]) -> str:
    """The experiment's problem without the metric of its dataset, as a canonical string."""

    problem = json.loads(canonical(experiment["problem"]))
    problem["dataset"].pop("metric")
    return canonical(problem)


def load_experiment_points(directory: Path, reference: bool = False
                           ) -> tuple[str, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """The tree, the selection, the runner identity and the points of one experiment directory.

    Every chosen run must have been made by runners of one tree with one
    identity: a run measured again with a rebuilt runner, or on a machine whose
    dispatch picks other SIMD code, would otherwise mix runners in the figure.
    With ``reference``, the experiment is an L2 reference: one method, of no
    node score of the inner product.
    """

    results = directory / "results"
    selection = read_json(results / "selection.json")
    if any(e.get("param") != PARAM for e in selection["methods"]):
        raise ValueError(f"{results}: every method must tune {PARAM}")
    points = figure_points(results / "results.csv", selection)
    if not points:
        raise ValueError(f"{results}: no method has a chosen value")
    with (results / "results.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    methods = list(dict.fromkeys(p["method_name"] for p in points))
    if reference:
        if len(methods) != 1:
            raise ValueError(f"{results}: an L2 reference has one method, got {methods}")
        scores = {methods[0]: ("", "")}
    else:
        scores = method_scores(rows, methods, results)
    runs = {(r["method_name"], r["workload_id"], flat_search(json.loads(r["search_params"])).get(PARAM)): r
            for r in rows if r["status"] == "ok"}
    trees: dict[str, Path] = {}
    identities: dict[str, tuple[Path, dict[str, Any]]] = {}
    out = []
    for p in points:
        run = run_dir(directory, p["method_name"], p["value"])
        version = read_json(run / "run_info.json")["runner"]["version"]
        trees[runner_tree(version, run)] = run
        identity = runner_identity(version)
        identities.setdefault(json.dumps(identity, sort_keys=True), (run, identity))
        if version["build"].get("profile_phases"):
            raise ValueError(f"{run}: the runner times the search phases, which inflates the latency")
        row = runs[(p["method_name"], p["workload_id"], p["value"])]
        search = run / "search" / row["checkpoint_id"] / "0"
        stats = read_json(search / "stats.json")
        queries = stats["searched_queries"]
        if not queries:
            raise ValueError(f"{search}: no searched queries")
        score, coef = scores[p["method_name"]]
        out.append({
            "method_name": p["method_name"], "score": score, SCORE_KEY: coef, PARAM: p["value"],
            **{k: p[k] for k in ("selectivity_target", "selectivity_realized", "reaches_target", "excluded",
                                 "recall", "recall_tie", "qps", "point")},
            **{f"{c}_per_query": stats["sum"][c] / queries if c in stats["sum"] else "" for c in COUNTERS},
            **{k: row.get(k, "") for k in COST_COLUMNS},
        })
    if len(trees) != 1:
        raise ValueError(f"{directory}: the chosen runs were made by the runners of several trees: "
                         + ", ".join(f"{t} ({r})" for t, r in trees.items()))
    if len(identities) != 1:
        raise ValueError(f"{directory}: the chosen runs were made by runners of several builds or run environments: "
                         + "; ".join(f"{run} ({identity})" for identity, (run, _) in identities.items()))
    tree = next(iter(trees))
    for p in out:
        p["tree"] = tree
        p["stage"] = REFERENCE_STAGE if reference else STAGE_NAMES.get((tree, p["score"]), "")
    return tree, selection, next(iter(identities.values()))[1], out


def stage_key(p: dict[str, Any]) -> tuple[str, str] | str:
    """The step of a point (its key in ``STAGES``), ``REFERENCE_STAGE``, or ``""`` for no step."""

    if p["stage"] == REFERENCE_STAGE:
        return REFERENCE_STAGE
    key = (p["tree"], p["score"])
    return key if key in STAGES else ""


def add_ratios(points: list[dict[str, Any]]) -> None:
    """``qps_ratio`` (over the step before, in ``STAGES``) and ``qps_over_first`` (over the first step)
    of each point of a step, at the same dataset and target selectivity; empty for the first step, and
    for the points that are no step. The ``qps_ratio`` of the L2 reference is over the last step (BFCT
    with the inner product) of its dataset."""

    order = list(STAGES)
    by_key = {(p["dataset"], stage_key(p), p["selectivity_target"]): p for p in points}
    for p in points:
        key = stage_key(p)
        if key == "":
            p["qps_ratio"] = p["qps_over_first"] = ""
            continue
        if key == REFERENCE_STAGE:
            prev_key = order[-1]
        else:
            i = order.index(key)
            prev_key = order[i - 1] if i > 0 else None
        prev = by_key.get((p["dataset"], prev_key, p["selectivity_target"])) if prev_key else None
        p["qps_ratio"] = "" if prev is None else p["qps"] / prev["qps"]
        first = by_key.get((p["dataset"], order[0], p["selectivity_target"]))
        p["qps_over_first"] = "" if first is None else p["qps"] / first["qps"]


def load_points(directories: list[Path]) -> tuple[float, list[str], list[dict[str, Any]]]:
    """The tuning target, the datasets (in the order they first come) and the points of the experiment
    directories, checked as the module says."""

    if not directories:
        raise ValueError("no experiment directory")
    # dataset -> tree -> (directory, experiment, selection, identity, points); dataset -> reference.
    loaded: dict[str, dict[str, tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], list]]] = {}
    references: dict[str, tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], list]] = {}
    for directory in directories:
        experiment = read_experiment(directory)
        dataset, metric = dataset_metric(experiment, directory)
        loaded.setdefault(dataset, {})
        tree, selection, identity, points = load_experiment_points(directory, reference=metric == REFERENCE_METRIC)
        for p in points:
            p["dataset"], p["metric"] = dataset, metric
        entry = (directory, experiment, selection, identity, points)
        if metric == REFERENCE_METRIC:
            if dataset in references:
                raise ValueError(f"{directory} and {references[dataset][0]} are both L2 references of {dataset}")
            if tree != ip_trees.DEFAULT_TREE:
                raise ValueError(f"{directory}: an L2 reference must be run with the default build "
                                 f"(tree {ip_trees.DEFAULT_TREE}), not {tree}")
            references[dataset] = entry
            continue
        if tree in loaded[dataset]:
            raise ValueError(f"{directory} and {loaded[dataset][tree][0]} are both tree {tree} of {dataset}")
        loaded[dataset][tree] = entry
    datasets = list(loaded)
    for dataset in datasets:
        missing = [t for t in ip_trees.TREES if t not in loaded[dataset]]
        if missing:
            raise ValueError(f"no experiment of {dataset} with the trees {missing}")
    first = loaded[datasets[0]][ip_trees.DEFAULT_TREE]
    for dataset in datasets:
        reference = loaded[dataset][ip_trees.DEFAULT_TREE]
        entries = list(loaded[dataset].values()) + ([references[dataset]] if dataset in references else [])
        for directory, experiment, selection, identity, _points in entries:
            if experiment["problem"]["dataset"]["metric"] == IP_METRIC:
                if canonical(experiment) != canonical(reference[1]):
                    raise ValueError(f"{directory} and {reference[0]} differ in more than their names")
            elif problem_but_metric(experiment) != problem_but_metric(reference[1]) \
                    or canonical(experiment.get("tuning")) != canonical(reference[1].get("tuning")):
                raise ValueError(f"{directory}: the problem or tuning of an L2 reference differ from {reference[0]} "
                                 "in more than the metric")
            for key, value in identity.items():
                if value != first[3][key]:
                    raise ValueError(f"the runners of {directory} and {first[0]} differ in {key}: "
                                     f"{value!r} / {first[3][key]!r}")
            if (selection["target"], selection["metric"]) != (first[2]["target"], first[2]["metric"]):
                raise ValueError(f"{directory}: another tuning target than {first[0]}")
        for key in ("methods", "tuning"):
            if canonical(reference[1].get(key)) != canonical(first[1].get(key)):
                raise ValueError(f"{reference[0]} and {first[0]} differ in their {key}")
    points = [p for d in datasets for t in ip_trees.TREES for p in loaded[d][t][4]]
    points += [p for d in datasets if d in references for p in references[d][4]]
    add_ratios(points)
    order = [(t, s) for t in ip_trees.TREES for s in SCORES] + [(ip_trees.DEFAULT_TREE, "")]
    points.sort(key=lambda p: (datasets.index(p["dataset"]), p["metric"] == REFERENCE_METRIC,
                               order.index((p["tree"], p["score"])), p["selectivity_target"]))
    return first[2]["target"], datasets, points


def plain_log_y(ax: Any) -> None:
    """Label the log y axis with plain numbers (``2000``, ``0.8``) instead of matplotlib's ``2 x 10^3``.

    An axis of at most a decade and a half is labelled on the ticks
    of mantissa 1, 2, 3 and 5, so that it has more than one label; a wider one
    on those of 1 and 3 only, so that the labels do not overlap. Call it after
    the data are drawn.
    """

    import math

    from matplotlib.ticker import FuncFormatter

    low, high = ax.get_ylim()
    mantissas = (1, 2, 3, 5) if math.log10(high / low) <= 1.5 else (1, 3)

    def plain_label(v: float, _pos: int) -> str:
        if v <= 0:  # no tick of a log axis, but log10 would fail on it
            return ""
        mantissa = v / 10 ** math.floor(math.log10(v) + 1e-9)
        return f"{v:g}" if any(math.isclose(mantissa, m) for m in mantissas) else ""

    plain = FuncFormatter(plain_label)
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(plain)


def draw(points: list[dict[str, Any]], datasets: list[str], target: float, stem: Path, width: float) -> Path:
    """The QPS against selectivity in one panel per dataset, one line per step of ``STAGES`` and one for
    the L2 reference of a dataset that has one."""

    from matplotlib.lines import Line2D

    fig, axes = panel_row(len(datasets), width=width)
    lines = [(key, *style) for key, style in STAGES.items()] + [(REFERENCE_STAGE, *REFERENCE_STYLE)]
    for ax, dataset in zip(axes, datasets, strict=True):
        drawn = [p for p in points if p["dataset"] == dataset and stage_key(p) != ""]
        unseen = []  # labels of the lines with no drawn point
        for key, label, color, marker in lines:
            series = sorted((p for p in drawn if stage_key(p) == key), key=lambda p: p["selectivity_target"])
            if not series:
                continue
            st = {"color": color, "marker": marker, "markersize": MARKER_SIZE, "linewidth": 1.2, "zorder": 2}
            draw_series(ax, [p["selectivity_target"] for p in series], [p["qps"] for p in series],
                        [p["point"] for p in series], st)
            if all(p["point"] == "hidden" for p in series):
                unseen.append(label)
        if unseen:
            # A line whose recall is below the hollow floor everywhere draws nothing; say so in the panel.
            ax.text(0.03, 0.03, "\n".join(f"{label}: recall < {HOLLOW_FLOOR:g}" for label in unseen),
                    transform=ax.transAxes, fontsize=SMALL_SIZE, ha="left", va="bottom")
        format_axes(ax, drawn)
        plain_log_y(ax)
        ax.tick_params(which="both", labelsize=SMALL_SIZE)
        ax.tick_params(axis="x", labelrotation=90)
        ax.set_title(DATASET_TITLES.get(dataset, dataset), fontsize=LABEL_SIZE, pad=TITLE_PAD)
    shown = [line for line in lines if line[0] != REFERENCE_STAGE or any(stage_key(p) == REFERENCE_STAGE
                                                                          for p in points)]
    handles = [Line2D([], [], color=color, marker=marker, markersize=MARKER_SIZE, linewidth=1.2, label=label)
               for _key, label, color, marker in shown]
    legend = legend_handles(handles, recall_handles(target, MARKER_SIZE), rows=LEGEND_ROWS)
    return finish(fig, legend, "Selectivity", "QPS", stem, rows=LEGEND_ROWS)


def plot_ip_design(directories: list[Path], out_dir: Path, name: str, width: float = DEFAULT_WIDTH) -> Path:
    """Write the figure and the points CSV of the experiment directories; return the PDF path."""

    target, datasets, points = load_points(directories)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_points(out_dir / f"{name}_points.csv", [{k: p[k] for k in COLUMNS} for p in points], COLUMNS)
    return draw(points, datasets, target, out_dir / name, width)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--experiment", type=Path, nargs="+", help="the study's experiment YAMLs (panels in the order of their datasets)")
    source.add_argument("--dir", type=Path, nargs="+", help="experiment directories (results/ and methods/)")
    parser.add_argument("--paths", type=Path,
                        help="the study's paths.yaml (<work>/ablation/ip_design/paths.yaml, written by run.sh), "
                             "whose work holds the experiment directories; required with --experiment")
    parser.add_argument("--out", type=Path,
                        help="output directory (default with --experiment: <work>/paper of --paths)")
    parser.add_argument("--name", default="ip_design", help="file name stem (default: ip_design)")
    parser.add_argument("--width", type=float, default=DEFAULT_WIDTH,
                        help=f"figure width in inches (default: {DEFAULT_WIDTH})")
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
        pdf = plot_ip_design(directories, out, args.name, args.width)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
