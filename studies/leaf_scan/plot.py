"""Leaf scan: QPS at the target recall of BFCT's leaf scans, added one part at a time, on three experiments (README.md).

Usage (from the repository root):

    uv run python studies/leaf_scan/plot.py --paths <study paths.yaml> [--experiment <yaml> ...]
        [--out <dir>] [--name <name>] [--width <inches>]
    uv run python studies/leaf_scan/plot.py --dir <experiment dir> ... --out <dir> [--name <name>]

The inputs are the directories of the finished experiments, one panel each in
the order given: ``<work>/<experiment>`` of the study's paths.yaml with
``--experiment`` (default: the three experiments of ``EXPERIMENTS``, in the
order of run.sh; the paths.yaml is ``<work>/ablation/leaf_scan/paths.yaml``
that run.sh writes, studies/study_paths.py), or the directories given to
``--dir``. The script reads, from each, ``experiment.yaml`` (the dataset and
metric of the panel title), ``results/`` (``results.csv``,
``selection.json``) and the ``summary.json`` and ``stats.json`` of each chosen
run under ``methods/``. The points are those of the experiment's own QPS figure
(``bfct_bench.plot.figure_points``): every selectivity at the value chosen for
each method, the smallest that reaches the tuning target at every selectivity.

Each method is one leaf scan (``VARIANTS``), read from its build and search
parameters as the runner resolves them for the dataset's dimension
(``resolve_scan``: ``auto`` values follow BFCT's rule, and a missing
``partial_reject`` is ``auto``): ``float32`` (``leaf_codec: none``), ``sq8``
(``leaf_codec: sq8`` with reranking), ``partial`` (``sq8`` with partial norms
and the rejection, no rotation) and ``rotation`` (the same with a rotation).
The resolved rotation and rejection must be those of the runs (a rotation in
``index_stats.rotation_bytes`` of ``summary.json``, the rejection in
``full_dists_count`` of ``stats.json``). In each experiment, the methods must
differ in nothing else, the two partial scans must agree in the resolved
``partial_dims`` and in ``partial_z``, and every variant must be there exactly
once, or the script stops.

It writes two figures in the layout of the paper figures
(``bfct_bench.paper.common``), each one row of one panel per experiment with
one line per variant against the target selectivity (``FIGURES``):
``<name>.pdf`` (and ``.png``) of the QPS, and ``<name>_speedup.pdf`` of the
QPS over that of ``float32`` at the same selectivity. The variants are colored
by the steps of one sequential palette, light to dark in the order the parts
are added, as in the stopping_rule study. A point is
filled when its ``recall_tie`` reaches the target, hollow from 0.9, and hidden
below, as in the pipeline's figures; a variant hidden at every selectivity of a
panel is named in a note inside it. It also writes ``<name>_points.csv`` with
every point, its search counters (with ``full_dists_count``, the rows scored
on every dimension, for the partial scans), the run's costs (build time, index
size, search memory), and its QPS relative to the previous variant and to
``float32`` of the same experiment and selectivity.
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
from bfct_bench.search_param import get_param

STUDY_DIR = Path(__file__).resolve().parent
# The experiments of the study in the order of the panels (that of run.sh).
EXPERIMENTS = ("sift1m_leaf_scan.yaml", "youtube_rgb1m_leaf_scan.yaml", "youtube_rgb1m_ip_leaf_scan.yaml")

# The build and search parameters that make the leaf scan (docs/methods.md);
# the methods of one experiment must agree on every other parameter.
BUILD_KEYS = ("leaf_codec", "rotation", "rotation_seed", "partial_dims")
SEARCH_KEYS = ("partial_reject", "partial_z")
# Only the SQ8 scan reranks, so float32 leaves rerank_k out (the runner rejects it
# there): it is compared among the SQ8 methods only.
RERANK_KEY = "rerank_k"
# The leaf scans in the order the parts are added, with their legend label,
# color and marker. The colors are those of the
# stopping_rule study: steps of one sequential palette (ColorBrewer Blues),
# light to dark, so that the order in which the parts are added reads from the
# color: the darker, the more parts. The markers keep the variants apart in grayscale.
VARIANTS = {
    "float32": ("float32", "#7fb9da", "o"),
    "sq8": ("+ SQ8 + rerank", "#3b8bc2", "s"),
    "partial": ("+ partial reject", "#0d57a1", "^"),
    "rotation": ("+ rotation", "#08306b", "D"),
}
# Panel titles of the datasets (the dataset name of experiment.yaml otherwise).
DATASET_TITLES = {"sift1m": "SIFT1M", "youtube_rgb1m": "YouTube-RGB"}
# The vector dimension of each dataset, which the auto values of the leaf scan depend on (resolve_scan).
DIMS = {"sift1m": 128, "youtube_rgb1m": 1024}
# BFCT's rule for the auto values (faiss/impl/bfct/PartialRejection.h, docs/methods.md): partial norms
# only for SQ8 leaves and an index dimension (after the rotation and its padding) of at least AUTO_MIN_DIM,
# with a quarter of it rounded down to a multiple of AUTO_ALIGN.
AUTO_MIN_DIM = 256
AUTO_ALIGN = 16

# Columns of results.csv copied into the points CSV as they are (empty when the run has none).
COST_COLUMNS = ("build_time_sec", "index_size_bytes", "search_rss_bytes")
# Counters of stats.json written per query into the points CSV, as <counter>_per_query.
# full_dists_count is only in the stats of a search with partial_reject (empty otherwise).
COUNTERS = ("visited_nodes", "visited_leaf_nodes", "pruned_nodes", "data_dists_count", "full_dists_count",
            "centroid_dists_count")

COLUMNS = ["dataset", "metric", "method_name", "variant", "leaf_codec", "rotation", "partial_dims", "partial_z",
           "param", "value", "selectivity_target", "selectivity_realized", "reaches_target", "tuning_capped",
           "excluded", "recall", "recall_tie", "qps", "point", "qps_ratio", "qps_over_float32",
           *(f"{c}_per_query" for c in COUNTERS), "full_dists_share", *COST_COLUMNS]

# The figures: file name suffix, plotted column of the points, y label.
FIGURES = (("", "qps", "QPS"),
           ("_speedup", "qps_over_float32", "QPS over float32"))


def resolve_scan(build: dict[str, Any], search: dict[str, Any], dim: int) -> dict[str, Any]:
    """The leaf scan the runner makes of ``build`` and ``search`` for vectors of ``dim`` dimensions.

    Returns the resolved ``rotation`` (none, hadamard or dense), ``partial_dims``
    (an int, 0 for none) and whether the searches reject (``rejects``), as the
    runner's parse_build and BFCT's bfct_partial_reject_applies do
    (docs/methods.md): ``rotation: auto`` is BFCT's choice (Hadamard for a
    power of 2, dense otherwise) when the index keeps partial norms and none
    otherwise; ``partial_dims: auto`` keeps them for SQ8 and an index dimension
    (the rotated one, padded by Hadamard) of at least ``AUTO_MIN_DIM``;
    ``partial_reject`` is ``auto`` when missing and then rejects with partial
    norms unless ``exact_leaf_scan``. A missing key is BFCT's default. The runs
    are checked against it (``check_runs``), so that a change of the rule shows.
    """

    def padded(n: int) -> int:
        return 1 << (n - 1).bit_length()

    sq8 = build.get("leaf_codec", "sq8") == "sq8"
    rotation = build.get("rotation", "auto")
    candidate = rotation if rotation != "auto" else "hadamard" if padded(dim) == dim else "dense"
    rotated_dim = padded(dim) if candidate == "hadamard" else dim
    dims = build.get("partial_dims", "auto")
    with_partial = sq8 and rotated_dim >= AUTO_MIN_DIM if dims == "auto" else int(dims) > 0
    if rotation == "auto" and not with_partial:
        candidate = "none"
    index_dim = rotated_dim if candidate != "none" else dim
    if dims == "auto":
        dims = index_dim // (4 * AUTO_ALIGN) * AUTO_ALIGN if with_partial else 0
    reject = search.get("partial_reject", "auto")
    rejects = reject is True or (reject == "auto" and sq8 and int(dims) > 0
                                 and not search.get("exact_leaf_scan", False))
    return {"rotation": candidate, "partial_dims": int(dims), "rejects": rejects}


def variant_of(build: dict[str, Any], search: dict[str, Any], dim: int) -> str:
    """The leaf scan of the build parameters ``build`` and search parameters ``search`` for ``dim`` dimensions."""

    codec = build.get("leaf_codec", "sq8")
    scan = resolve_scan(build, search, dim)
    rotated, partial_dims, reject = scan["rotation"] != "none", scan["partial_dims"] > 0, scan["rejects"]
    if codec == "none":
        if rotated or partial_dims or reject:
            raise ValueError(f"leaf_codec none with a rotation or partial rejection is not a variant of the study: "
                             f"{build} {search}")
        return "float32"
    if codec != "sq8":
        raise ValueError(f"the leaf codec {codec!r} is neither none nor sq8")
    if partial_dims != reject:
        raise ValueError(f"partial_dims without partial_reject (or the reverse) is not a variant of the study: "
                         f"{build} {search} (resolved for {dim} dimensions: {scan})")
    if not reject:
        if rotated:
            raise ValueError(f"a rotation without partial rejection is not a variant of the study: {build}")
        return "sq8"
    return "rotation" if rotated else "partial"


def experiment_title(directory: Path) -> tuple[str, str]:
    """The dataset name and metric of the experiment directory ``directory`` (its ``experiment.yaml``)."""

    experiment = yaml.safe_load((directory / "experiment.yaml").read_text(encoding="utf-8"))
    dataset = experiment["problem"]["dataset"]
    return dataset["name"], dataset["metric"]


def method_variants(rows: list[dict[str, str]], params: dict[str, str], dim: int,
                    resolved: dict[str, tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, tuple[str, dict[str, Any]]]:
    """The variant and its leaf-scan parameters of each method; raise if the methods do not isolate the leaf scan.

    Every ``ok`` row of a method must have the same build parameters and, but
    for the tuned parameter, the same search parameters. Across methods, the
    build parameters without ``BUILD_KEYS``, the search parameters without
    ``SEARCH_KEYS``, the tuned parameter and the runner must be equal, the two
    partial scans must agree in ``partial_dims`` and ``partial_z``, and every
    variant of ``VARIANTS`` must be there exactly once. The variant is read
    from the parameters with the run's resolved values of ``resolved``
    (``bfct_params.method_resolved``) laid over them, so that a key left out is
    the default the run used; the comparisons use the parameters as the
    methods write them.
    """

    variants: dict[str, tuple[str, dict[str, Any]]] = {}
    shared: set[str] = set()
    reranks: dict[str, Any] = {}  # rerank_k of each SQ8 method (None: not set)
    for m, param in params.items():
        mine = [r for r in rows if r["method_name"] == m and r["status"] == "ok"]
        searches = {json.dumps({k: v for k, v in flat_search(json.loads(r["search_params"])).items() if k != param},
                               sort_keys=True) for r in mine}
        if len({r["build_params"] for r in mine}) != 1 or len(searches) != 1:
            raise ValueError(f"{m}: expected one build- and search-parameter set in results.csv")
        build, search = flat_build(json.loads(mine[0]["build_params"])), json.loads(searches.pop())
        ran_build, ran_search = with_resolved(build, search, resolved[m])
        variant = variant_of(ran_build, ran_search, dim)
        scan = resolve_scan(ran_build, ran_search, dim)
        partial = variant in ("partial", "rotation")
        # The resolved values, which check_runs compares with the runs (rejects is not a CSV column).
        variants[m] = (variant, {"leaf_codec": ran_build["leaf_codec"], "rotation": scan["rotation"],
                                 "partial_dims": scan["partial_dims"] if partial else "",
                                 "partial_z": ran_search.get("partial_z", "") if partial else "",
                                 "rejects": scan["rejects"]})
        shared.add(json.dumps({"runner": mine[0]["runner"], "param": param,
                               "build": {k: v for k, v in build.items() if k not in BUILD_KEYS},
                               "search": {k: v for k, v in search.items()
                                          if k not in SEARCH_KEYS and k != RERANK_KEY}},
                              sort_keys=True))
        if ran_build["leaf_codec"] == "sq8":
            reranks[m] = search.get(RERANK_KEY)
    if len(shared) > 1:
        raise ValueError("the methods differ in more than the leaf scan:\n  " + "\n  ".join(sorted(shared)))
    if len(set(reranks.values())) > 1:
        raise ValueError(f"the methods differ in more than the leaf scan: rerank_k of the SQ8 scans {reranks}")
    partial = {m: (p["partial_dims"], p["partial_z"]) for m, (v, p) in variants.items()
               if v in ("partial", "rotation")}
    if len(set(partial.values())) > 1:
        raise ValueError(f"the methods differ in more than the leaf scan: partial_dims and partial_z of the "
                         f"partial scans {partial}")
    found = [v for v, _ in variants.values()]
    for variant in VARIANTS:
        if found.count(variant) != 1:
            raise ValueError(f"expected one method with the leaf scan {variant}, got {found.count(variant)}: "
                             f"{variants}")
    return variants


def check_runs(directory: Path, method: str, param: str, value: int, scan: dict[str, Any],
               stats: dict[str, Any]) -> None:
    """Raise if the run of ``method`` at ``param = value`` is not the resolved leaf scan ``scan``.

    The rotation shows in ``index_stats.rotation_bytes`` of the run's
    ``summary.json`` (0 without one), the rejection in ``full_dists_count`` of
    its ``stats.json`` ``stats`` (only a rejecting search counts it).
    """

    summary = directory / "methods" / method / "runs" / f"{param}_{value}" / "summary.json"
    rotated = json.loads(summary.read_text(encoding="utf-8"))["index_stats"]["rotation_bytes"] > 0
    rejects = "full_dists_count" in stats["sum"]
    if (rotated, rejects) != (scan["rotation"] != "none", scan["rejects"]):
        raise ValueError(f"{method}: the run (rotation {rotated}, rejection {rejects}) is not the leaf scan "
                         f"resolved from its parameters {scan}; resolve_scan differs from the runner")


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


def add_ratios(points: list[dict[str, Any]]) -> None:
    """Set ``qps_ratio`` (over the previous variant in ``VARIANTS``) and ``qps_over_float32`` of each point.

    Both compare the points of one experiment at the same workload; a ratio is
    empty for the first variant (``qps_ratio``), or when that point is missing.
    """

    order = list(VARIANTS)
    by_key = {(p["variant"], p["workload_id"]): p for p in points}
    for p in points:
        i = order.index(p["variant"])
        prev = by_key.get((order[i - 1], p["workload_id"])) if i > 0 else None
        p["qps_ratio"] = "" if prev is None else p["qps"] / prev["qps"]
        base = by_key.get((order[0], p["workload_id"]))
        p["qps_over_float32"] = "" if base is None else p["qps"] / base["qps"]


def load_points(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The selection and the points of the experiment directory ``directory``, with variants, counters and costs."""

    dataset, metric = experiment_title(directory)
    if dataset not in DIMS:
        raise ValueError(f"{directory}: no dimension known for the dataset {dataset!r}")
    results = directory / "results"
    selection = json.loads((results / "selection.json").read_text(encoding="utf-8"))
    points = figure_points(results / "results.csv", selection)
    if not points:
        raise ValueError(f"{results}: no method has a chosen value")
    with (results / "results.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    params = {p["method_name"]: p["param"] for p in points}
    variants = method_variants(rows, params, DIMS[dataset], method_resolved(directory, rows, params))
    # The row of each point, for its checkpoint and costs: figure_points takes the row at the chosen value.
    runs = {(r["method_name"], r["workload_id"], get_param(json.loads(r["search_params"]), params[r["method_name"]])): r
            for r in rows if r["status"] == "ok" and r["method_name"] in params}
    out = []
    for p in points:
        m, param = p["method_name"], p["param"]
        run = runs[(m, p["workload_id"], p["value"])]
        stats = search_stats(directory, m, param, p["value"], run["checkpoint_id"])
        queries = stats["searched_queries"]
        variant, scan = variants[m]
        check_runs(directory, m, param, p["value"], scan, stats)
        scan = {k: v for k, v in scan.items() if k != "rejects"}
        per_query = {f"{c}_per_query": stats["sum"][c] / queries if c in stats["sum"] else "" for c in COUNTERS}
        full = per_query["full_dists_count_per_query"]
        dists = per_query["data_dists_count_per_query"]
        # workload_id pairs the points of the variants; it is not written to the CSV.
        out.append({**{k: p[k] for k in COLUMNS if k in p}, "workload_id": p["workload_id"], "dataset": dataset,
                    "metric": metric, "variant": variant, **scan, **per_query,
                    "full_dists_share": full / dists if full != "" and dists else "",
                    **{k: run.get(k, "") for k in COST_COLUMNS}})
    add_ratios(out)
    order = list(VARIANTS)
    out.sort(key=lambda p: (order.index(p["variant"]), p["selectivity_target"]))
    return selection, out


def load_experiments(directories: list[Path]) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """The shared selection and the points of each experiment directory; raise if they are not comparable.

    The experiments must share the tuning target and metric, and differ in
    their dataset or metric (one panel each).
    """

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


def panel_title(points: list[dict[str, Any]]) -> str:
    """``<dataset> (<metric>)`` of the points of one experiment, e.g. ``SIFT1M (L2)``."""

    dataset, metric = points[0]["dataset"], points[0]["metric"]
    return f"{DATASET_TITLES.get(dataset, dataset)} ({metric.upper()})"


def draw(experiments: list[list[dict[str, Any]]], column: str, ylabel: str, target: float, stem: Path,
         width: float) -> Path:
    """One row of panels of ``column`` against selectivity, one per experiment and one line per variant."""

    from matplotlib.lines import Line2D

    fig, axes = panel_row(len(experiments), width=width)
    for ax, points in zip(axes, experiments):
        unseen = []  # labels of the variants with no drawn point in this panel
        for variant, (label, color, marker) in VARIANTS.items():
            series = sorted((p for p in points if p["variant"] == variant and p[column] != ""),
                            key=lambda p: p["selectivity_target"])
            st = {"color": color, "marker": marker, "markersize": MARKER_SIZE, "linewidth": 1.2, "zorder": 2}
            draw_series(ax, [p["selectivity_target"] for p in series], [p[column] for p in series],
                        [p["point"] for p in series], st)
            if all(p["point"] == "hidden" for p in series):
                unseen.append(label)
        if unseen:
            # A variant whose recall is below the hollow floor everywhere draws nothing; say so in the panel.
            ax.text(0.03, 0.03, "\n".join(f"{label}: recall < {HOLLOW_FLOOR:g}" for label in unseen),
                    transform=ax.transAxes, fontsize=SMALL_SIZE, ha="left", va="bottom")
        format_axes(ax, points)
        ax.tick_params(which="both", labelsize=SMALL_SIZE)
        ax.tick_params(axis="x", labelrotation=90)
        ax.set_title(panel_title(points), fontsize=LABEL_SIZE, pad=TITLE_PAD)
    handles = [Line2D([], [], color=color, marker=marker, markersize=MARKER_SIZE, linewidth=1.2, label=label)
               for label, color, marker in VARIANTS.values()]
    legend = legend_handles(handles, recall_handles(target, MARKER_SIZE), rows=LEGEND_ROWS)
    return finish(fig, legend, "Selectivity", ylabel, stem, rows=LEGEND_ROWS)


def plot_leaf_scan(directories: list[Path], out_dir: Path, name: str, width: float = FIGURE_WIDTH) -> list[Path]:
    """Write the figures and the points CSV of the experiment directories; return the PDF paths."""

    selection, experiments = load_experiments(directories)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_points(out_dir / f"{name}_points.csv",
                 [{k: p[k] for k in COLUMNS} for points in experiments for p in points], COLUMNS)
    return [draw(experiments, column, ylabel, selection["target"], out_dir / f"{name}{suffix}", width)
            for suffix, column, ylabel in FIGURES]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--experiment", type=Path, nargs="+",
                        help="the study's experiment YAMLs, one panel each (default: the three of the study)")
    source.add_argument("--dir", type=Path, nargs="+", help="experiment directories (experiment.yaml, results/ "
                        "and methods/), one panel each")
    parser.add_argument("--paths", type=Path,
                        help="the study's paths.yaml (<work>/ablation/leaf_scan/paths.yaml, written by run.sh), "
                             "whose work holds the experiment directories; required with the experiments")
    parser.add_argument("--out", type=Path,
                        help="output directory (default with experiments: <work>/paper of --paths)")
    parser.add_argument("--name", default="leaf_scan", help="file name stem (default: leaf_scan)")
    parser.add_argument("--width", type=float, default=FIGURE_WIDTH,
                        help=f"figure width in inches (default: {FIGURE_WIDTH}, the width of the page)")
    args = parser.parse_args(argv)
    if args.dir is not None:
        if args.out is None:
            parser.error("--out is required with --dir")
        directories, out = args.dir, args.out
    else:
        experiments = args.experiment or [STUDY_DIR / e for e in EXPERIMENTS]
        if args.paths is None:
            parser.error("--paths (the study's paths.yaml) is required with the experiments")
        work = load_paths(args.paths).work
        directories = [load_experiment(e).work_dir(work) for e in experiments]
        # The study's work directory holds its experiments and its figures.
        out = args.out or work / "paper"
    try:
        pdfs = plot_leaf_scan(directories, out, args.name, args.width)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for pdf in pdfs:
        print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
