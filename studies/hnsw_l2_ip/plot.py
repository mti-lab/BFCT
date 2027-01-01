"""hnsw_l2_ip: draw the figures of the study from the tables of measure.py (README.md).

Usage (from the repository root):

    uv run python studies/hnsw_l2_ip/plot.py --paths <study paths.yaml> [--out <dir>] [--width <inches>]
        [--panel-width <inches>]
    uv run python studies/hnsw_l2_ip/plot.py --dir <analysis dir> --out <dir>

The input is ``<work>/analysis`` of the study's paths.yaml (``--paths``), or
the directory given to ``--dir``. The figures go to ``<work>/paper``
(``--out``), in the layout of the paper figures (``bfct_bench.paper.common``):

Each of (a) to (d) is a figure of its own, one square panel ``--panel-width``
inches wide (default: one column), with its legend below. The selectivity is
drawn in percent.

- ``hnsw_l2_ip_gt_norm.pdf`` (and ``.png``), (a): the norm percentile of the
  GT in each query's matching set against the selectivity (median over the
  queries, with the interquartile range).
- ``hnsw_l2_ip_outdegree.pdf``, (b): the share (%) of points with at least a
  given layer-0 out-degree, with a line at 50%: where a curve crosses it is
  the median out-degree.
- ``hnsw_l2_ip_indegree.pdf``, (c): the mean layer-0 in-degree of each norm
  decile.
- ``hnsw_l2_ip_ceiling.pdf``, (d): the recall ceiling (the share of the GT
  that layer 0 reaches from the upper layers) against the selectivity, with
  the recall of the largest ef. Both are over the searched queries, so that
  the recall stays at or below the ceiling.
- ``hnsw_l2_ip_norms.pdf``, the norm distribution of the base vectors, two
  square panels each ``--panel-width`` inches wide: the density against the
  norm, and the cumulative share (%) against the norm relative to the mean
  norm, each with a line at the mean.

One more figure, ``--width`` inches wide (default: two columns):

- ``hnsw_l2_ip_search.pdf``, one panel per selectivity of
  ``SEARCH_SELECTIVITIES``: the mean recall against the mean distance
  computations per query (ndis) over the ef grid, with each metric's recall
  ceiling of the searched queries.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from bfct_bench.config import load_paths
from bfct_bench.paper.common import (
    COLUMN_WIDTH,
    FIGURE_WIDTH,
    LABEL_SIZE,
    MARKER_SIZE,
    SMALL_SIZE,
    TITLE_PAD,
    finish,
    panel_row,
)

# The metrics with their legend label, color and marker (ColorBrewer Dark2:
# apart from the method colors of the pipeline's figures).
METRICS = {"l2": ("L2", "#d95f02", "o"), "ip": ("IP", "#1b9e77", "s")}
# The selectivities of the search figure, one panel each.
SEARCH_SELECTIVITIES = (0.001, 0.01, 0.1, 1.0)
# The height over the width of the plot area of the single-panel figures and the norm figure (square).
ASPECT = 1.0
# Reference lines (the median of the out-degree figure, the mean norm).
REFERENCE_COLOR = "#7f7f7f"
# The base vectors of the norm figure, one dataset for both metrics (Dark2, apart from the metrics).
NORM_COLOR = "#7570b3"
# The line width of the norm figure (one curve per panel, drawn thicker than the metrics' lines).
NORM_LINE_WIDTH = 2.0
REQUIRED = ("norms.csv", "gt_summary.csv", "outdegree.csv", "graph_by_norm.csv", "ceiling.csv", "search_summary.csv")


def read_csv(path: Path) -> list[dict[str, Any]]:
    """The rows of ``path``, with every value that parses as a number made one."""

    def value(v: str) -> Any:
        try:
            return float(v)
        except ValueError:
            return v

    with path.open(newline="", encoding="utf-8") as f:
        return [{k: value(v) for k, v in r.items()} for r in csv.DictReader(f)]


def by_metric(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    """``rows`` grouped by metric, each sorted by ``key``; both metrics must be there."""

    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        out[r["metric"]].append(r)
    missing = [m for m in METRICS if m not in out]
    if missing:
        raise ValueError(f"no rows of {', '.join(missing)}")
    return {m: sorted(out[m], key=lambda r: r[key]) for m in METRICS}


def style(ax: Any) -> None:
    """Small ticks, a light grid, and on a log axis labels at the decades only (unlabelled minor ticks)."""

    from matplotlib.ticker import LogLocator, NullFormatter

    ax.tick_params(labelsize=SMALL_SIZE)
    ax.grid(True, which="major", linewidth=0.4, alpha=0.4)
    for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
        if scale == "log":
            axis.set_major_locator(LogLocator(base=10.0, numticks=12))
            axis.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(2, 10)), numticks=100))
            axis.set_minor_formatter(NullFormatter())


def plain_log(axis: Any, subs: tuple[float, ...] = (1.0,)) -> None:
    """Major ticks of a log ``axis`` at ``subs`` times the powers of 10, labelled as plain numbers (0.1, 1, 10)."""

    from matplotlib.ticker import FuncFormatter, LogLocator

    axis.set_major_locator(LogLocator(base=10.0, subs=subs, numticks=12))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def single_panel(width: float) -> tuple[Any, Any]:
    """A figure of one square panel, ``width`` inches wide (one column of the page by default)."""

    fig, axes = panel_row(1, width=width, aspect=ASPECT)
    axes[0].set_box_aspect(ASPECT)
    return fig, axes[0]


def selectivity_axis(ax: Any) -> None:
    """The selectivity axis, in percent on a log scale (``style`` first)."""

    ax.set_xscale("log")
    style(ax)
    plain_log(ax.xaxis)


def metric_handles() -> list[Any]:
    """Legend entries of the two metrics: color and marker."""

    from matplotlib.lines import Line2D

    return [Line2D([], [], color=c, marker=mk, markersize=MARKER_SIZE, label=lb) for lb, c, mk in METRICS.values()]


def draw_gt_norm(tables: dict[str, list[dict[str, Any]]], stem: Path, width: float) -> Path:
    """(a) The norm percentile of the GT in each query's matching set (median and interquartile range)."""

    from matplotlib.patches import Patch

    fig, ax = single_panel(width)
    for metric, rows in by_metric(tables["gt_summary.csv"], "selectivity").items():
        label, color, marker = METRICS[metric]
        x = [100 * r["selectivity"] for r in rows]
        ax.plot(x, [r["gt_norm_pct_median_p50"] for r in rows], color=color, linewidth=1.2, marker=marker,
                markersize=MARKER_SIZE, label=label)
        ax.fill_between(x, [r["gt_norm_pct_median_p25"] for r in rows], [r["gt_norm_pct_median_p75"] for r in rows],
                        color=color, alpha=0.2, linewidth=0)
    ax.set_ylim(0, 100)
    selectivity_axis(ax)
    # The bands are drawn in each metric's color; the legend shows the band in gray.
    handles = metric_handles() + [Patch(facecolor="black", alpha=0.2, linewidth=0, label="interquartile range")]
    return finish(fig, handles, "Selectivity (%)", "GT norm percentile (%)", stem, rows=1, compact=True,
                  fit_height=True)


def draw_outdegree(tables: dict[str, list[dict[str, Any]]], stem: Path, width: float) -> Path:
    """(b) The share of points with at least a given layer-0 out-degree (complementary CDF), in percent.

    The horizontal line at 50% marks the median: a curve crosses it at its
    metric's median out-degree.
    """

    from matplotlib.lines import Line2D

    fig, ax = single_panel(width)
    for metric, rows in by_metric(tables["outdegree.csv"], "outdeg").items():
        label, color, _ = METRICS[metric]
        total = sum(r["points"] for r in rows)
        at_least, left = [], total
        for r in rows:
            at_least.append(100 * left / total)
            left -= r["points"]
        # P(D >= d) is left-continuous: on (d - 1, d] it equals P(D >= d) and drops at d to
        # P(D >= d + 1), so where="pre" places the 50% crossing at the median out-degree.
        ax.step([r["outdeg"] for r in rows], at_least, where="pre", color=color, linewidth=1.2, label=label)
    ax.axhline(50, color=REFERENCE_COLOR, linestyle=":", linewidth=1.0)
    # A linear axis from 0 to just above 100%, so that the shares read directly and the
    # curves' start at 100% stays off the frame.
    ax.set_ylim(0, 102)
    style(ax)
    handles = metric_handles() + [Line2D([], [], color=REFERENCE_COLOR, linestyle=":", label="50% (median)")]
    return finish(fig, handles, "Layer-0 out-degree $d$", "Points with $\\geq d$ links (%)", stem, rows=1,
                  compact=True, fit_height=True)


def draw_indegree(tables: dict[str, list[dict[str, Any]]], stem: Path, width: float) -> Path:
    """(c) The mean layer-0 in-degree of each norm decile (1 = smallest norms)."""

    fig, ax = single_panel(width)
    for metric, rows in by_metric(tables["graph_by_norm.csv"], "norm_decile").items():
        label, color, marker = METRICS[metric]
        ax.plot([r["norm_decile"] + 1 for r in rows], [r["indeg_mean"] for r in rows], color=color, linewidth=1.2,
                marker=marker, markersize=MARKER_SIZE, label=label)
    # A linear axis from 0, so that the ratio between the deciles' means reads as the ratio of heights.
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(1, 11))
    style(ax)
    return finish(fig, metric_handles(), "Norm decile", "Mean layer-0 in-degree", stem, rows=1, compact=True,
                  fit_height=True)


def draw_ceiling(tables: dict[str, list[dict[str, Any]]], stem: Path, width: float) -> Path:
    """(d) The recall ceiling and the recall at the largest ef, both over the searched queries.

    The ceiling over every evaluated query (``recall_ceiling``) is not drawn:
    on another set of queries than the recall, it can fall below it.
    """

    from matplotlib.lines import Line2D

    fig, ax = single_panel(width)
    ceiling = by_metric(tables["ceiling.csv"], "selectivity")
    search = by_metric(tables["search_summary.csv"], "selectivity")
    max_ef = {m: max(r["ef"] for r in rows) for m, rows in search.items()}
    for metric, (label, color, marker) in METRICS.items():
        rows = ceiling[metric]
        ax.plot([100 * r["selectivity"] for r in rows], [r["recall_ceiling_searched"] for r in rows], color=color,
                linewidth=1.2, label=label)
        top = [r for r in search[metric] if r["ef"] == max_ef[metric]]
        ax.plot([100 * r["selectivity"] for r in top], [r["recall"] for r in top], color=color, linestyle="--",
                linewidth=1.0, marker=marker, markersize=MARKER_SIZE, markerfacecolor="none")
    selectivity_axis(ax)
    ef_label = ", ".join(sorted({f"{v:g}" for v in max_ef.values()}))
    # Two columns: the metrics, then the two kinds of line.
    handles = metric_handles() + [
        Line2D([], [], color="black", linewidth=1.2, label="reachable share of GT"),
        Line2D([], [], color="black", linestyle="--", marker="o", markerfacecolor="none", markersize=MARKER_SIZE,
               label=f"recall at ef = {ef_label}")]
    return finish(fig, handles, "Selectivity (%)", "Recall@10", stem, rows=2, compact=True, fit_height=True)


def draw_norms(tables: dict[str, list[dict[str, Any]]], stem: Path, panel_width: float) -> Path:
    """The norm distribution of the base vectors: density against the norm, and the cumulative share
    against the norm relative to the mean norm; two square panels, each ``panel_width`` inches wide."""

    from matplotlib.lines import Line2D

    rows = sorted(tables["norms.csv"], key=lambda r: r["bin_low"])
    if not rows:
        raise ValueError("norms.csv: no rows")
    mean = rows[0]["mean_norm"]
    fig, (dens, cdf) = panel_row(2, width=2 * panel_width, aspect=ASPECT)
    line = {"color": NORM_COLOR, "linewidth": NORM_LINE_WIDTH}
    mark = {"color": REFERENCE_COLOR, "linestyle": ":", "linewidth": 1.0}
    dens.plot([(r["bin_low"] + r["bin_high"]) / 2 for r in rows], [r["density"] for r in rows], **line)
    dens.axvline(mean, **mark)
    dens.set_ylim(bottom=0)
    dens.set_xlabel("Norm", fontsize=LABEL_SIZE)
    dens.set_ylabel("Density", fontsize=LABEL_SIZE)
    # The cumulative share at each bin edge, from 0 at the smallest norm.
    cdf.plot([rows[0]["bin_low"] / mean] + [r["bin_high"] / mean for r in rows],
             [0.0] + [100 * r["cdf_high"] for r in rows], **line)
    cdf.axvline(1.0, **mark)
    cdf.set_ylim(0, 100)
    cdf.set_xlabel("Relative norm (norm / mean)", fontsize=LABEL_SIZE)
    cdf.set_ylabel("Cumulative share (%)", fontsize=LABEL_SIZE)
    for ax in (dens, cdf):
        ax.set_box_aspect(ASPECT)
        style(ax)
    handles = [Line2D([], [], label="YouTube-RGB base vectors", **line),
               Line2D([], [], label=f"mean norm ({mean:.1f})", **mark)]
    return finish(fig, handles, None, None, stem, rows=1, fit_height=True)


# The single-panel figures, by the suffix of their file name.
PANELS = {"gt_norm": draw_gt_norm, "outdegree": draw_outdegree, "indegree": draw_indegree, "ceiling": draw_ceiling}


def draw_search(tables: dict[str, list[dict[str, Any]]], stem: Path, width: float) -> Path:
    search = by_metric(tables["search_summary.csv"], "ef")
    ceiling = by_metric(tables["ceiling.csv"], "selectivity")
    fig, axes = panel_row(len(SEARCH_SELECTIVITIES), width=width)
    for ax, sel in zip(axes, SEARCH_SELECTIVITIES):
        for metric, (label, color, marker) in METRICS.items():
            rows = [r for r in search[metric] if abs(r["selectivity"] - sel) < 1e-12]
            if not rows:
                raise ValueError(f"search_summary.csv: no {metric} rows at selectivity {sel:g}")
            ax.plot([r["ndis"] for r in rows], [r["recall"] for r in rows], color=color, marker=marker,
                    markersize=MARKER_SIZE, linewidth=1.2, label=label)
            c = [r for r in ceiling[metric] if abs(r["selectivity"] - sel) < 1e-12]
            ax.axhline(c[0]["recall_ceiling_searched"], color=color, linestyle="--", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_title(f"Selectivity {sel:g}", fontsize=LABEL_SIZE, pad=TITLE_PAD)
        style(ax)
    from matplotlib.lines import Line2D

    handles = metric_handles() + [Line2D([], [], color="black", linestyle="--", label="reachable share of GT (ceiling)")]
    return finish(fig, handles, "Distance computations per query", "Recall@10", stem, rows=1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--paths", type=Path, help="the study's paths.yaml (its <work>/analysis is the input)")
    source.add_argument("--dir", type=Path, help="the analysis directory of measure.py")
    parser.add_argument("--out", type=Path, help="output directory (default: <work>/paper; required with --dir)")
    parser.add_argument("--name", default="hnsw_l2_ip", help="file name stem of the figures")
    parser.add_argument("--width", type=float, default=FIGURE_WIDTH, help="width of the search figure in inches")
    parser.add_argument("--panel-width", type=float, default=COLUMN_WIDTH,
                        help="width of each single-panel figure, and of each panel of the norm figure, in inches")
    args = parser.parse_args(argv)
    if args.paths is not None:
        work = load_paths(args.paths).work
        directory, out = work / "analysis", args.out or work / "paper"
    else:
        if args.out is None:
            parser.error("--dir needs --out")
        directory, out = args.dir, args.out
    try:
        tables = {}
        for name in REQUIRED:
            if not (directory / name).is_file():
                raise ValueError(f"{directory / name}: not found (run measure.py)")
            tables[name] = read_csv(directory / name)
        out.mkdir(parents=True, exist_ok=True)
        for suffix, draw in PANELS.items():
            print(draw(tables, out / f"{args.name}_{suffix}", args.panel_width))
        print(draw_norms(tables, out / f"{args.name}_norms", args.panel_width))
        print(draw_search(tables, out / f"{args.name}_search", args.width))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
