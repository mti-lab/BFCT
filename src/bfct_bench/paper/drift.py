"""Drift panels: the drift figures of one dynamic experiment for a paper, with shared labels and legend.

Usage:

    python -m bfct_bench.paper.drift --points <figures/<experiment>_drift_points.csv> \\
        --target <recall> --out <dir> --name <name> [--aspect <h/w>]

The input is the points CSV that ``report`` writes for the drift figures
(``plot_drift.POINT_COLUMNS``): it already holds the plotted value of each
line, the x value of each point (``progress``) and its class in the QPS figure
(``point``). The recall figure draws the same points as that of the experiment;
the QPS figure only those that reach the target. ``--target`` is the recall target of the ``tuned_on`` experiment
(the one the classes were computed with); it is checked against the classes.

As in the drift figures, there is one panel per workload, in ascending target
selectivity from left to right, and one line per method and update setting,
in the method's style, the ``batch`` line shaded when the method also has a
``single`` one (``plot_drift.series_style``). Unlike them, for a paper:

- there is no figure title; each panel's title gives its selectivity;
- the panels share the axis labels, but each panel has its own ticks (the
  y-axes are not shared);
- one legend below the panels lists each line by method name only, with
  ``(batch)`` for a batch line (the values and ``B`` are in the points CSV)
  and the other keys of its update setting, if any (``series_name``), then
  the target (recall figure only);
- the QPS figure leaves out the points below the target
  (``common.only_at_target``), and its y label states the target
  (``common.at_target_label``) in place of the recall classes in the legend;
  a panel where no point reaches the target is an error, and a line that
  reaches it nowhere in a panel is left out there with a warning
  (``common.check_at_target``);
- the markers are smaller (``common.MARKER_SIZE``) against the crowding of the narrow
  panels.

The update operation, which sets the x label and the direction of the x-axis,
is read from the points (``operation_of``). Two figures are written:
``<name>_recall.pdf`` (``recall_tie``) and ``<name>_qps.pdf`` (QPS on a log
axis), each with a ``.png``, and ``<name>_points.csv``: the points drawn, in the
columns of the input (``plot_drift.POINT_COLUMNS``), those left out of the QPS
figure included.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

from ..plot import (
    HOLLOW_FLOOR,
    draw_series,
    legend_marker,
    method_style,
    percent_label,
)
from ..plot_costs import decade_ticks, series_label
from ..plot_drift import (
    FIGURES,
    POINT_COLUMNS,
    PROGRESS_LABELS,
    RECALL_COLUMN,
    drift_layout,
    progress_axis,
    series_style,
)
from ..problem import write_csv
from .common import (
    LABEL_SIZE,
    MARKER_SIZE,
    SMALL_SIZE,
    TITLE_PAD,
    at_target_label,
    check_aspect,
    check_at_target,
    finish,
    legend_handles,
    only_at_target,
    panel_row,
)

# Columns of the points CSV read as numbers; the rest stay text.
FLOAT_COLUMNS = ("selectivity_target", "change_ratio", "progress", "recall", "recall_tie", "qps", "search_only_qps")
INT_COLUMNS = ("stage", "live_count")


def read_points(path: Path) -> list[dict[str, Any]]:
    """The rows of a drift points CSV, with the numeric columns converted."""

    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.update({k: float(r[k]) for k in FLOAT_COLUMNS})
        r.update({k: int(r[k]) for k in INT_COLUMNS})
    return rows


def operation_of(points: list[dict[str, Any]]) -> str:
    """The update operation of the experiment, from how the live set changes with the stage.

    ``update_attr`` keeps the live set; ``insert`` grows it and ``delete``
    shrinks it (``plot_drift.progress``).
    """

    live = {p["stage"]: p["live_count"] for p in points}
    first, last = live[min(live)], live[max(live)]
    if first == last:
        return "update_attr"
    return "insert" if last > first else "delete"


def check_target(points: list[dict[str, Any]], target: float) -> None:
    """Raise if a point's class (``point``) disagrees with ``target`` (``plot.point_class``)."""

    for p in points:
        r = p[RECALL_COLUMN]
        expected = "filled" if r >= target else "hollow" if r >= HOLLOW_FLOOR else "hidden"
        if p["point"] != expected:
            raise ValueError(f"target {target:g} does not match the point classes: {p['method_name']} "
                             f"{p['workload_id']} stage {p['stage']} has recall {r:g} but class {p['point']}")


def series_name(method: str, update_params: str, execution: str) -> str:
    """The legend text of a line: the method name, with ``(batch)`` for a batch line.

    The keys of the update setting other than ``execution``, if any, follow
    the method name (``plot_costs.series_label``), so that two settings of
    one method get different entries.
    """

    series = series_label(method, update_params)
    return series if execution == "single" else f"{series} ({execution})"


def point_series_name(point: dict[str, Any]) -> str:
    """``series_name`` of the line that ``point`` belongs to."""

    return series_name(point["method_name"], point["update_params"], point["execution"])


def workload_title(selectivity: float) -> str:
    """The title of the panel of the workload with this target selectivity."""

    return f"Selectivity {percent_label(selectivity)}"


def plot_drift_panels(points_csv: Path, target: float, out_dir: Path, name: str,
                      aspect: float | None = None) -> list[Path]:
    """Draw the recall and QPS figures of the points in ``points_csv``; return their PDF paths.

    ``aspect``, if given, is the height over the width of every plot area; the height that it leaves
    unused is taken out of the figure (``common.finish``'s ``fit_height``)."""

    check_aspect(aspect)
    points = read_points(points_csv)
    if not points:
        raise ValueError(f"no points in {points_csv}")
    check_target(points, target)
    layout = drift_layout(points)
    check_at_target([(workload_title(layout.selectivity[wid]), [p for p in points if p["workload_id"] == wid])
                     for wid in layout.workloads], target, point_series_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / f"{name}_points.csv", POINT_COLUMNS, points)
    operation = operation_of(points)
    return [draw(points, column, log, out_dir / f"{name}{suffix.removeprefix('_drift')}", target, operation,
                 aspect) for suffix, column, _, log in FIGURES]


def draw(points: list[dict[str, Any]], column: str, log: bool, stem: Path, target: float,
         operation: str, aspect: float | None = None) -> Path:
    """One row of panels (one per workload) of ``column`` into ``<stem>.pdf`` and ``.png``."""

    from matplotlib.lines import Line2D

    layout = drift_layout(points)
    styles = {m: {**method_style(m, layout.names), "markersize": MARKER_SIZE} for m in layout.names}
    # The recall figure draws every point filled; the QPS figure only those at the target.
    classed = column != RECALL_COLUMN
    if classed:
        points = only_at_target(points)

    fig, axes = panel_row(len(layout.workloads), aspect=aspect)
    handles = []
    for key in layout.series:
        mine = [p for p in points if (p["method_name"], p["update_params"]) == key]
        execution = layout.execution[key]
        st, color, zshift = series_style(styles[key[0]], execution, key[0] in layout.with_single)
        for ax, wid in zip(axes, layout.workloads):
            pts = sorted((p for p in mine if p["workload_id"] == wid), key=lambda p: p["progress"])
            draw_series(ax, [p["progress"] for p in pts], [p[column] for p in pts],
                        [p["point"] if classed else "filled" for p in pts], st, color=color, zshift=zshift,
                        xlog=False, ylog=log)
        handles.append(Line2D([], [], color=color, linewidth=st["linewidth"],
                              **legend_marker(st), label=series_name(key[0], key[1], execution)))
    for ax, wid in zip(axes, layout.workloads):
        ax.set_title(workload_title(layout.selectivity[wid]), fontsize=LABEL_SIZE, pad=TITLE_PAD)
        progress_axis(ax, layout, operation)
        if log:
            # Labels at the powers of ten only, the view widened to hold at least two
            # of them, so that a panel spanning less than a decade still has labels.
            ax.set_yscale("log")
            decade_ticks(ax)
        if not classed:
            ax.axhline(target, color="gray", linewidth=0.8, linestyle=":", zorder=1)
        ax.grid(True, which="major", linewidth=0.4, alpha=0.5)
        ax.tick_params(labelsize=SMALL_SIZE)
        if aspect is not None:
            ax.set_box_aspect(aspect)
    extra = [] if classed else [Line2D([], [], color="gray", linewidth=0.8, linestyle=":", label=f"target {target:g}")]
    ylabel = at_target_label(target) if classed else "Recall"
    return finish(fig, legend_handles(handles, extra), PROGRESS_LABELS[operation], ylabel, stem,
                  fit_height=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--points", type=Path, required=True,
                        help="figures/<experiment>_drift_points.csv of a dynamic experiment")
    parser.add_argument("--target", type=float, required=True,
                        help="recall target of the tuned_on experiment (checked against the point classes)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--name", required=True, help="file name stem of the figures")
    parser.add_argument("--aspect", type=float,
                        help="height over width of the plot area of every panel (default: as the layout gives)")
    args = parser.parse_args(argv)
    for pdf in plot_drift_panels(args.points, args.target, args.out, args.name, aspect=args.aspect):
        print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
