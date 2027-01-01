"""Drift at one selectivity: one panel per dynamic experiment, side by side.

Usage:

    python -m bfct_bench.paper.drift_selectivity --selectivity <target> --target <recall> \\
        --panel "<title>=<figures/<experiment>_drift_points.csv>" ... --out <dir> --name <name> [--aspect <h/w>]

Where ``bfct_bench.paper.drift`` draws every workload of one dynamic
experiment, this draws one workload (the one whose target selectivity is
``--selectivity``) of several dynamic experiments, one panel each, left to
right in the order given (for example, insert, delete and attribute update at
a selectivity of 1%). The input is the same points CSV, so each panel draws the
same points as that workload's panel in the experiment's own drift figures.

The layout is that of ``bfct_bench.paper.drift``, except:

- each panel's title is the one given with ``--panel``, and each panel has its
  own x label, since the update operations (read from each CSV,
  ``drift.operation_of``) may differ between the panels;
- the legend lists every line of any panel; a ``batch`` line is shaded when
  its method has a ``single`` line in any panel, so that one legend entry
  matches the line in every panel;
- two update settings of one method with the same execution are refused
  within a panel only: one method may use a different setting in each
  experiment, and then the legend has an entry for each (they differ in the
  keys other than ``execution``, ``drift.series_name``).

Two figures are written: ``<name>_recall.pdf`` (``recall_tie``, with the
target) and ``<name>_qps.pdf`` (QPS on a log axis, the points at the target only,
with the error and warning of ``common.check_at_target``), each with a
``.png``, and ``<name>_points.csv``: the points of the one workload of each
panel, those left out of the QPS figure included, with the panel's title in
``panel`` (``PANEL_COLUMNS``).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

from ..plot import draw_series, legend_marker, method_style
from ..plot_costs import decade_ticks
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
from .drift import (
    check_target,
    operation_of,
    point_series_name,
    read_points,
    series_name,
)
from .panels import parse_panel

# Columns of ``<name>_points.csv``: the drift points CSV, with the title of the panel first.
PANEL_COLUMNS = ["panel", *POINT_COLUMNS]


def select_workload(points: list[dict[str, Any]], selectivity: float, source: Path) -> list[dict[str, Any]]:
    """The points of the one workload whose target selectivity is ``selectivity``; raise if there is none.

    The target selectivities are compared with a relative tolerance, since they
    come from a CSV as text.
    """

    mine = [p for p in points if math.isclose(p["selectivity_target"], selectivity, rel_tol=1e-9)]
    if not mine:
        found = sorted({p["selectivity_target"] for p in points})
        raise ValueError(f"{source}: no workload with target selectivity {selectivity:g} (found {found})")
    workloads = {p["workload_id"] for p in mine}
    if len(workloads) != 1:
        raise ValueError(f"{source}: several workloads with target selectivity {selectivity:g}: {sorted(workloads)}")
    return mine


def plot_drift_selectivity(panels: list[tuple[str, Path]], selectivity: float, target: float, out_dir: Path,
                           name: str, aspect: float | None = None) -> list[Path]:
    """Draw the recall and QPS figures of one workload of each panel's points CSV; return their PDF paths.

    ``aspect``, if given, is the height over the width of every plot area; the height that it leaves
    unused is taken out of the figure (``common.finish``'s ``fit_height``)."""

    check_aspect(aspect)
    if not panels:
        raise ValueError("no panels")
    data = []
    for title, path in panels:
        points = read_points(path)
        if not points:
            raise ValueError(f"no points in {path}")
        check_target(points, target)
        # The operation is read from every stage of the whole CSV, before one workload is kept.
        operation = operation_of(points)
        data.append((title, operation, select_workload(points, selectivity, path)))
    for _, _, points in data:
        # Refuse two settings of one method with the same execution before anything is written.
        drift_layout(points)
    check_at_target([(title, points) for title, _, points in data], target, point_series_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / f"{name}_points.csv", PANEL_COLUMNS,
              [{"panel": title, **p} for title, _, points in data for p in points])
    return [draw(data, column, log, out_dir / f"{name}{suffix.removeprefix('_drift')}", target, aspect)
            for suffix, column, _, log in FIGURES]


def draw(data: list[tuple[str, str, list[dict[str, Any]]]], column: str, log: bool, stem: Path,
         target: float, aspect: float | None = None) -> Path:
    """One panel per (title, operation, points) of ``column`` into ``<stem>.pdf`` and ``.png``."""

    from matplotlib.lines import Line2D

    everything = [p for _, _, points in data for p in points]
    # The legend order, the styles and the shading of batch lines over all panels, so that
    # a legend entry looks like its line in every panel. Two settings of one method with the
    # same execution are refused per panel below, not over all panels: one method may use a
    # different update setting in each experiment, and their legend entries differ in text.
    overall = drift_layout(everything, distinct=False)
    styles = {m: {**method_style(m, overall.names), "markersize": MARKER_SIZE} for m in overall.names}
    # The recall figure draws every point filled; the QPS figure only those at the target.
    classed = column != RECALL_COLUMN
    if classed:
        data = [(title, operation, only_at_target(points)) for title, operation, points in data]

    fig, axes = panel_row(len(data), aspect=aspect)
    for ax, (title, operation, points) in zip(axes, data):
        layout = drift_layout(points)
        for key in layout.series:
            st, color, zshift = series_style(styles[key[0]], layout.execution[key], key[0] in overall.with_single)
            pts = sorted((p for p in points if (p["method_name"], p["update_params"]) == key),
                         key=lambda p: p["progress"])
            draw_series(ax, [p["progress"] for p in pts], [p[column] for p in pts],
                        [p["point"] if classed else "filled" for p in pts], st, color=color, zshift=zshift,
                        xlog=False, ylog=log)
        ax.set_title(title, fontsize=LABEL_SIZE, pad=TITLE_PAD)
        ax.set_xlabel(PROGRESS_LABELS[operation], fontsize=SMALL_SIZE)
        progress_axis(ax, layout, operation)
        if log:
            # As in bfct_bench.paper.drift: labels at the powers of ten, at least two of them.
            ax.set_yscale("log")
            decade_ticks(ax)
        if not classed:
            ax.axhline(target, color="gray", linewidth=0.8, linestyle=":", zorder=1)
        ax.grid(True, which="major", linewidth=0.4, alpha=0.5)
        ax.tick_params(labelsize=SMALL_SIZE)
        if aspect is not None:
            ax.set_box_aspect(aspect)

    handles = []
    for key in overall.series:
        execution = overall.execution[key]
        st, color, _ = series_style(styles[key[0]], execution, key[0] in overall.with_single)
        handles.append(Line2D([], [], color=color, linewidth=st["linewidth"],
                              **legend_marker(st), label=series_name(key[0], key[1], execution)))
    extra = [] if classed else [Line2D([], [], color="gray", linewidth=0.8, linestyle=":", label=f"target {target:g}")]
    ylabel = at_target_label(target) if classed else "Recall"
    # Each panel has its own x label (the operations may differ), so there is no shared one.
    return finish(fig, legend_handles(handles, extra), None, ylabel, stem, fit_height=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel", type=parse_panel, action="append", required=True,
                        help="<title>=<figures/<experiment>_drift_points.csv>, one per panel, left to right")
    parser.add_argument("--selectivity", type=float, required=True,
                        help="target selectivity of the workload drawn in every panel (e.g. 0.01)")
    parser.add_argument("--target", type=float, required=True,
                        help="recall target of the tuned_on experiments (checked against the point classes)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--name", required=True, help="file name stem of the figures")
    parser.add_argument("--aspect", type=float,
                        help="height over width of the plot area of every panel (default: as the layout gives)")
    args = parser.parse_args(argv)
    for pdf in plot_drift_selectivity(args.panel, args.selectivity, args.target, args.out, args.name,
                                      aspect=args.aspect):
        print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
