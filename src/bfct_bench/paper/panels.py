"""Panels: the QPS figures of several static experiments side by side, with one legend.

Usage:

    python -m bfct_bench.paper.panels --panel "SIFT1M=<results dir>" --panel "SIFT10M=<results dir>" ... \\
        --out <dir> --name <name> [--width <inches>] [--legend-rows <n>] [--legend-right] [--aspect <h/w>] \\
        [--recall-classes]

Each ``--panel`` gives the title drawn above a panel and a directory with the
``results.csv`` and ``selection.json`` of one static experiment (the
``results/`` directory of its experiment directory). The panels are drawn in
the order given, left to right, in a figure ``--width`` inches wide (default:
``common.FIGURE_WIDTH``, a two-column page); a narrow figure may need more
legend rows (``--legend-rows``); a figure at most half that wide (one column,
``common.COLUMN_WIDTH``) gets a compact legend (``common.finish``).
``--legend-right`` puts the legend in one column right of the panels instead,
within the width of the figure, and ``--legend-rows`` is unused (for example,
one panel one column wide, whose legend below would be taller than the panel).

Each panel draws the points of the static QPS figure of its experiment
(``plot.figure_points``, ``plot.draw_methods``) and its Oracle series, with its
own axis ticks and smaller markers (``common.MARKER_SIZE``), but only the
points that reach the recall target (``common.only_at_target``): the y-axis is
labelled ``QPS@Recall≥<target>`` (``common.at_target_label``). With
``--recall-classes``, for panels where some methods hardly reach the target
(YouTube-RGB with L2), the points below it are drawn by their recall class as
in that static figure; the y-axis is then labelled ``QPS``, and the legend
lists the classes after the methods (in a row below them in a compact legend,
after a blank entry with ``--legend-right``). Without it, a panel where no
point reaches the target is an error, and a method that reaches it nowhere in
a panel is left out of that panel with a warning (``common.check_at_target``).
The panels share one legend below
them, which lists every method of any panel by name only, since the chosen
value differs per panel; the values are in the points CSV. The axis labels are
shared too.

One figure is written, QPS as ``<name>.pdf`` and ``.png``. Unlike the
experiment's own figures, there is no search-only QPS figure: where the
search-only QPS differs (Curator), the QPS figure draws it as the method's
Oracle series. Every point of every panel, drawn or not, with the panel's title and
its recall class, is written as ``<name>_points.csv``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from ..plot import (
    POINT_COLUMNS,
    draw_methods,
    figure_points,
    format_axes,
    method_handles,
    percent_label,
    recall_handles,
    write_points,
)
from .common import (
    FIGURE_WIDTH,
    LABEL_SIZE,
    LEGEND_ROWS,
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

PANEL_COLUMNS = ["panel", *POINT_COLUMNS]


def parse_panel(text: str) -> tuple[str, Path]:
    """``"<title>=<dir>"`` as ``(title, dir)``; the title may not be empty."""

    title, sep, directory = text.partition("=")
    if not sep or not title or not directory:
        raise argparse.ArgumentTypeError(f"expected <title>=<results dir>, got {text!r}")
    return title, Path(directory)


def decade_label(value: float, _pos: Any = None) -> str:
    """The percentage label of a selectivity that is a power of ten (0.1%, 1%, 10%), else no label.

    A narrow panel has no room for a label at every target selectivity; the
    unlabelled ones keep their tick.
    """

    exponent = math.log10(value)
    return percent_label(value) if math.isclose(exponent, round(exponent), abs_tol=1e-9) else ""


def load_panel(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The selection and the figure points of the experiment whose results are in ``directory``."""

    selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    return selection, figure_points(directory / "results.csv", selection)


def plot_panels(panels: list[tuple[str, Path]], out_dir: Path, name: str, oracle: bool = True,
                width: float = FIGURE_WIDTH, legend_rows: int = LEGEND_ROWS, legend_right: bool = False,
                aspect: float | None = None, recall_classes: bool = False) -> Path:
    """Draw the QPS figure of ``panels`` (``(title, results dir)``, left to right); return its PDF path.

    ``width`` is the width of the figure in inches (default: a two-column page),
    ``legend_rows`` the rows of the legend (more for a narrow figure);
    ``legend_right`` puts the legend in one column right of the panels;
    ``aspect``, if given, is the height over the width of every plot area.
    ``recall_classes`` draws the points below the target too, by their recall class.
    The panels must share the selection target and metric, as the y label or the
    legend's recall classes are those of every panel.
    """

    check_aspect(aspect)
    if not panels:
        raise ValueError("no panels")
    loaded = [(title, *load_panel(d)) for title, d in panels]
    keys = {(s["target"], s["metric"]) for _, s, _ in loaded}
    if len(keys) != 1:
        raise ValueError(f"the panels differ in target or metric: {sorted(keys)}")
    target = loaded[0][1]["target"]
    if not recall_classes:
        check_at_target([(title, points) for title, _, points in loaded], target, lambda p: p["method_name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    write_points(out_dir / f"{name}_points.csv",
                 [{"panel": title, **p} for title, _, points in loaded for p in points], PANEL_COLUMNS)
    return draw(loaded, target, out_dir / name, oracle=oracle, width=width, legend_rows=legend_rows,
                legend_right=legend_right, aspect=aspect, recall_classes=recall_classes)


def draw(loaded: list[tuple[str, dict[str, Any], list[dict[str, Any]]]], target: float, stem: Path,
         oracle: bool, width: float = FIGURE_WIDTH, legend_rows: int = LEGEND_ROWS,
         legend_right: bool = False, aspect: float | None = None, recall_classes: bool = False) -> Path:
    """One row of panels of QPS, ``width`` inches wide, into ``<stem>.pdf`` and ``.png``, with the Oracle
    series if ``oracle`` and a legend of ``legend_rows`` rows below (one column right if ``legend_right``).
    ``aspect``, if given, is the height over the width of every plot area. The height that it leaves
    unused, and the gap the layout leaves under the tick labels, are taken out of the figure
    (``common.finish``'s ``fit_height``). Only the points at the target are drawn, unless
    ``recall_classes``."""

    from matplotlib.ticker import FuncFormatter

    fig, axes = panel_row(len(loaded), width=width, aspect=aspect)
    names: list[str] = []
    oracles: list[str] = []
    for ax, (title, _, points) in zip(axes, loaded):
        drawn = points if recall_classes else only_at_target(points)
        oracles += draw_methods(ax, drawn, "qps", oracle=oracle, markersize=MARKER_SIZE)
        names += [p["method_name"] for p in points]
        format_axes(ax, points)
        ax.xaxis.set_major_formatter(FuncFormatter(decade_label))
        ax.set_title(title, fontsize=LABEL_SIZE, pad=TITLE_PAD)
        ax.tick_params(labelsize=SMALL_SIZE)
        if aspect is not None:
            ax.set_box_aspect(aspect)
    # The blank height around the panels (with a fixed aspect) and below their tick labels is taken out.
    fit = True
    names = list(dict.fromkeys(names))
    methods = method_handles(names, list(dict.fromkeys(oracles)), markersize=MARKER_SIZE)
    recall = recall_handles(target, MARKER_SIZE) if recall_classes else []
    ylabel = "QPS" if recall_classes else at_target_label(target)
    if legend_right:
        from matplotlib.lines import Line2D

        # One column: a blank entry keeps the recall classes, if any, apart from the methods.
        blank = [Line2D([], [], linestyle="none", label="")] if recall else []
        return finish(fig, [*methods, *blank, *recall], "Selectivity", ylabel, stem, right=True, fit_height=fit)
    if width <= FIGURE_WIDTH / 2:
        # One column: a column of recall classes beside the methods would make the
        # legend too wide, so they get a row of their own below the methods.
        return finish(fig, legend_handles(methods, [], rows=legend_rows), "Selectivity", ylabel, stem,
                      rows=legend_rows, compact=True, below=recall, fit_height=fit)
    handles = legend_handles(methods, recall, rows=legend_rows)
    return finish(fig, handles, "Selectivity", ylabel, stem, rows=legend_rows, fit_height=fit)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel", type=parse_panel, action="append", required=True,
                        help="<title>=<dir with results.csv and selection.json>; repeat, left to right")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--name", required=True, help="file name of the figures")
    parser.add_argument("--oracle", action=argparse.BooleanOptionalAction, default=True,
                        help="draw the search-only QPS as Oracle in the QPS figure where it differs (default: on)")
    parser.add_argument("--width", type=float, default=FIGURE_WIDTH,
                        help=f"width of the figure in inches (default: {FIGURE_WIDTH}, a two-column page)")
    parser.add_argument("--legend-rows", type=int, default=LEGEND_ROWS,
                        help=f"rows of the legend (default: {LEGEND_ROWS}); more for a narrow figure")
    parser.add_argument("--legend-right", action="store_true",
                        help="the legend in one column right of the panels (default: below them)")
    parser.add_argument("--aspect", type=float,
                        help="height over width of the plot area of every panel (default: as the layout gives)")
    parser.add_argument("--recall-classes", action="store_true",
                        help="draw points below the target by recall class, labelled QPS, with the classes "
                             "in the legend (default: only the points at the target)")
    args = parser.parse_args(argv)
    print(plot_panels(args.panel, args.out, args.name, oracle=args.oracle, width=args.width,
                      legend_rows=args.legend_rows, legend_right=args.legend_right, aspect=args.aspect,
                      recall_classes=args.recall_classes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
