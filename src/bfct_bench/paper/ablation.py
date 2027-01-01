"""Ablation: the QPS at the recall target of an ablation study, one line per step, in the paper's layout.

Usage:

    python -m bfct_bench.paper.ablation --points <study points CSV> --target <recall> \\
        --series-column <column> --series "<value>=<label>" ... [--reference "<value>=<label>"] \\
        [--panel-column <column> --panel "<value>=<title>" ... | --title <title>] \\
        [--where "<column>=<value>" ...] [--note-unreached] \\
        --out <dir> --name <name> [--width <inches>] [--legend-rows <n>] [--legend-right | --reference-below] \\
        [--aspect <h/w> | --square]

The input is the points CSV that a study's ``plot.py`` writes
(``studies/<study>/README.md``), for example ``stopping_rule_points.csv`` or
``ip_design_points.csv``: one row per line and selectivity, with at least
``selectivity_target``, ``recall_tie``, ``qps`` and ``point`` (the recall class,
``plot.point_class``). Where the study's own figure has its own style, this
draws the same points in the layout of the other paper figures
(``bfct_bench.paper.panels``): x ticks labelled at the powers of ten only
(``panels.decade_label``), the smaller markers (``common.MARKER_SIZE``),
shared axis labels and one legend. The log y-axis keeps the range of the data
and is labelled with plain numbers at several ticks per decade
(``plain_log_axis``), since the steps of a study differ by tens of percent.

The lines are the rows whose ``--series-column`` holds the value of a
``--series``, in the order given: the steps of the study, from the first to the
full method. They are colored by the steps of one sequential palette, light to
dark in that order (``STEP_COLORS``, as in the studies), with a marker each
(``STEP_MARKERS``); fewer steps take the darkest colors with their markers.
``--reference`` adds one more line in gray (``REFERENCE_STYLE``), for a line
that is no step (for example BFCT run as L2 in the ip_design study). Rows of
other values are not drawn.

With ``--panel-column``, there is one panel per ``--panel``, left to right, of
the rows whose ``--panel-column`` holds its value, with its title; a panel
title may hold ``\\n`` for a line break. Without it, there is one panel, with the
title ``--title`` (for example the dataset), if given. ``--where`` keeps only
the rows whose column holds the value (every ``--where`` must hold), for
panels told apart by more than one column (for example ``--where
dataset=youtube_rgb1m`` with ``--panel-column metric``).

Only the points that reach the target are drawn, as in the other paper figures
(``common.only_at_target``), and the y-axis is labelled ``QPS@Recall≥<target>``
(``common.at_target_label``). The class of every point must match ``--target``
(``plot.point_class``). A line without a point at the target in a panel would
be missing without a word, so it stops the command. With
``--note-unreached``, a line none of whose points in a panel reaches the
target (for example a step whose recall stays below it at the cap of its
tuned parameter) is left out of that panel instead, which names it in a note at
its lower left (``<key>: Recall<target>``, the key being the label up to its
first colon).

The legend is below the panels, in ``--legend-rows`` rows (compact in a
figure at most half a page wide, ``common.finish``), or, with
``--legend-right``, in one column right of them. With ``--reference-below``, the
steps fill all rows but the last, and the reference is alone in the last row,
under the last column of steps (``reference_below``; for example four steps in
two by two and the reference under the fourth, with ``--legend-rows 3``). ``--aspect`` sets the height over the width
of the plot area of every panel (``Axes.set_box_aspect``; ``--square`` is ``--aspect 1``); the
panels then take the largest such box that the figure's height and width leave, the height
left unused above and below them is taken out (``common.close_vertical_slack``), and each y
axis is labelled as densely as its height allows (``plain_log_axis``). It writes ``<name>.pdf``
with a ``.png``, and ``<name>_points.csv``: the rows of the lines in each panel (not those of a line left out
of a panel; the points not drawn below the target are included, with their recall class), with the panel's
title in ``panel`` and the line's label in ``series`` before the columns of
the input.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path
from typing import Any

from ..plot import draw_series, format_axes, point_class
from ..problem import write_csv
from .common import (
    FIGURE_WIDTH,
    LABEL_SIZE,
    LEGEND_ROWS,
    MARKER_SIZE,
    SMALL_SIZE,
    TITLE_PAD,
    at_target_label,
    check_aspect,
    finish,
    legend_handles,
    only_at_target,
    panel_row,
)
from .panels import decade_label

# Colors of the steps, light to dark (ColorBrewer Blues, as in the studies): with
# fewer steps, the darkest ones, so that the full method is always the darkest.
STEP_COLORS = ("#7fb9da", "#3b8bc2", "#0d57a1", "#08306b")
# A marker per step, in order, to keep the steps apart in grayscale.
STEP_MARKERS = ("o", "s", "^", "D")
# The reference line: gray, outside the palette of the steps, and its marker.
REFERENCE_STYLE = ("#969696", "v")
# Columns read as numbers.
FLOAT_COLUMNS = ("selectivity_target", "recall_tie", "qps")
LINE_WIDTH = 1.2
# Widest y view, in decades, labelled at the mantissas 1, 2, 3 and 5 before the panels' heights
# are known (``plain_log_axis``).
LABELED_SPAN = 1.5
# The sets of mantissas labelled on the y axis, densest first; once a panel's height is known,
# it takes the first whose neighbouring labels are MIN_LABEL_GAP apart (``plain_log_axis``).
LABEL_SUBS = ((1.0, 2.0, 3.0, 5.0), (1.0, 2.0, 5.0), (1.0, 3.0), (1.0,))
# Least distance in points between the centres of neighbouring y labels (font size SMALL_SIZE).
MIN_LABEL_GAP = 1.25 * SMALL_SIZE


def parse_pair(text: str) -> tuple[str, str]:
    """``"<value>=<label>"`` as ``(value, label)``; neither may be empty. ``\\n`` in the label is a line break."""

    value, sep, label = text.partition("=")
    if not sep or not value or not label:
        raise argparse.ArgumentTypeError(f"expected <value>=<label>, got {text!r}")
    return value, label.replace("\\n", "\n")


def read_rows(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """The columns and rows of a points CSV, with ``FLOAT_COLUMNS`` as numbers."""

    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    missing = [c for c in (*FLOAT_COLUMNS, "point") if c not in columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for r in rows:
        r.update({k: float(r[k]) for k in FLOAT_COLUMNS})
    return columns, rows


def plain_log_axis(ax: Any, height: float | None = None) -> None:
    """Label a log y-axis with plain numbers (``500``, ``2000``) at several ticks per decade.

    The steps of a study differ by tens of percent, so the view keeps the range
    of the data (a view of two decades, as ``plot_costs.decade_ticks`` gives the
    other figures, would flatten them), and a panel has several labels that do
    not overlap. Without ``height``, the labels are at mantissas 1, 2, 3 and 5
    of a view of at most a decade and a half, 1 and 3 of a wider one. Given the
    height of the plot area in points, they are at the densest set of
    ``LABEL_SUBS`` whose neighbouring labels in the view are ``MIN_LABEL_GAP``
    apart (a lower panel drops 3, then more). Call it after the data are drawn.
    """

    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    low, high = ax.get_ylim()
    if height is None:
        subs = (1.0, 2.0, 3.0, 5.0) if math.log10(high / low) <= LABELED_SPAN else (1.0, 3.0)
    else:
        subs = next((c for c in LABEL_SUBS if min_label_gap(c, low, high, height) >= MIN_LABEL_GAP),
                    LABEL_SUBS[-1])
    # subs is already chosen for the panel's height; keep LogLocator's auto-thinning
    # from dropping all ticks on a low panel.
    decades = math.ceil(math.log10(high)) - math.floor(math.log10(low)) + 2
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=subs, numticks=max(decades * len(subs), 10)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(low, high)


def min_label_gap(subs: tuple[float, ...], low: float, high: float, height: float) -> float:
    """Least distance, in the units of ``height``, between neighbouring ticks at mantissas ``subs``
    within the log view ``low``..``high`` drawn ``height`` high (infinite with fewer than two)."""

    span = math.log10(high / low)
    ticks = sorted(m * 10.0 ** d for d in range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)
                   for m in subs if low <= m * 10.0 ** d <= high)
    gaps = [math.log10(b / a) / span * height for a, b in itertools.pairwise(ticks)]
    return min(gaps, default=math.inf)


def reference_below(steps: list[Any], reference: Any, rows: int) -> list[Any]:
    """The legend entries of ``steps`` in ``rows - 1`` rows, with ``reference`` in a last row of its own,
    under the last column of steps; the other cells are blank (column by column, as matplotlib fills them)."""

    from matplotlib.lines import Line2D

    if rows < 2:
        raise ValueError("--reference-below needs at least two legend rows")
    entries = []
    for start in range(0, len(steps), rows - 1):
        own = steps[start:start + rows - 1]
        entries += own + [Line2D([], [], linestyle="none", label="") for _ in range(rows - len(own))]
    entries[-1] = reference
    return entries


def lines_of(series: list[tuple[str, str]], reference: tuple[str, str] | None) -> list[tuple[str, str, str, str]]:
    """``(value, label, color, marker)`` of every line: the steps in order, then the reference."""

    if not series:
        raise ValueError("no --series")
    if len(series) > len(STEP_COLORS):
        raise ValueError(f"at most {len(STEP_COLORS)} steps (--series), got {len(series)}")
    values = [v for v, _ in series] + ([reference[0]] if reference else [])
    if len(set(values)) != len(values):
        raise ValueError(f"a value is given twice: {values}")
    # With fewer steps, the darkest colors with their markers, so that a step keeps the
    # color and marker pairs of the studies' figures.
    colors = STEP_COLORS[len(STEP_COLORS) - len(series):]
    markers = STEP_MARKERS[len(STEP_MARKERS) - len(series):]
    lines = [(v, label, color, marker) for (v, label), color, marker in zip(series, colors, markers)]
    if reference:
        lines.append((reference[0], reference[1], *REFERENCE_STYLE))
    return lines


def plot_ablation(points_csv: Path, target: float, series_column: str, series: list[tuple[str, str]],
                  out_dir: Path, name: str, reference: tuple[str, str] | None = None,
                  panel_column: str | None = None, panels: list[tuple[str, str]] | None = None,
                  width: float = FIGURE_WIDTH, legend_rows: int = LEGEND_ROWS, legend_right: bool = False,
                  title: str = "", aspect: float | None = None, where: list[tuple[str, str]] | None = None,
                  note_unreached: bool = False, ref_below: bool = False) -> Path:
    """Draw the QPS of the lines of ``points_csv`` in one panel (titled ``title``) or one per ``panels``;
    return the PDF path. ``note_unreached`` names in a panel the lines that reach the target nowhere in it;
    ``ref_below`` puts the reference in a legend row of its own (``reference_below``)."""

    check_aspect(aspect)
    if ref_below and (reference is None or legend_right):
        raise ValueError("--reference-below needs --reference and the legend below the panels")
    if ref_below and legend_rows < 2:
        # reference_below refuses it too, but only after the points CSV is written.
        raise ValueError("--reference-below needs at least two legend rows")
    columns, rows = read_rows(points_csv)
    lines = lines_of(series, reference)
    for column, value in where or []:
        if column not in columns:
            raise ValueError(f"{points_csv}: no column {column!r}")
        rows = [r for r in rows if r[column] == value]
    for column in (series_column, panel_column):
        if column is not None and column not in columns:
            raise ValueError(f"{points_csv}: no column {column!r}")
    if (panel_column is None) != (not panels):
        raise ValueError("--panel-column and --panel go together")
    if panels and title:
        raise ValueError("--title is for one panel; give the titles with --panel")
    panel_list = panels or [("", title)]
    label_of = {v: label for v, label, _, _ in lines}
    loaded = []
    for value, panel_title in panel_list:
        mine = [r for r in rows if r[series_column] in label_of and (panel_column is None or r[panel_column] == value)]
        if not mine:
            raise ValueError(f"{points_csv}: no point of the lines" + (f" in panel {value!r}" if panel_column else ""))
        panel_note = f" in panel {value!r}" if panel_column else ""
        for line_value, label, _, _ in lines:
            sels = [r["selectivity_target"] for r in mine if r[series_column] == line_value]
            if len(set(sels)) != len(sels):
                raise ValueError(f"{points_csv}: duplicate selectivity for {label!r}{panel_note} "
                                 f"(filter with --where or split with --panel-column)")
        # Each class (filled, hollow, hidden) must be the one the target gives the point's recall.
        wrong = [r for r in mine if r["point"] != point_class(r["recall_tie"], target)]
        if wrong:
            raise ValueError(f"{points_csv}: target {target:g} does not match the point classes "
                             f"(recall {wrong[0]['recall_tie']:g} is {wrong[0]['point']})")
        # A line that reaches the target nowhere in the panel: left out and named in a note, or an error.
        notes = []
        for line_value, label, _, _ in lines:
            own = [r for r in mine if r[series_column] == line_value]
            if own and not any(r["point"] == "filled" for r in own):
                if not note_unreached:
                    raise ValueError(f"{points_csv}: no point of {label!r} reaches the recall target{panel_note} "
                                     f"(--note-unreached leaves it out with a note)")
                mine = [r for r in mine if r[series_column] != line_value]
                notes.append(label)
        if not mine:
            raise ValueError(f"{points_csv}: no point reaches the recall target{panel_note}")
        loaded.append((panel_title, mine, notes))
    drawn = [r for _, mine, _ in loaded for r in mine]
    missing = [label for v, label, _, _ in lines if not any(r[series_column] == v for r in drawn)]
    if missing:
        raise ValueError(f"{points_csv}: no point of {missing}")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / f"{name}_points.csv", ["panel", "series", *columns],
              [{"panel": title, "series": label_of[r[series_column]], **r} for title, mine, _ in loaded for r in mine])
    return draw(loaded, lines, series_column, target, out_dir / name, width, legend_rows, legend_right, aspect,
                ref_below=ref_below)


def draw(loaded: list[tuple[str, list[dict[str, Any]], list[str]]], lines: list[tuple[str, str, str, str]],
         series_column: str, target: float, stem: Path, width: float, legend_rows: int,
         legend_right: bool, aspect: float | None = None, ref_below: bool = False) -> Path:
    """One row of panels of QPS against selectivity, one line per ``lines``, into ``<stem>.pdf`` and ``.png``;
    the plot area of each panel ``aspect`` (height over width) high if given. Each panel of ``loaded`` is its title, its rows and the
    labels of the lines left out of it, named in a note. Only the points at the target are drawn, and the
    y label states it. With ``ref_below``, the last line is the reference, in a legend row of its own."""

    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    fig, axes = panel_row(len(loaded), width=width, aspect=aspect)
    for ax, (title, rows, notes) in zip(axes, loaded):
        for value, _label, color, marker in lines:
            pts = sorted((r for r in only_at_target(rows) if r[series_column] == value), key=lambda r: r["selectivity_target"])
            st = {"color": color, "marker": marker, "markersize": MARKER_SIZE, "linewidth": LINE_WIDTH,
                  "zorder": 2}
            draw_series(ax, [r["selectivity_target"] for r in pts], [r["qps"] for r in pts],
                        [r["point"] for r in pts], st)
        if notes:
            # The key of each label left out (up to its first colon), below the target everywhere.
            text = "\n".join(f"{label.partition(':')[0]}: Recall$<${target:g}" for label in notes)
            ax.text(0.04, 0.04, text, transform=ax.transAxes, fontsize=SMALL_SIZE, ha="left", va="bottom")
        format_axes(ax, rows)
        ax.xaxis.set_major_formatter(FuncFormatter(decade_label))
        plain_log_axis(ax)
        if title:
            ax.set_title(title, fontsize=LABEL_SIZE, pad=TITLE_PAD)
        ax.tick_params(labelsize=SMALL_SIZE)
        if aspect is not None:
            # Height over width of the plot area, whatever the data's range.
            ax.set_box_aspect(aspect)
    handles = [Line2D([], [], color=color, marker=marker, markersize=MARKER_SIZE, linewidth=LINE_WIDTH, label=label)
               for _value, label, color, marker in lines]
    ylabel = at_target_label(target)

    def relabel() -> None:
        # The panels' heights are final once laid out: label each y axis as densely as they allow.
        for ax in axes:
            plain_log_axis(ax, ax.get_position(original=False).height * fig.get_figheight() * 72.0)

    # Panels of a fixed aspect leave height unused, which fit_height takes out of the figure.
    fit = aspect is not None
    if legend_right:
        return finish(fig, handles, "Selectivity", ylabel, stem, right=True, fit_height=fit,
                      on_layout=relabel)
    compact = width <= FIGURE_WIDTH / 2
    entries = (reference_below(handles[:-1], handles[-1], legend_rows) if ref_below
               else legend_handles(handles, [], rows=legend_rows))
    return finish(fig, entries, "Selectivity", ylabel, stem,
                  rows=legend_rows, compact=compact, fit_height=fit, on_layout=relabel)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--points", type=Path, required=True, help="the points CSV of a study's plot.py")
    parser.add_argument("--target", type=float, required=True,
                        help="recall target of the study")
    parser.add_argument("--series-column", required=True, help="column that names the line of a row")
    parser.add_argument("--series", type=parse_pair, action="append", required=True,
                        help="<value>=<label>: a step of the study, first to last (light to dark)")
    parser.add_argument("--reference", type=parse_pair, help="<value>=<label>: a line in gray that is no step")
    parser.add_argument("--panel-column", help="column that names the panel of a row (default: one panel)")
    parser.add_argument("--panel", type=parse_pair, action="append", default=[],
                        help="<value>=<title>: a panel, left to right; with --panel-column")
    parser.add_argument("--title", default="", help="title of the one panel without --panel-column")
    parser.add_argument("--where", type=parse_pair, action="append", default=[],
                        help="<column>=<value>: keep only the rows that hold it (repeatable, all must hold)")
    parser.add_argument("--note-unreached", action="store_true",
                        help="leave out of a panel a line that reaches the target nowhere in it, with a note "
                             "(default: such a line is an error)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--name", required=True, help="file name stem of the figure")
    parser.add_argument("--width", type=float, default=FIGURE_WIDTH,
                        help=f"width of the figure in inches (default: {FIGURE_WIDTH}, a two-column page)")
    parser.add_argument("--legend-rows", type=int, default=LEGEND_ROWS,
                        help=f"rows of the legend below the panels (default: {LEGEND_ROWS})")
    side = parser.add_mutually_exclusive_group()
    side.add_argument("--legend-right", action="store_true",
                      help="the legend in one column right of the panels (default: below them)")
    side.add_argument("--reference-below", action="store_true",
                      help="in the legend below, the reference in a last row of its own, under the last steps")
    shape = parser.add_mutually_exclusive_group()
    shape.add_argument("--aspect", type=float,
                       help="height over width of the plot area of every panel (default: as the layout gives)")
    shape.add_argument("--square", action="store_const", const=1.0, dest="aspect",
                       help="a square plot area in every panel (--aspect 1)")
    args = parser.parse_args(argv)
    print(plot_ablation(args.points, args.target, args.series_column, args.series, args.out, args.name,
                        reference=args.reference, panel_column=args.panel_column, panels=args.panel,
                        width=args.width, legend_rows=args.legend_rows, legend_right=args.legend_right,
                        title=args.title, aspect=args.aspect, where=args.where,
                        note_unreached=args.note_unreached, ref_below=args.reference_below))
    return 0


if __name__ == "__main__":
    sys.exit(main())
