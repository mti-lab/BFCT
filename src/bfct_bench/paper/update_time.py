"""Update time: the update times of several dynamic experiments side by side, with one legend.

Usage:

    python -m bfct_bench.paper.update_time --panel "Insert=<update_times.csv>" \\
        --panel "Delete=<update_times.csv>" --panel "Attribute update=<update_times.csv>" \\
        --out <dir> --name <name> [--skip <method> ...] [--panel-skip "<title>=<method>,..." ...] \\
        [--minmax] [--tails <percentile> ...]

Each ``--panel`` gives the title drawn above a panel and the
``update_times.csv`` of one dynamic experiment (in the ``results/`` directory
of its experiment directory). The panels are drawn in the order given, left
to right, each as wide as its columns: a single box or a batch point set
has the same width in every panel. Each panel draws what the experiment's ``<name>_update_time`` figure
draws (``plot_costs.draw_group``), every stage pooled: one slot per series
with the ``single`` samples as a box and the ``batch`` samples as points, on a
log axis with its own ticks. Unlike the pipeline's figure, the outline,
whiskers and median of a box (and the mean line of batch points) are drawn in
a darker shade of the method's color (``EDGE_SHADE``), not black, so that a
flat box still shows its method. The method names are the x tick labels, in the
same shade; the shared legend below the panels names the marks (single,
batch) only. The y label is shared. ``--skip`` leaves methods out of every
panel, ``--panel-skip`` out of one panel; a name that is not in the panels
(or not in that panel) is refused. The whiskers of a box are at the 1st and
99th percentiles, as in the pipeline's figure (``plot_costs.WHISKER_PERCENTILES``),
or, with ``--minmax``, at the smallest and largest samples, so that every
sample is within them (``MINMAX_WHISKERS``). ``--tails`` adds a dot to each box
at each of the given percentiles (0 is the smallest sample, 100 the largest),
to show the rare updates outside the whiskers: with this many samples, drawing
all of them (2% of a box) would only give a solid line.

The samples are read row by row and only the times are kept, since an
``update_times.csv`` holds one row per updated item (millions of rows).

Besides ``<name>.pdf`` (with a ``.png``), ``<name>_stats.csv`` holds what each
panel draws, one row per drawn group (``STATS_COLUMNS``): the panel's title,
the columns of the pipeline's ``<name>_update_time.csv`` for the samples of
every stage pooled (``plot_costs.UPDATE_COLUMNS`` without ``problem`` and
``stage``; the whiskers at the percentiles drawn, given in ``whisker_percentiles``),
and, for a group drawn as points (``batch``, or ``single`` with fewer than
``MIN_BOX_SAMPLES`` samples), every point in ``points``, ``;``-separated. For a
box, ``tail_percentiles`` and ``tail_values`` give the dots of ``--tails``. The
samples of a box are not written.
"""

from __future__ import annotations

import argparse
import csv
import sys
from array import array
from pathlib import Path
from typing import Any

import numpy as np

from ..plot import method_style
from ..plot_costs import (
    BATCH_MARKER,
    BATCH_SIZE,
    COLUMN,
    MIN_BOX_SAMPLES,
    TIMER_FLOOR_SEC,
    UPDATE_COLUMNS,
    WHISKER_PERCENTILES,
    Group,
    decade_ticks,
    draw_group,
    series_label,
    size_text,
    slot_layout,
)
from ..problem import write_csv
from .common import LABEL_SIZE, SMALL_SIZE, TITLE_PAD, finish, panel_row
from .panels import parse_panel

# Share of a method's color kept in the outlines of its marks (the rest is black):
# a box spans little of a panel, so its outline, not its fill, shows the method.
EDGE_SHADE = 0.65
# Space between the method names and the legend below, in font sizes (matplotlib's borderaxespad),
# in place of common.LEGEND_GAP: with no x label between them, that gap looks wider than the
# other figures' gap under their x label.
LEGEND_PAD = 0.2
# Height of the figure before it is cropped, in inches (common.panel_row's height): a little
# lower than common.PANEL_HEIGHT, since a paper's page has little height to spare.
FIGURE_HEIGHT = 1.8

# Whisker percentiles of ``--minmax``: every sample is within the whiskers.
MINMAX_WHISKERS = (0.0, 100.0)
# Columns of ``<name>_stats.csv``: one row per drawn group.
STATS_COLUMNS = ["panel", *(c for c in UPDATE_COLUMNS if c not in ("problem", "stage")), "whisker_percentiles",
                 "tail_percentiles", "tail_values", "points"]
# Marker size of the dots of ``--tails``, in points: smaller than a batch point.
TAIL_SIZE = 2.2


def read_groups(update_times_csv: Path, skip: set[str] | frozenset[str] = frozenset(),
                seen: set[str] | None = None) -> list[Group]:
    """The samples of ``update_times_csv`` by series and execution, every stage pooled.

    As ``plot_costs.update_groups(rows, by_stage=False)``, without holding the
    rows: samples that are not positive are raised to ``TIMER_FLOOR_SEC``. The
    methods in ``skip`` are left out; every method of the file, skipped or
    not, is added to ``seen`` when given (to check the names to skip).
    """

    seconds: dict[tuple[str, str], array] = {}
    first: dict[tuple[str, str], dict[str, str]] = {}
    sizes: dict[tuple[str, str], dict[str, int]] = {}
    with update_times_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if seen is not None:
                seen.add(r["method_name"])
            if r["method_name"] in skip:
                continue
            key = (series_label(r["method_name"], r["update_params"]), r["execution"])
            if key not in seconds:
                seconds[key], sizes[key] = array("d"), {}
                first[key] = {k: r[k] for k in ("method_name", "update_params", "op")}
            seconds[key].append(float(r["seconds"]))
            sizes[key][r["op_id"]] = int(r["count"])
    groups = []
    for (series, execution), values in seconds.items():
        raw = np.frombuffer(values, dtype=np.float64)
        groups.append(Group(series=series, method_name=first[(series, execution)]["method_name"],
                            update_params=first[(series, execution)]["update_params"],
                            op=first[(series, execution)]["op"], execution=execution, stage=None,
                            values=np.where(raw > 0.0, raw, TIMER_FLOOR_SEC),
                            clipped=int(np.count_nonzero(raw <= 0.0)),
                            batch_sizes=tuple(sorted(sizes[(series, execution)].values()))))
    if len({g.op for g in groups}) > 1:
        raise ValueError(f"{update_times_csv}: more than one update operation")
    return groups


def tail_label(tails: tuple[float, ...]) -> str:
    """The legend entry of the dots at the percentiles ``tails``: ``p99.9, p99.99, max``."""

    return ", ".join({0.0: "min", 100.0: "max"}.get(p, f"p{p:g}") for p in tails)


def mark_handles(groups: list[Group], tails: tuple[float, ...] = ()) -> list[Any]:
    """Legend entries for the marks of any panel: a box for single, diamonds for batch.

    Crosses (single with fewer than ``MIN_BOX_SAMPLES`` samples) get an entry
    only when a panel draws them, and so do the dots at the percentiles
    ``tails`` of a box.
    """

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = []
    if any(g.is_box and g.values.size >= MIN_BOX_SAMPLES for g in groups):
        handles.append(Patch(facecolor=(0.5, 0.5, 0.5, 0.45), edgecolor=shade("gray"), label="single"))
        if tails:
            handles.append(Line2D([], [], color=shade("gray"), marker="o", markersize=TAIL_SIZE,
                                  markeredgewidth=0, linestyle="none", label=f"outliers ({tail_label(tails)})"))
    if any(g.is_box and g.values.size < MIN_BOX_SAMPLES for g in groups):
        handles.append(Line2D([], [], color="gray", marker="x", linestyle="none",
                              label=f"single (< {MIN_BOX_SAMPLES} samples)"))
    if any(not g.is_box for g in groups):
        handles.append(Line2D([], [], color="gray", marker=BATCH_MARKER, markersize=BATCH_SIZE ** 0.5,
                              markeredgewidth=0, linestyle="none", label="batch"))
    return handles


def shade(color: str) -> tuple[float, float, float]:
    """``color`` darkened toward black, keeping ``EDGE_SHADE`` of it."""

    from matplotlib.colors import to_rgb

    return tuple(EDGE_SHADE * c for c in to_rgb(color))


def panel_width(groups: list[Group]) -> float:
    """The x extent of a panel: its columns, with a gap between two slots and half a gap at each end."""

    return slot_layout(groups).width


def stats_rows(title: str, groups: list[Group], whiskers: tuple[float, float],
               tails: tuple[float, ...] = ()) -> list[dict[str, Any]]:
    """The rows of ``<name>_stats.csv`` for one panel, in the order of its slots (single before batch)."""

    order = slot_layout(groups).order
    rows = []
    for g in sorted(groups, key=lambda g: (order.index(g.series), not g.is_box)):
        drawn_as_points = not g.is_box or g.values.size < MIN_BOX_SAMPLES
        dots = () if drawn_as_points else tails
        rows.append({"panel": title, "series": g.series, "method_name": g.method_name,
                     "update_params": g.update_params, "op": g.op, "execution": g.execution,
                     "n": g.values.size, "clipped": g.clipped, **g.stats(whiskers),
                     "batch_sizes": size_text(g.batch_sizes),
                     "whisker_percentiles": f"{whiskers[0]:g};{whiskers[1]:g}",
                     "tail_percentiles": ";".join(f"{p:g}" for p in dots),
                     "tail_values": ";".join(repr(float(v)) for v in np.percentile(g.values, dots)),
                     "points": ";".join(repr(float(v)) for v in g.values) if drawn_as_points else ""})
    return rows


def parse_panel_skip(text: str) -> tuple[str, set[str]]:
    """``"<title>=<method>,<method>"`` as ``(title, methods)``."""

    title, sep, methods = text.partition("=")
    names = {m for m in methods.split(",") if m}
    if not sep or not title or not names:
        raise argparse.ArgumentTypeError(f"expected <title>=<method>[,<method>...], got {text!r}")
    return title, names


def draw_panel(ax: Any, groups: list[Group], whiskers: tuple[float, float] = WHISKER_PERCENTILES,
               tails: tuple[float, ...] = ()) -> None:
    """One slot per series, as ``plot_costs.draw_update_by_method``, with the series as x tick labels.

    The whiskers of a box are at the percentiles ``whiskers``, with a
    dot at each of the percentiles ``tails``.
    """

    layout = slot_layout(groups)
    names = list(dict.fromkeys(g.method_name for g in groups))
    for series in layout.order:
        for g in (g for g in groups if g.series == series):
            color = method_style(g.method_name, names)["color"]
            x = layout.x[(series, g.is_box)]
            draw_group(ax, g, x, COLUMN, color, edge=shade(color), whiskers=whiskers)
            if tails and g.is_box and g.values.size >= MIN_BOX_SAMPLES:
                ax.plot([x] * len(tails), np.percentile(g.values, tails), color=shade(color), marker="o",
                        markersize=TAIL_SIZE, markeredgewidth=0, linestyle="none", zorder=2)
    ax.set_xticks(layout.ticks, layout.order, rotation=30, ha="right")
    of = {g.series: g.method_name for g in groups}
    for label, series in zip(ax.get_xticklabels(), layout.order):
        label.set_color(shade(method_style(of[series], names)["color"]))
    ax.set_xlim(0.0, layout.width)
    ax.set_yscale("log")
    ax.autoscale_view()
    decade_ticks(ax)
    ax.grid(True, axis="y", which="major", linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)


def plot_update_time(panels: list[tuple[str, Path]], out_dir: Path, name: str,
                     skip: set[str] | frozenset[str] = frozenset(),
                     panel_skip: dict[str, set[str]] | None = None,
                     whiskers: tuple[float, float] = WHISKER_PERCENTILES,
                     tails: tuple[float, ...] = ()) -> Path:
    """Draw the update times of ``panels`` (``(title, update_times.csv)``, left to right); return the PDF path.

    The methods in ``skip`` are left out of every panel, those in
    ``panel_skip[title]`` out of that panel. A method to skip must be in some
    panel (``skip``) or in that panel (``panel_skip``), so that a misspelled
    name is not silently kept. The whiskers of a box are at the percentiles
    ``whiskers`` (``MINMAX_WHISKERS``: the smallest and largest samples), and
    each box gets a dot at each of the percentiles ``tails``, listed in
    ascending order in the legend and the CSV, whatever the order given.
    """

    if not panels:
        raise ValueError("no panels")
    panel_skip = panel_skip or {}
    tails = tuple(sorted(set(tails)))
    unknown = set(panel_skip) - {title for title, _ in panels}
    if unknown:
        raise ValueError(f"--panel-skip names no panel: {sorted(unknown)}")
    loaded = []
    every: set[str] = set()
    for title, path in panels:
        seen: set[str] = set()
        groups = read_groups(path, set(skip) | panel_skip.get(title, set()), seen)
        missing = panel_skip.get(title, set()) - seen
        if missing:
            raise ValueError(f"--panel-skip {title}: no such method in {path}: {sorted(missing)}")
        every |= seen
        if not groups:
            raise ValueError(f"{path}: no update times")
        loaded.append((title, groups))
    missing = set(skip) - every
    if missing:
        raise ValueError(f"--skip: no such method in any panel: {sorted(missing)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / f"{name}_stats.csv", STATS_COLUMNS,
              [r for title, groups in loaded for r in stats_rows(title, groups, whiskers, tails)])
    fig, axes = panel_row(len(loaded), [panel_width(groups) for _, groups in loaded], height=FIGURE_HEIGHT)
    for ax, (title, groups) in zip(axes, loaded):
        draw_panel(ax, groups, whiskers, tails)
        ax.set_title(title, fontsize=LABEL_SIZE, pad=TITLE_PAD)
        ax.tick_params(labelsize=SMALL_SIZE)
    handles = mark_handles([g for _, groups in loaded for g in groups], tails)
    # The panels keep the layout's height; fit_height hangs the legend right under the method names,
    # LEGEND_PAD below them.
    return finish(fig, handles, None, "Update latency per item (s)", out_dir / name, rows=1, fit_height=True,
                  legend_pad=LEGEND_PAD)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel", type=parse_panel, action="append", required=True,
                        help="<title>=<update_times.csv>; repeat, left to right")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--name", required=True, help="file name of the figure")
    parser.add_argument("--skip", nargs="*", default=[], help="methods left out of every panel")
    parser.add_argument("--panel-skip", type=parse_panel_skip, action="append", default=[],
                        help="<title>=<method>[,<method>...]: methods left out of that panel; repeatable")
    parser.add_argument("--minmax", action="store_true",
                        help="whiskers at the smallest and largest samples (default: the 1st and 99th percentiles)")
    parser.add_argument("--tails", type=float, nargs="*", default=[], metavar="PERCENTILE",
                        help="draw a dot at each of these percentiles of a box (0: the smallest sample, "
                             "100: the largest)")
    args = parser.parse_args(argv)
    panel_skip: dict[str, set[str]] = {}
    for title, methods in args.panel_skip:
        panel_skip.setdefault(title, set()).update(methods)
    whiskers = MINMAX_WHISKERS if args.minmax else WHISKER_PERCENTILES
    print(plot_update_time(args.panel, args.out, args.name, skip=set(args.skip), panel_skip=panel_skip,
                           whiskers=whiskers, tails=tuple(args.tails)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
