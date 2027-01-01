"""Plot: build time, index size and memory per method, and update times.

Usage:

    python -m bfct_bench.plot_costs --results <results.csv> --selection <selection.json> --out <dir>
    python -m bfct_bench.plot_costs --update-times <update_times.csv> --out <dir> --name <name>

Static experiment (``--results`` and ``--selection``): one bar per method with
a chosen value, from the production run at that value (the run the QPS figure
plots), on a log axis:

- ``<name>_build_time``: ``build_time_sec`` (for a loaded index, the time
  recorded when it was built);
- ``<name>_index_size``: ``index_size_bytes`` in MiB;
- ``<name>_memory``: ``search_rss_bytes`` in MiB, the peak memory from the
  end of the build (or load) to the end of the searches.

The CSV also holds ``aux_size_bytes`` (the structures the benchmark adds to a
method for its conditions, not part of ``index_size_bytes``) and
``post_build_rss_bytes``.

The values are written as ``<name>_costs.csv``. A method without a positive
value is left out of that figure with a warning.

Dynamic experiment (``--update-times``): the samples of ``update_times.csv``
as box plots, on a log axis. One slot per series: the method, with the keys of
its update setting other than ``execution`` when it has any. A slot has one
column per execution the series has: the ``single`` samples (one per item) are
a box in the left column and the ``batch`` samples (one per operation: its
time divided by its item count) are points in the right one, as they are
different statistics; a series with one execution gets a slot of one column:

- a box spans the quartiles, with the median as a line and whiskers at the
  1st and 99th percentiles (NumPy's linear interpolation on the raw values);
  samples outside the whiskers are not drawn. With fewer than
  ``MIN_BOX_SAMPLES`` samples, every sample is drawn as a cross instead;
- every batch sample is a filled diamond, spread evenly across its column,
  with a short black line at their mean when there are two or more.

``<name>_update_time`` has one slot per series over every stage.
``<name>_update_time_by_stage`` (with more than one stage) has the stages on
the x-axis and one slot per series at each stage; the batch means of a series
are joined across stages. The statistics of every box and point set are
written as ``<name>_update_time.csv``. Samples that are not positive cannot
be drawn on a log axis: they are raised to ``TIMER_FLOOR_SEC`` (in the figure
and in the statistics of the CSV, not in ``update_times.csv``) and counted in
the CSV (``clipped``). The methods given to ``skip`` (``--skip``) are left
out of both figures; the CSV keeps them.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .plot import method_style, write_figure
from .problem import write_csv
from .search_param import get_param

BYTES_PER_MIB = 1024.0 * 1024.0
# A log axis of a bar chart has no zero for the bars to stand on: its ends are
# the powers of ten around the bar tops, at least this many decades away.
BAR_DECADE_MARGIN = 0.1

# The bar figures: file name suffix, results.csv column, divisor to the plotted unit, y-axis label.
BAR_FIGURES = (
    ("_build_time", "build_time_sec", 1.0, "Build time (s)"),
    ("_index_size", "index_size_bytes", BYTES_PER_MIB, "Index size (MiB)"),
    ("_memory", "search_rss_bytes", BYTES_PER_MIB, "Search memory (MiB)"),
)
# The run-level values of a cost row, from the run's summary.json.
COST_KEYS = ("build_time_sec", "index_size_bytes", "aux_size_bytes", "search_rss_bytes", "post_build_rss_bytes",
             "peak_rss_bytes", "index_source", "build_host_match")
COST_COLUMNS = ["problem", "method_name", "param", "value", *COST_KEYS]

# Box statistics of the update-time figures.
WHISKER_PERCENTILES = (1.0, 99.0)
MIN_BOX_SAMPLES = 5
# Marker of the batch samples: a diamond, so that they do not look like the round dots of a box's
# outliers in the paper's figure. The size (points^2) gives it about the area of a circle of 14.
BATCH_MARKER = "D"
BATCH_SIZE = 11.0
# The runners time with a clock of 1 ns resolution; samples <= 0 are drawn at this value.
TIMER_FLOOR_SEC = 1e-9
# Width of the slots of one x position (a series, or a stage of the by-stage
# figure); the rest of the unit is the gap to the next.
SLOT_WIDTH = 0.8
# The figure over every stage (``slot_layout``): each column (a box or a batch
# point set) is half a two-execution slot wide, and two slots are GAP apart.
COLUMN = SLOT_WIDTH / 2.0
GAP = 1.0 - SLOT_WIDTH

UPDATE_COLUMNS = ["problem", "series", "method_name", "update_params", "op", "execution", "stage", "n",
                  "clipped", "mean", "median", "q1", "q3", "whisker_low", "whisker_high", "batch_sizes"]


def bar_limits(values: list[float]) -> tuple[float, float]:
    """The powers of ten around ``values``, at least ``BAR_DECADE_MARGIN`` decades from the extremes."""

    low, high = math.log10(min(values)), math.log10(max(values))
    bottom = math.floor(low)
    if low - bottom < BAR_DECADE_MARGIN:
        bottom -= 1
    top = math.ceil(high)
    if top - high < BAR_DECADE_MARGIN:
        top += 1
    return 10.0 ** bottom, 10.0 ** top


def decade_ticks(ax: Any) -> None:
    """Label a log y-axis at powers of ten only, widening a view that holds fewer than two of them."""

    from matplotlib.ticker import LogLocator, NullFormatter

    low, high = ax.get_ylim()
    if 0.0 < low < high and math.floor(math.log10(high)) - math.ceil(math.log10(low)) < 1:
        ax.set_ylim(10.0 ** math.floor(math.log10(low)), 10.0 ** math.ceil(math.log10(high)))
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_minor_formatter(NullFormatter())


def method_order(names: list[str]) -> list[str]:
    """``names`` in the legend order of the QPS figure (``plot.method_style``)."""

    return sorted(names, key=lambda m: method_style(m, names)["order"])


# --- Build time, index size and memory -------------------------------------------------------------


def number(text: str) -> float | None:
    return float(text) if text not in ("", None) else None


def cost_rows(results_csv: Path, selection: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per method with a chosen value: the run-level values of its run at that value.

    These values come from the run's ``summary.json``, so every row of the run
    has the same ones; a run that disagrees with itself is an error.
    """

    with results_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for entry in selection["methods"]:
        if entry.get("status") != "ok" or "chosen" not in entry:
            continue
        mine = [r for r in rows if r["method_name"] == entry["method_name"] and r["status"] == "ok"
                and get_param(json.loads(r["search_params"]), entry["param"]) == entry["chosen"]]
        if not mine:
            continue
        # Every column is in results.csv (RESULT_COLUMNS): a missing one is a KeyError, not a silent None.
        distinct = {tuple(r[k] for k in COST_KEYS) for r in mine}
        if len(distinct) != 1:
            raise ValueError(f"{entry['method_name']}: the rows at {entry['param']}={entry['chosen']} "
                             f"have different build, size or memory values")
        r = mine[0]
        out.append({"problem": r["problem"], "method_name": entry["method_name"], "param": entry["param"],
                    "value": entry["chosen"], **{k: r[k] for k in COST_KEYS}})
    return out


def draw_bars(rows: list[dict[str, Any]], column: str, divisor: float, ylabel: str, stem: Path,
              title: str) -> Path | None:
    """One bar per row with a positive ``column``, in the method colors; ``None`` if there is none."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = []
    for r in rows:
        value = number(r[column])
        if value is None or not value > 0:
            # A log axis cannot hold it, and a cost that is not positive is a measurement failure.
            warnings.warn(f"{stem.name}: {r['method_name']} has no positive {column} ({r[column]!r}), left out",
                          stacklevel=2)
            continue
        shown.append((r["method_name"], value / divisor))
    if not shown:
        return None
    names = method_order([m for m, _ in shown])
    heights = dict(shown)
    fig, ax = plt.subplots(figsize=(max(3.0, 0.6 * len(names) + 1.5), 3.6))
    ax.bar(range(len(names)), [heights[m] for m in names], width=0.7,
           color=[method_style(m, names)["color"] for m in names])
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yscale("log")
    ax.set_ylim(*bar_limits(list(heights.values())))
    decade_ticks(ax)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.grid(True, axis="y", which="major", linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    return write_figure(fig, stem)


def plot_costs(results_csv: Path, selection_json: Path, out_dir: Path, name: str) -> list[Path]:
    """Draw the bar figures of one static experiment (``BAR_FIGURES``); return their PDF paths."""

    rows = cost_rows(results_csv, json.loads(selection_json.read_text(encoding="utf-8")))
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / f"{name}_costs.csv", COST_COLUMNS, rows)
    pdfs = [draw_bars(rows, column, divisor, label, out_dir / f"{name}{suffix}", name)
            for suffix, column, divisor, label in BAR_FIGURES]
    return [p for p in pdfs if p is not None]


# --- Update times ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Group:
    """The samples of one series and execution (at one stage, or over every stage)."""

    series: str
    method_name: str
    update_params: str
    op: str
    execution: str
    stage: int | None
    values: np.ndarray  # raised to TIMER_FLOOR_SEC where not positive
    clipped: int
    batch_sizes: tuple[int, ...]  # items per operation, one per measured operation

    @property
    def is_box(self) -> bool:
        return self.execution != "batch"

    def stats(self, whiskers: tuple[float, float] = WHISKER_PERCENTILES) -> dict[str, float]:
        """Mean, quartiles and whiskers (at the percentiles ``whiskers``) of the raw samples, with linear
        interpolation."""

        low, high = whiskers
        q1, median, q3, w_low, w_high = np.percentile(self.values, [25.0, 50.0, 75.0, low, high])
        return {"mean": float(np.mean(self.values)), "median": float(median), "q1": float(q1),
                "q3": float(q3), "whisker_low": float(w_low), "whisker_high": float(w_high)}


def series_label(method_name: str, update_params: str) -> str:
    """The method, with the keys of its update setting other than ``execution``: ``BFCT (k=v)``."""

    extra = {k: v for k, v in json.loads(update_params or "{}").items() if k != "execution"}
    if not extra:
        return method_name
    return f"{method_name} ({', '.join(f'{k}={json.dumps(v)}' for k, v in sorted(extra.items()))})"


def update_groups(rows: list[dict[str, str]], by_stage: bool) -> list[Group]:
    """Group the samples by series, execution and, with ``by_stage``, stage."""

    keyed: dict[tuple, list[dict[str, str]]] = {}
    for r in rows:
        series = series_label(r["method_name"], r["update_params"])
        key = (series, r["execution"], int(r["stage"]) if by_stage else None)
        keyed.setdefault(key, []).append(r)
    groups = []
    for (series, execution, stage), mine in keyed.items():
        raw = np.array([float(r["seconds"]) for r in mine], dtype=np.float64)
        clipped = int(np.count_nonzero(raw <= 0.0))
        sizes = {r["op_id"]: int(r["count"]) for r in mine}
        groups.append(Group(series=series, method_name=mine[0]["method_name"],
                            update_params=mine[0]["update_params"], op=mine[0]["op"], execution=execution,
                            stage=stage, values=np.where(raw > 0.0, raw, TIMER_FLOOR_SEC), clipped=clipped,
                            batch_sizes=tuple(sorted(sizes.values()))))
    return groups


def series_order(groups: list[Group]) -> list[str]:
    """Series in the method order of the QPS figure, then by label."""

    methods = method_order(list(dict.fromkeys(g.method_name for g in groups)))
    of = {g.series: g.method_name for g in groups}
    return sorted(of, key=lambda s: (methods.index(of[s]), s))


def size_text(sizes: tuple[int, ...]) -> str:
    """One batch size, or the range when the operations differ."""

    low, high = min(sizes), max(sizes)
    return f"{low:,}" if low == high else f"{low:,}-{high:,}"


def series_columns(groups: list[Group]) -> dict[str, list[bool]]:
    """The columns of each series' slot: ``is_box`` of each execution it has, the box (single) first.

    A series with both executions gets two columns, with one only one, over
    every stage, so that a series keeps its columns in the by-stage figure.
    """

    kinds: dict[str, set[bool]] = {}
    for g in groups:
        kinds.setdefault(g.series, set()).add(g.is_box)
    return {s: sorted(k, reverse=True) for s, k in kinds.items()}


@dataclass(frozen=True)
class SlotLayout:
    """The x positions of the figure over every stage (``slot_layout``)."""

    order: list[str]  # the series, left to right
    x: dict[tuple[str, bool], float]  # centre of the column of each (series, is_box)
    ticks: list[float]  # centre of each series' slot, in ``order``
    width: float  # x extent: every slot, with half a gap at each end


def slot_layout(groups: list[Group]) -> SlotLayout:
    """One slot per series, as wide as its columns (``series_columns``), ``GAP`` between two slots."""

    order = series_order(groups)
    columns = series_columns(groups)
    left, x, ticks = GAP / 2.0, {}, []
    for series in order:
        kinds = columns[series]
        for i, is_box in enumerate(kinds):
            x[(series, is_box)] = left + (i + 0.5) * COLUMN
        ticks.append(left + len(kinds) * COLUMN / 2.0)
        left += len(kinds) * COLUMN + GAP
    return SlotLayout(order=order, x=x, ticks=ticks, width=sum(len(columns[s]) * COLUMN + GAP for s in order))


def spread(n: int, center: float, width: float) -> np.ndarray:
    """``n`` x positions spread evenly over ``width`` around ``center`` (not random, so reproducible)."""

    if n == 1:
        return np.array([center])
    return np.linspace(center - width / 2.0, center + width / 2.0, n)


def draw_group(ax: Any, g: Group, x: float, half: float, color: str, edge: str | None = None,
               whiskers: tuple[float, float] = WHISKER_PERCENTILES) -> float:
    """Draw one group in a column centred at ``x`` and ``half`` wide; return ``x``.

    The whiskers of a box are at the percentiles ``whiskers`` (``(0, 100)``:
    the smallest and largest samples, so that no sample is outside them).

    The box outline, whiskers, median and batch mean line are black, or
    ``edge`` when given (a box then keeps its outline opaque over the
    translucent fill, so that a flat box still shows its method's color;
    without ``edge``, the whole box is translucent).
    """

    from matplotlib.colors import to_rgba

    line = "black" if edge is None else edge

    if not g.is_box:
        ax.scatter(spread(g.values.size, x, half * 0.6), g.values, marker=BATCH_MARKER, s=BATCH_SIZE, color=color,
                   alpha=0.8, linewidths=0, zorder=3)
        if g.values.size > 1:
            ax.hlines(float(np.mean(g.values)), x - half * 0.4, x + half * 0.4, colors=line,
                      linewidths=0.9, zorder=4)
    elif g.values.size < MIN_BOX_SAMPLES:
        ax.scatter(spread(g.values.size, x, half * 0.6), g.values, marker="x", s=14, color=color,
                   linewidths=1.0, zorder=3)
    else:
        s = g.stats(whiskers)
        artists = ax.bxp([{"med": s["median"], "q1": s["q1"], "q3": s["q3"], "whislo": s["whisker_low"],
                           "whishi": s["whisker_high"], "fliers": []}],
                         positions=[x], widths=half * 0.8, showfliers=False, patch_artist=True,
                         manage_ticks=False, medianprops={"color": "black", "linewidth": 1.0})
        for patch in artists["boxes"]:
            if edge is None:
                # The whole box translucent, its black outline too.
                patch.set_facecolor(color)
                patch.set_alpha(0.45)
            else:
                # The alpha in the fill color only, so that the outline stays opaque.
                patch.set_facecolor(to_rgba(color, 0.45))
                patch.set_edgecolor(edge)
        if edge is not None:
            for artist in artists["whiskers"] + artists["caps"] + artists["medians"]:
                artist.set_color(edge)
    return x


def kind_legend(groups: list[Group]) -> list[Any]:
    """Legend entries for the marks: a box for single, diamonds for batch, crosses for few single samples."""

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = []
    if any(g.is_box and g.values.size >= MIN_BOX_SAMPLES for g in groups):
        handles.append(Patch(facecolor="gray", alpha=0.45, edgecolor="black",
                             label=f"single (box: quartiles, whiskers p{WHISKER_PERCENTILES[0]:g}"
                                   f"–p{WHISKER_PERCENTILES[1]:g})"))
    if any(g.is_box and g.values.size < MIN_BOX_SAMPLES for g in groups):
        handles.append(Line2D([], [], color="gray", marker="x", linestyle="none",
                              label=f"single (< {MIN_BOX_SAMPLES} samples)"))
    if any(not g.is_box for g in groups):
        handles.append(Line2D([], [], color="gray", marker=BATCH_MARKER, linestyle="none",
                              label="batch (one per operation; line: mean)"))
    return handles


def axis_labels(ax: Any, groups: list[Group], title: str) -> None:
    ax.set_yscale("log")
    ax.autoscale_view()
    decade_ticks(ax)
    ax.set_ylabel("Update time per item (s)")
    ax.set_title(f"{title} ({groups[0].op})", fontsize=9)
    ax.grid(True, axis="y", which="major", linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)


def draw_update_by_method(groups: list[Group], stem: Path, title: str) -> Path:
    """One slot per series, every stage pooled."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layout = slot_layout(groups)
    names = list(dict.fromkeys(g.method_name for g in groups))
    fig, ax = plt.subplots(figsize=(max(3.5, 0.9 * layout.width + 1.5), 3.6))
    for series in layout.order:
        for g in (g for g in groups if g.series == series):
            draw_group(ax, g, layout.x[(series, g.is_box)], COLUMN, method_style(g.method_name, names)["color"])
    ax.set_xticks(layout.ticks, layout.order, rotation=30, ha="right", fontsize=8)
    ax.set_xlim(0.0, layout.width)
    axis_labels(ax, groups, title)
    ax.legend(handles=kind_legend(groups), fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5),
              frameon=False)
    return write_figure(fig, stem)


def draw_update_by_stage(groups: list[Group], stem: Path, title: str) -> Path:
    """The stages on the x-axis, one slot per series at each stage; batch means joined across stages."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    order = series_order(groups)
    names = list(dict.fromkeys(g.method_name for g in groups))
    stages = sorted({g.stage for g in groups})
    columns = series_columns(groups)
    # The columns of every series share the slot of a stage; a series with one execution takes one.
    column = SLOT_WIDTH / sum(len(columns[s]) for s in order)
    first = {}
    count = 0
    for series in order:
        first[series] = count
        count += len(columns[series])
    # Wide enough for every column, but bounded so that a figure of many stages stays readable on a page.
    fig, ax = plt.subplots(figsize=(min(14.0, max(6.0, 0.12 * len(stages) * len(order) + 3.0)), 3.6))
    handles = []
    for series in order:
        mine = [g for g in groups if g.series == series]
        color = method_style(mine[0].method_name, names)["color"]
        means = []
        for i, stage in enumerate(stages):
            for g in (g for g in mine if g.stage == stage):
                x = i - SLOT_WIDTH / 2.0 + (first[series] + columns[series].index(g.is_box) + 0.5) * column
                draw_group(ax, g, x, column, color)
                if not g.is_box:
                    means.append((x, float(np.mean(g.values))))
        if len(means) > 1:
            ax.plot([x for x, _ in means], [y for _, y in means], color=color, linewidth=0.8, zorder=2)
        handles.append(Patch(facecolor=color, alpha=0.7, label=series))
    ax.set_xticks(range(len(stages)), [str(s) for s in stages])
    ax.set_xlim(-0.6, len(stages) - 0.4)
    ax.set_xlabel("Stage")
    axis_labels(ax, groups, title)
    ax.legend(handles=handles + kind_legend(groups), fontsize=7, loc="center left",
              bbox_to_anchor=(1.02, 0.5), frameon=False)
    return write_figure(fig, stem)


def plot_update_times(update_times_csv: Path, out_dir: Path, name: str,
                      skip: set[str] | frozenset[str] = frozenset()) -> list[Path]:
    """Draw the update-time figures of one dynamic experiment; return their PDF paths (none without samples).

    The methods in ``skip`` are left out of the figures, not of the CSV.
    """

    with update_times_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    if len({r["op"] for r in rows}) != 1:
        raise ValueError(f"{update_times_csv}: more than one update operation")
    pooled, staged = update_groups(rows, by_stage=False), update_groups(rows, by_stage=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    order = series_order(pooled)
    stats = []
    for g in sorted(pooled + staged, key=lambda g: (order.index(g.series), g.stage is not None, g.stage or 0,
                                                    not g.is_box)):
        stats.append({"problem": rows[0]["problem"], "series": g.series, "method_name": g.method_name,
                      "update_params": g.update_params, "op": g.op, "execution": g.execution,
                      "stage": "" if g.stage is None else g.stage, "n": g.values.size, "clipped": g.clipped,
                      **g.stats(), "batch_sizes": size_text(g.batch_sizes)})
    write_csv(out_dir / f"{name}_update_time.csv", UPDATE_COLUMNS, stats)
    pooled = [g for g in pooled if g.method_name not in skip]
    staged = [g for g in staged if g.method_name not in skip]
    if not pooled:
        return []
    pdfs = [draw_update_by_method(pooled, out_dir / f"{name}_update_time", name)]
    if len({g.stage for g in staged}) > 1:
        pdfs.append(draw_update_by_stage(staged, out_dir / f"{name}_update_time_by_stage", name))
    return pdfs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, help="results.csv of a static experiment (with --selection)")
    parser.add_argument("--selection", type=Path, help="selection.json of the pipeline (with --results)")
    parser.add_argument("--update-times", type=Path, help="update_times.csv of a dynamic experiment")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--name", default=None, help="file name (default: the experiment name in --selection)")
    parser.add_argument("--skip", nargs="*", default=[], help="methods left out of the update-time figures")
    args = parser.parse_args(argv)
    if (args.results is None) != (args.selection is None):
        parser.error("--results and --selection go together")
    if args.results is None and args.update_times is None:
        parser.error("give --results and --selection, or --update-times")
    name = args.name
    if name is None:
        if args.selection is None:
            parser.error("--update-times needs --name or --selection")
        name = json.loads(args.selection.read_text(encoding="utf-8"))["experiment"]
    pdfs = []
    if args.results is not None:
        pdfs += plot_costs(args.results, args.selection, args.out, name)
    if args.update_times is not None:
        pdfs += plot_update_times(args.update_times, args.out, name, skip=set(args.skip))
    for pdf in pdfs:
        print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
