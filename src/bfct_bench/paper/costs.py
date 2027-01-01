"""Costs: build time, index size and memory of several static experiments as grouped bars.

Usage:

    python -m bfct_bench.paper.costs --panel "SIFT1M=<results dir>" --panel "SIFT10M=<results dir>" ... \\
        --out <dir> --name <name>

Each ``--panel`` gives the name of a dataset and a directory with the
``results.csv`` and ``selection.json`` of one static experiment (the
``results/`` directory of its experiment directory). The values are those of
the experiment's own cost figures (``plot_costs.cost_rows``): the run of each
method at its chosen value.

Two figures of two panels each are written:

- ``<name>_index``: build time (s) and index size (MiB);
- ``<name>_memory``: search memory and peak memory (MiB), ``search_rss_bytes``
  and ``peak_rss_bytes`` (the peak also holds what only the
  build needed).

In each panel the datasets are groups along the x-axis, in the order given,
with their names as the tick labels. A group has one bar per method of that
experiment, side by side without gaps, in the legend order; a method missing
from an experiment (or without a positive value there) takes no room. The
y-axis is logarithmic. One legend below the panels names every method of any
group. Every value is written as ``<name>_costs.csv``, with the dataset name.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

from ..plot import method_style
from ..plot_costs import (
    BYTES_PER_MIB,
    COST_COLUMNS,
    bar_limits,
    cost_rows,
    decade_ticks,
    method_order,
    number,
)
from ..problem import write_csv
from .common import LABEL_SIZE, SMALL_SIZE, TITLE_PAD, finish, panel_row
from .panels import parse_panel

# The figures: file name suffix, then one (results.csv column, divisor to the plotted unit, title) per panel.
FIGURES = (
    ("_index", (("build_time_sec", 1.0, "Build time (s)"),
                ("index_size_bytes", BYTES_PER_MIB, "Index size (MiB)"))),
    ("_memory", (("search_rss_bytes", BYTES_PER_MIB, "Search memory (MiB)"),
                 ("peak_rss_bytes", BYTES_PER_MIB, "Peak memory (MiB)"))),
)
# Width of one bar, in x units; a dataset group is as wide as its bars, with GROUP_GAP between two groups.
BAR_WIDTH = 1.0
GROUP_GAP = 1.5
COSTS_COLUMNS = ["dataset", *COST_COLUMNS]


def load(directory: Path) -> list[dict[str, Any]]:
    """The cost rows of the static experiment whose results are in ``directory``."""

    selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    return cost_rows(directory / "results.csv", selection)


def bars(rows: list[dict[str, Any]], column: str, divisor: float, dataset: str) -> list[tuple[str, float]]:
    """``(method, value)`` of the rows with a positive ``column``, in the legend order; warn of the others."""

    values = {}
    for r in rows:
        value = number(r[column])
        if value is None or not value > 0:
            warnings.warn(f"{dataset}: {r['method_name']} has no positive {column} ({r[column]!r}), left out",
                          stacklevel=2)
            continue
        values[r["method_name"]] = value / divisor
    return [(m, values[m]) for m in method_order(list(values))]


def draw_panel(ax: Any, loaded: list[tuple[str, list[dict[str, Any]]]], column: str, divisor: float,
               names: list[str]) -> None:
    """One group of bars per dataset, side by side, with the dataset names as x tick labels."""

    left, centers, heights = 0.0, [], []
    for dataset, rows in loaded:
        shown = bars(rows, column, divisor, dataset)
        xs = [left + (i + 0.5) * BAR_WIDTH for i in range(len(shown))]
        ax.bar(xs, [v for _, v in shown], width=BAR_WIDTH, linewidth=0,
               color=[method_style(m, names)["color"] for m, _ in shown])
        centers.append(left + len(shown) * BAR_WIDTH / 2.0)
        heights += [v for _, v in shown]
        left += len(shown) * BAR_WIDTH + GROUP_GAP
    ax.set_xticks(centers, [dataset for dataset, _ in loaded])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-GROUP_GAP / 2.0, left - GROUP_GAP / 2.0)
    ax.set_yscale("log")
    if heights:
        ax.set_ylim(*bar_limits(heights))
    decade_ticks(ax)
    ax.grid(True, axis="y", which="major", linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)


def plot_costs_panels(panels: list[tuple[str, Path]], out_dir: Path, name: str) -> list[Path]:
    """Draw the figures of ``FIGURES`` for ``panels`` (``(dataset, results dir)``); return their PDF paths."""

    from matplotlib.patches import Patch

    if not panels:
        raise ValueError("no panels")
    loaded = [(dataset, load(d)) for dataset, d in panels]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / f"{name}_costs.csv", COSTS_COLUMNS,
              [{"dataset": dataset, **r} for dataset, rows in loaded for r in rows])
    names = method_order(list(dict.fromkeys(r["method_name"] for _, rows in loaded for r in rows)))
    handles = [Patch(color=method_style(m, names)["color"], label=m) for m in names]
    pdfs = []
    for suffix, specs in FIGURES:
        fig, axes = panel_row(len(specs))
        for ax, (column, divisor, title) in zip(axes, specs):
            draw_panel(ax, loaded, column, divisor, names)
            ax.set_title(title, fontsize=LABEL_SIZE, pad=TITLE_PAD)
            ax.tick_params(labelsize=SMALL_SIZE)
        # The panel titles carry the quantities and units, so there are no shared axis labels.
        # fit_height hangs the legend right under the dataset names; the panels keep their size.
        pdfs.append(finish(fig, handles, None, None, out_dir / f"{name}{suffix}", rows=1, fit_height=True))
    return pdfs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--panel", type=parse_panel, action="append", required=True,
                        help="<dataset>=<dir with results.csv and selection.json>; repeat, left to right")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--name", required=True, help="file name stem of the figures")
    args = parser.parse_args(argv)
    for pdf in plot_costs_panels(args.panel, args.out, args.name):
        print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
