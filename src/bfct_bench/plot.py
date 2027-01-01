"""Plot: QPS against selectivity at the search parameter chosen per method.

Usage:

    python -m bfct_bench.plot --results <results.csv> --selection <selection.json> --out <dir>

For each method with a chosen value, the points are the rows of
``results.csv`` at that value, one per workload, ordered by target
selectivity. How a point is drawn depends on its ``recall_tie`` (the
selection's metric):

- at or above the target (0.95): a filled marker;
- at or above ``HOLLOW_FLOOR`` (0.9) but below the target: a hollow marker;
- below ``HOLLOW_FLOOR``: not drawn, and neither are the segments to it.

Some shapes have a size and edge width of their own (``MARKER_ADJUST``).

A segment between two drawn points is split at its midpoint on the log axes;
each half is solid next to a filled point and dotted next to a hollow one.

Two figures are written: QPS (``qps``) as ``<name>.pdf`` and ``<name>.png``,
and search-only QPS (``search_only_qps``) as ``<name>_search_only.pdf`` and
``.png``. With ``oracle`` (the default), the QPS figure also draws, for each
method whose search-only QPS differs from its QPS, the search-only QPS as
"<method> (Oracle)", in the method's style in a lighter shade. Every point, drawn or not, with its recall, parameter value and
class, is written as ``<name>_points.csv``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from .search_param import get_param

# Points with recall at or above this, but below the target, are drawn hollow with dotted half segments.
HOLLOW_FLOOR = 0.9

# Decades the selectivity axis may span before its minor locator thins them; far more than
# a selectivity axis spans (0.1% to 100% is three), so every decade keeps its minor ticks.
MINOR_NUMTICKS = 100

# Color and marker per method name, so that a method looks the same in every
# figure whatever other methods it shares the figure with; the order is the
# legend's. The colors are ordered so that neighbouring entries stay
# distinguishable for color vision deficiency.
METHOD_STYLES = {
    "BFCT": ("#2a78d6", "o"),
    "hnswlib": ("#eb6834", "s"),
    # Next to hnswlib in the legend (the order of this table), as both are HNSW. Dark brown:
    # apart from the gray of the legend's recall keys, and from every other color here also
    # under simulated color-vision deficiency (OKLab distance >= 11).
    "faiss-hnsw": ("#6b3f1d", "h"),
    "ACORN": ("#1baf7a", "^"),
    "Curator": ("#eda100", "D"),
    "EMA": ("#e87ba4", "v"),
    "iRangeGraph": ("#008300", "P"),
    "DIGRA": ("#4a3aa7", "X"),
    "faiss": ("#e34948", "*"),
}
# A method not in METHOD_STYLES: gray, with a marker fixed by its name (add it
# to METHOD_STYLES to give it a color of its own).
OTHER_COLOR = "#7f7f7f"
OTHER_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p")
# Edge width of the markers, in points.
MARKER_EDGE = 1.2
# The shapes that the common size and edge width do not suit: by marker and point class, their size
# as a multiple of the method's marker size and their edge width in points.
# - Plus and cross: an arm is only about a third of the marker wide, so the common edge would fill the
#   notches between the arms of a filled marker, which then looks like a blob, and cover the white
#   face of a hollow one, which then looks filled. A filled one has no edge; both classes end up
#   about equally large.
# - Triangles, hollow only: the common edge leaves a white face much smaller than in the other
#   shapes. A thinner edge on a larger triangle widens it and keeps the outer size.
_THIN_ARMS = {"filled": (1.5, 0.0), "hollow": (1.265, 0.9)}
_TRIANGLE = {"hollow": (1.11, 0.96)}
MARKER_ADJUST = {"P": _THIN_ARMS, "X": _THIN_ARMS,
                 "^": _TRIANGLE, "v": _TRIANGLE, "<": _TRIANGLE, ">": _TRIANGLE}
# Drawn on top of the other methods, at the same line width and marker size.
HIGHLIGHT = ("BFCT",)
# The Oracle series (search-only QPS) in the QPS figure: the method's color
# mixed with white, keeping this share of the color. A mixed color, not
# transparency, so that overlapping line pieces and marker edges do not darken.
ORACLE_SHADE = 0.6

POINT_COLUMNS = ["problem", "method_name", "param", "value", "reaches_target", "tuning_capped",
                 "workload_id", "excluded", "selectivity_target", "selectivity_realized", "recall", "recall_tie",
                 "qps", "search_only_qps", "point"]

# The figures: file name suffix, plotted column and y-axis label.
FIGURES = (("", "qps", "QPS"), ("_search_only", "search_only_qps", "Search-only QPS"))


def point_class(recall: float, target: float) -> str:
    """``filled`` (reaches the target), ``hollow`` (from ``HOLLOW_FLOOR``) or ``hidden``."""

    if recall >= target:
        return "filled"
    return "hollow" if recall >= HOLLOW_FLOOR else "hidden"


# The line style of the half segment next to a point of each drawn class.
HALF_STYLE = {"filled": "solid", "hollow": "dotted"}


def segments(classes: list[str]) -> list[tuple[int, str, str]]:
    """The drawn segments ``(i, first, second)`` between points ``i`` and ``i + 1``.

    ``first`` is the style of the half from point ``i`` to the midpoint and
    ``second`` that of the half from the midpoint to point ``i + 1``.
    """

    out = []
    for i in range(len(classes) - 1):
        a, b = classes[i], classes[i + 1]
        if "hidden" in (a, b):
            continue
        out.append((i, HALF_STYLE[a], HALF_STYLE[b]))
    return out


def percent_label(value: float) -> str:
    """A selectivity as a plain decimal percentage without trailing zeros: 0.5 -> ``50%``, 0.001 -> ``0.1%``."""

    # Fixed-point, never exponent notation; the rounding drops float noise such as 10.000000000000002.
    text = f"{value * 100:.10f}".rstrip("0").rstrip(".")
    return f"{text}%"


def log_midpoint(a: float, b: float) -> float:
    """The midpoint of ``a`` and ``b`` on a log axis (their geometric mean)."""

    return math.sqrt(a * b)


def method_style(name: str, names: list[str]) -> dict[str, Any]:
    """The style of ``name``, fixed by the name alone; ``names`` only sets the legend order."""

    known = list(METHOD_STYLES)
    order = [m for m in known if m in names] + sorted(m for m in names if m not in METHOD_STYLES)
    if name in METHOD_STYLES:
        color, marker = METHOD_STYLES[name]
    else:
        # A digest, not hash(), which differs between Python processes.
        slot = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big")
        color, marker = OTHER_COLOR, OTHER_MARKERS[slot % len(OTHER_MARKERS)]
    return {"color": color, "marker": marker, "order": order.index(name), "linewidth": 1.4, "markersize": 5,
            "zorder": 3 if name in HIGHLIGHT else 2}


def figure_points(results_csv: Path, selection: dict[str, Any]) -> list[dict[str, Any]]:
    """Every row of ``results.csv`` at a chosen value, as a point with its class."""

    with results_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    target, metric = selection["target"], selection["metric"]
    points = []
    for entry in selection["methods"]:
        if entry.get("status") != "ok" or "chosen" not in entry:
            continue
        mine = [r for r in rows if r["method_name"] == entry["method_name"] and r["status"] == "ok"
                and get_param(json.loads(r["search_params"]), entry["param"]) == entry["chosen"]]
        by_workload = {r["workload_id"]: r for r in mine}
        for r in sorted(by_workload.values(), key=lambda r: -float(r["selectivity_target"])):
            recall = float(r[metric])
            points.append({
                "problem": r["problem"], "method_name": entry["method_name"], "param": entry["param"],
                "value": entry["chosen"], "reaches_target": entry["reaches_target"],
                "tuning_capped": entry["tuning_capped"], "workload_id": r["workload_id"],
                # A selection made before the exclusion rule has no "excluded".
                "excluded": r["workload_id"] in entry.get("excluded", []),
                "selectivity_target": float(r["selectivity_target"]),
                "selectivity_realized": float(r["selectivity_realized"]),
                "recall": float(r["recall"]), "recall_tie": float(r["recall_tie"]),
                "qps": float(r["qps"]), "search_only_qps": float(r["search_only_qps"]),
                "point": point_class(recall, target),
            })
    return points


def plot_selectivity_qps(results_csv: Path, selection_json: Path, out_dir: Path, name: str,
                         oracle: bool = True) -> list[Path]:
    """Draw the figures of one static experiment (``FIGURES``); return their PDF paths.

    With ``oracle``, the QPS figure also draws the search-only QPS of the
    methods where it differs from the QPS.
    """

    selection = json.loads(selection_json.read_text(encoding="utf-8"))
    points = figure_points(results_csv, selection)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_points(out_dir / f"{name}_points.csv", points)
    return [draw(points, selection, column, label, out_dir / f"{name}{suffix}", name,
                 oracle=oracle and column == "qps")
            for suffix, column, label in FIGURES]


def oracle_methods(points: list[dict[str, Any]]) -> list[str]:
    """Methods with a drawn point whose search-only QPS differs from its QPS.

    Only runners that report condition evaluation separately (``search_ms``)
    have such points.
    """

    return list(dict.fromkeys(
        p["method_name"] for p in points
        if p["point"] != "hidden" and not math.isclose(p["qps"], p["search_only_qps"], rel_tol=1e-9)))


def shade(color: str, share: float) -> str:
    """``color`` (``#rrggbb``) mixed with white, keeping ``share`` of the color."""

    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 - share * (255 - c)):02x}" for c in rgb)


def midpoint(a: float, b: float, log: bool) -> float:
    """The midpoint of ``a`` and ``b`` on a log axis (``log_midpoint``) or a linear one (their mean)."""

    return log_midpoint(a, b) if log else (a + b) / 2.0


def line_pieces(xs: list[float], ys: list[float], classes: list[str],
                xlog: bool = True, ylog: bool = True) -> list[tuple[str, list[tuple[float, float]]]]:
    """The half segments of ``segments`` joined into ``(style, path)`` pieces.

    Consecutive halves of one style form one path, so that a dotted pattern
    runs on across points and midpoints and no joint is drawn twice. The
    midpoint is taken on the scale of each axis, so that it lies on the
    straight segment drawn between the two points: on log axes by default,
    on a linear x-axis with ``xlog=False`` and a linear y-axis with
    ``ylog=False`` (a geometric mean there would bend the segment, and puts
    the midpoint of 1.0 and 0.0 at 0.0).
    """

    pieces: list[tuple[str, list[tuple[float, float]]]] = []
    for i, first, second in segments(classes):
        a, b = (xs[i], ys[i]), (xs[i + 1], ys[i + 1])
        mid = (midpoint(a[0], b[0], xlog), midpoint(a[1], b[1], ylog))
        for start, end, style in ((a, mid, first), (mid, b, second)):
            if pieces and pieces[-1][0] == style and pieces[-1][1][-1] == start:
                pieces[-1][1].append(end)
            else:
                pieces.append((style, [start, end]))
    return pieces


def marker_size(marker: str, size: float, cls: str) -> tuple[float, float]:
    """The size and edge width of a ``cls`` point drawn with ``marker``, for a method's marker ``size``.

    ``size`` and ``MARKER_EDGE``, unless ``MARKER_ADJUST`` has the shape and class.
    """

    scale, edge = MARKER_ADJUST.get(marker, {}).get(cls, (1.0, MARKER_EDGE))
    return size * scale, edge


def legend_marker(st: dict[str, Any]) -> dict[str, Any]:
    """The marker arguments of the legend entry (``Line2D``) of a method drawn in style ``st``.

    A shape whose filled points are adjusted (``MARKER_ADJUST``) looks as they do; the others keep
    matplotlib's edge width.
    """

    if "filled" in MARKER_ADJUST.get(st["marker"], {}):
        size, edge = marker_size(st["marker"], st["markersize"], "filled")
        return {"marker": st["marker"], "markersize": size, "markeredgewidth": edge}
    return {"marker": st["marker"], "markersize": st["markersize"]}


def draw_series(ax: Any, xs: list[float], ys: list[float], classes: list[str], st: dict[str, Any],
                color: str | None = None, zshift: float = 0.0, xlog: bool = True, ylog: bool = True) -> None:
    """One method's half segments and markers (module docstring) on ``ax``, in ``color`` (default: its own).

    ``xlog=False`` for a linear x-axis, ``ylog=False`` for a linear y-axis (see ``line_pieces``).
    """

    color = color or st["color"]
    z = st["zorder"] + zshift
    for style, path in line_pieces(xs, ys, classes, xlog=xlog, ylog=ylog):
        ax.plot([x for x, _ in path], [y for _, y in path], color=color, linewidth=st["linewidth"],
                linestyle="-" if style == "solid" else ":", zorder=z)
    # Markers above the lines; a hollow marker has a white face so that no line shows through it.
    for cls, face in (("filled", color), ("hollow", "white")):
        size, edge = marker_size(st["marker"], st["markersize"], cls)
        shown = [i for i, c in enumerate(classes) if c == cls]
        ax.plot([xs[i] for i in shown], [ys[i] for i in shown], linestyle="none", marker=st["marker"],
                markersize=size, color=color, markerfacecolor=face,
                markeredgewidth=edge, zorder=z + 0.5)


def draw_methods(ax: Any, points: list[dict[str, Any]], column: str, oracle: bool = False,
                 markersize: float | None = None) -> list[str]:
    """Draw ``column`` of every method's points on ``ax``; return the methods drawn with an Oracle series.

    With ``oracle``, the search-only QPS of ``oracle_methods`` is drawn too,
    in the method's style shaded by ``ORACLE_SHADE``, below the method's own series.
    ``markersize`` replaces the methods' marker size (default: theirs).
    """

    names = list(dict.fromkeys(p["method_name"] for p in points))
    oracles = oracle_methods(points) if oracle else []
    for m in sorted(names, key=lambda m: method_style(m, names)["order"]):
        st = sized(method_style(m, names), markersize)
        mine = [p for p in points if p["method_name"] == m]
        xs = [p["selectivity_target"] for p in mine]
        classes = [p["point"] for p in mine]
        draw_series(ax, xs, [p[column] for p in mine], classes, st)
        if m in oracles:
            # The points have the same recall; only the time without condition evaluation differs.
            draw_series(ax, xs, [p["search_only_qps"] for p in mine], classes, st,
                        color=shade(st["color"], ORACLE_SHADE), zshift=-1)
    return oracles


def method_handles(names: list[str], oracles: list[str], label: Any = None,
                   markersize: float | None = None) -> list[Any]:
    """Legend entries of ``names`` in the legend order, each followed by its Oracle entry if in ``oracles``.

    ``label(name)`` gives the text of a method's entry (default: the name);
    ``markersize`` is as for ``draw_methods``.
    """

    from matplotlib.lines import Line2D

    handles = []
    for m in sorted(names, key=lambda m: method_style(m, names)["order"]):
        st = sized(method_style(m, names), markersize)
        entries = [(st["color"], label(m) if label else m)]
        if m in oracles:
            entries.append((shade(st["color"], ORACLE_SHADE), f"{m} (Oracle)"))
        for color, text in entries:
            handles.append(Line2D([], [], color=color, linewidth=st["linewidth"],
                                  **legend_marker(st), label=text))
    return handles


def sized(st: dict[str, Any], markersize: float | None) -> dict[str, Any]:
    """``st`` with its marker size replaced by ``markersize``, if given."""

    return st if markersize is None else {**st, "markersize": markersize}


def recall_handles(target: float, markersize: float = 5) -> list[Any]:
    """Legend entries of the two drawn recall classes (module docstring)."""

    from matplotlib.lines import Line2D

    return [Line2D([], [], color="gray", linestyle="-", marker="o", markersize=markersize,
                   label=f"recall ≥ {target:g}"),
            Line2D([], [], color="gray", linestyle=":", marker="o", markersize=markersize, markerfacecolor="white",
                   markeredgewidth=MARKER_EDGE, label=f"{HOLLOW_FLOOR:g} ≤ recall < {target:g}")]


def format_axes(ax: Any, points: list[dict[str, Any]]) -> None:
    """Log axes, with x ticks at the target selectivities of the points, labelled as percentages."""

    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

    ax.set_xscale("log")
    # Ticks at the target selectivities of the points, labelled as percentages (50%, 10%, 1%, 0.1%).
    ax.xaxis.set_major_locator(FixedLocator(sorted({p["selectivity_target"] for p in points})))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: percent_label(v)))
    # Unlabelled minor ticks at 2..9 of every decade, however narrow the panel: the default
    # locator drops them all on a narrow axis (it thins the decades by the axis length), so
    # one-column figures would lose the minor ticks that wider ones keep.
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=tuple(range(2, 10)), numticks=MINOR_NUMTICKS))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yscale("log")
    ax.grid(True, which="major", linewidth=0.4, alpha=0.5)


def write_figure(fig: Any, stem: Path) -> Path:
    """Write ``<stem>.pdf`` and ``.png`` (tight bounding box) and close ``fig``; return the PDF path.

    Every figure of bfct-bench is written here. The PDF embeds its fonts as Type 42 (TrueType):
    matplotlib's default is Type 3, which many publishers' submission checks reject. matplotlib
    reads ``pdf.fonttype`` while it saves, so setting it around savefig is enough.
    """

    import matplotlib
    import matplotlib.pyplot as plt

    pdf = stem.with_name(f"{stem.name}.pdf")
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(stem.with_name(f"{stem.name}.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    return pdf


def draw(points: list[dict[str, Any]], selection: dict[str, Any], column: str, ylabel: str,
         stem: Path, title: str, oracle: bool = False) -> Path:
    """Plot ``column`` of the points against selectivity into ``<stem>.pdf`` and ``.png``.

    With ``oracle``, the Oracle series are drawn too (``draw_methods``).
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    oracles = draw_methods(ax, points, column, oracle=oracle)
    entries = {x["method_name"]: x for x in selection["methods"]}

    def label(m: str) -> str:
        e = entries[m]
        return f"{m} ({e['param']}={e['chosen']}{'' if e['reaches_target'] else ', capped'})"

    names = list(dict.fromkeys(p["method_name"] for p in points))
    handles = method_handles(names, oracles, label) + recall_handles(selection["target"])
    format_axes(ax, points)
    ax.set_xlabel("Selectivity")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(handles=handles, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    return write_figure(fig, stem)


def write_points(path: Path, points: list[dict[str, Any]], columns: list[str] = POINT_COLUMNS) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(points)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, required=True, help="results.csv of a static experiment")
    parser.add_argument("--selection", type=Path, required=True, help="selection.json of the pipeline")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--name", default=None, help="file name (default: the experiment name)")
    parser.add_argument("--oracle", action=argparse.BooleanOptionalAction, default=True,
                        help="draw the search-only QPS as Oracle in the QPS figure where it differs (default: on)")
    args = parser.parse_args(argv)
    name = args.name or json.loads(args.selection.read_text(encoding="utf-8"))["experiment"]
    for pdf in plot_selectivity_qps(args.results, args.selection, args.out, name, oracle=args.oracle):
        print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
