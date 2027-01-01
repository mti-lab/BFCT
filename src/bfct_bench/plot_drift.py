"""Plot: recall and QPS against the update progress of a dynamic experiment with searches.

Usage:

    python -m bfct_bench.plot_drift --results <results.csv> --selection <selection.json> \
        --problem <problem dir> --out <dir> [--name <name>] [--target <recall>]

One line per method and update setting (``execution_single``,
``execution_batch``, ...), at one of the search parameter values measured in
the dynamic experiment (``values`` of its selection entry). Without
``remeasure`` in the static experiment named by ``tuned_on`` (the default),
the one value is ``p``, the value chosen there, drawn at every stage, so that
a miss at any stage, stage 0 included, stays visible. With ``remeasure``, the
values are ``p``, ``p + step``, ``p + 2 step`` and ``p + 4 step``, and the
value is chosen as in the static
experiment, at stage 0 (``drift_value``): the smallest measured value whose
``recall_tie`` reaches the target at every selectivity not in the entry's
``excluded`` (the static experiment's unreachable workloads). Stage 0 is
judged alone because the conditions of the dynamic problem differ from those
of the static one, so that ``p`` can miss the target before any update; a
drop at a later stage stays visible as the effect of the updates. When no
measured value reaches the target, the largest is used (``capped``); without
a target, ``p``. The x-axis is the progress of the updates at each
stage, in percent (``progress``): for ``insert`` and ``delete`` the live IDs
over the base set (``live_count / N``: 50% to 100% for an insert of half the
base set, 100% to 50% for a delete of half of it, the axis reversed so that
the updates advance to the right), for ``update_attr`` the fraction of IDs
whose attribute has been rewritten (``change_ratio``: 0% to 100%). One panel
per workload, in ascending target selectivity from left to right.

- the color and the marker are the method's (``plot.METHOD_STYLES``), as in
  the static figures;
- ``single`` is drawn in the method's style; ``batch``, when the method also
  has a ``single`` line, in the method's color mixed with white
  (``BATCH_SHADE``), with smaller markers (``BATCH_SCALE``) and a line as
  wide as the single one, above the single line, so that the batch points stay visible inside the
  single markers where the two lines coincide. A method with one line only
  (``batch`` only, for example) is drawn in its own style. Two update
  settings of one method with the same execution would be drawn alike, and
  are refused (``drift_layout``);
- in the QPS figure, a point's class follows its ``recall_tie`` as in the
  static QPS figure (``plot.point_class``): a filled marker at or above the
  target, a hollow one from ``plot.HOLLOW_FLOOR`` (0.9), not drawn below it;
  each half of a segment is solid next to a filled point and dotted next to a
  hollow one, and a segment to a point not drawn is not drawn. The recall
  figure draws every point filled;
- a batch line's legend entry gives ``B``, the items of one batch operation
  (the update count of a stage; a range when the stages differ).

Two figures are written, as for the static experiment one measure per figure:
``<name>_drift_recall.pdf`` (``recall_tie``, with the target as a gray line
when given) and ``<name>_drift_qps.pdf`` (QPS on a log axis), each with a
``.png``. Every point is written as ``<name>_drift_points.csv``, with its
class in the QPS figure (``point``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .plot import (
    draw_series,
    legend_marker,
    method_style,
    percent_label,
    point_class,
    recall_handles,
    shade,
    write_figure,
)
from .plot_costs import series_label, size_text
from .problem import Problem, canonical_json, write_csv
from .search_param import get_param
from .tune import choose_value, min_recall

# The measure of the recall figure: the target metric of the tuning.
RECALL_COLUMN = "recall_tie"
# A batch series: the method's color mixed with white, keeping this share of the
# color (a mixed color, not transparency, as for the Oracle series of plot.py),
# and its markers scaled by BATCH_SCALE (the line keeps the method's width).
BATCH_SHADE = 0.45
BATCH_SCALE = {"markersize": 0.55}

POINT_COLUMNS = ["problem", "method_name", "update_params", "execution", "param", "p", "p_capped", "value",
                 "value_capped",
                 "workload_id", "selectivity_target", "stage", "change_ratio", "live_count", "progress",
                 "recall", "recall_tie", "qps", "search_only_qps", "point"]

# The x-axis label per update operation (see ``progress``).
PROGRESS_LABELS = {"insert": "Live vectors (% of full dataset)", "delete": "Live vectors (% of full dataset)",
                   "update_attr": "Attributes updated (%)"}
# With more stages than this, only every other stage gets a tick label.
MAX_TICK_LABELS = 6

# The figures: file name suffix, plotted column, y-axis label, log scale.
FIGURES = (("_drift_recall", RECALL_COLUMN, "Recall (recall_tie)", False),
           ("_drift_qps", "qps", "QPS", True))


def progress(operation: str, change_ratio: float, live_count: int, base_count: int) -> float:
    """The progress of the updates at a stage, as a fraction (the x value of the drift figures).

    ``insert`` and ``delete``: the live IDs over the base set, ``live_count /
    base_count``; ``update_attr``: the fraction of IDs rewritten so far,
    ``change_ratio`` (the live set does not change).
    """

    if operation in ("insert", "delete"):
        return live_count / base_count
    if operation == "update_attr":
        return change_ratio
    raise ValueError(f"unknown update operation: {operation!r}")


def drift_value(entry: dict[str, Any], rows: list[dict[str, str]], target: float | None) -> tuple[int, bool]:
    """The plotted value of one selection entry and whether it is a fallback (``capped``).

    Without ``remeasure`` (the entry measured ``p`` alone), ``p``, never a
    fallback: a stage that misses the target, stage 0 included, is drawn as
    such. With it, ``rows`` (the entry's ok rows of ``results.csv``) give the smallest measured
    value whose stage-0 ``recall_tie`` reaches ``target`` at every workload not
    in ``excluded``; the largest measured value (``capped``) when none does;
    ``p`` without a target. Raises when the values were not measured on the
    same workloads at stage 0, as the minimum over the workloads of one value
    would then leave out the missing ones (an ok run measures every value on
    every workload, so this does not happen in the pipeline).
    """

    if target is None or not entry["remeasure"]:
        return entry["p"], False
    recall: dict[int, dict[str, float]] = {}
    for r in rows:
        if int(r["stage"]) == 0:
            value = get_param(json.loads(r["search_params"]), entry["param"])
            recall.setdefault(value, {})[r["workload_id"]] = float(r[RECALL_COLUMN])
    if not recall:
        return entry["p"], False
    workloads = {frozenset(by_workload) for by_workload in recall.values()}
    if len(workloads) > 1:
        raise ValueError(f"{entry['method_name']}: the values of {entry['param']} were not measured on the same "
                         f"workloads at stage 0: {sorted(sorted(w) for w in workloads)}")
    chosen = choose_value(min_recall(recall, entry.get("excluded", [])), target)
    return (chosen, False) if chosen is not None else (max(recall), True)


def drift_points(results_csv: Path, selection: dict[str, Any], operation: str, base_count: int,
                 target: float | None = None) -> list[dict[str, Any]]:
    """The rows of ``results.csv`` at each ok entry's plotted value, as points ordered by selectivity and stage.

    The value is ``drift_value``'s. ``operation`` and ``base_count`` (``N``)
    give each point's ``progress``; ``target`` its class in the QPS figure
    (``point``; every point is ``filled`` without a target).
    """

    with results_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    points = []
    for entry in selection["methods"]:
        if entry.get("status") != "ok" or "p" not in entry:
            continue
        update = canonical_json(entry.get("update", {}))
        measured = [r for r in rows if r["method_name"] == entry["method_name"] and r["update_params"] == update
                    and r["status"] == "ok"]
        value, capped = drift_value(entry, measured, target)
        mine = [r for r in measured if get_param(json.loads(r["search_params"]), entry["param"]) == value]
        for r in sorted(mine, key=lambda r: (float(r["selectivity_target"]), int(r["stage"]))):
            points.append({
                "problem": r["problem"], "method_name": entry["method_name"], "update_params": update,
                "execution": entry.get("update", {}).get("execution", "single"), "param": entry["param"],
                "p": entry["p"], "p_capped": entry["p_capped"], "value": value, "value_capped": capped,
                "workload_id": r["workload_id"],
                "selectivity_target": float(r["selectivity_target"]), "stage": int(r["stage"]),
                "change_ratio": float(r["change_ratio"]), "live_count": int(r["live_count"]),
                "progress": progress(operation, float(r["change_ratio"]), int(r["live_count"]), base_count),
                "recall": float(r["recall"]), "recall_tie": float(r["recall_tie"]), "qps": float(r["qps"]),
                "search_only_qps": float(r["search_only_qps"]),
                "point": "filled" if target is None else point_class(float(r[RECALL_COLUMN]), target),
            })
    return points


def line_label(p: dict[str, Any], batch_sizes: list[int]) -> str:
    """``BFCT single (patience=40)``, ``BFCT batch, B=1,000 (patience=40)``; ``, capped`` for a fallback value.

    The value is the plotted one; ``capped`` when no measured value reaches the target at stage 0.
    """

    series = series_label(p["method_name"], p["update_params"])
    size = f", B={size_text(tuple(batch_sizes))}" if p["execution"] == "batch" and batch_sizes else ""
    capped = ", capped" if p["value_capped"] else ""
    return f"{series} {p['execution']}{size} ({p['param']}={p['value']}{capped})"


def series_style(st: dict[str, Any], execution: str, has_single: bool) -> tuple[dict[str, Any], str, float]:
    """The style, color and z shift of a method's series.

    Its own style for ``single`` and for a method without a single line;
    otherwise shaded and scaled, and drawn above the single line (a positive
    z shift), so that its smaller markers stay visible inside the single markers.
    """

    if execution == "single" or not has_single:
        return st, st["color"], 0.0
    scaled = {**st, **{k: st[k] * f for k, f in BATCH_SCALE.items()}}
    return scaled, shade(st["color"], BATCH_SHADE), 0.5


@dataclass(frozen=True)
class DriftLayout:
    """What the drift figures of a set of points share: panels, lines and x ticks (``drift_layout``)."""

    workloads: list[str]  # one panel each, in ascending target selectivity
    selectivity: dict[str, float]  # target selectivity of each workload
    names: list[str]  # the methods, in first-seen order (the input of plot.method_style)
    series: list[tuple[str, str]]  # (method_name, update_params) of each line, in drawing order
    execution: dict[tuple[str, str], str]  # execution of each line
    with_single: set[str]  # methods with a single line (their other lines are shaded)
    xs: list[float]  # the stages' progress, ascending (the minor ticks)
    labeled: list[float]  # the labelled ones (the major ticks)


def drift_layout(points: list[dict[str, Any]], distinct: bool = True) -> DriftLayout:
    """The panels, lines and x ticks of the drift figures of ``points``.

    The workloads are sorted by target selectivity explicitly, not taken in
    the order of the points. The lines follow the method order of the static
    QPS figure, then single before the other executions. Raises when two lines
    of one method have the same execution: they would get the same color and
    marker (``series_style``) and could not be told apart. ``distinct=False``
    skips that check, for points pooled from figures whose lines are checked
    one figure at a time (the legend of ``bfct_bench.paper.drift_selectivity``,
    where one method may use a different update setting in each experiment).
    """

    selectivity = {p["workload_id"]: float(p["selectivity_target"]) for p in points}
    workloads = sorted(selectivity, key=lambda w: (selectivity[w], w))
    names = list(dict.fromkeys(p["method_name"] for p in points))
    order = {m: method_style(m, names)["order"] for m in names}
    execution = {(p["method_name"], p["update_params"]): p["execution"] for p in points}
    seen: dict[tuple[str, str], str] = {}
    for (method, update), ex in execution.items():
        other = seen.setdefault((method, ex), update)
        if distinct and other != update:
            raise ValueError(f"{method}: update settings {other} and {update} have the same execution {ex!r}; "
                             "their lines would be drawn alike")
    series = sorted(execution, key=lambda s: (order[s[0]], execution[s] != "single", s[1]))
    with_single = {m for m, _ in series if any(execution[s] == "single" for s in series if s[0] == m)}
    # Ticks at the stages' progress; labels on every other stage when there are many.
    xs = sorted({float(p["progress"]) for p in points})
    labeled = xs if len(xs) <= MAX_TICK_LABELS else xs[::2]
    return DriftLayout(workloads=workloads, selectivity=selectivity, names=names, series=series,
                       execution=execution, with_single=with_single, xs=xs, labeled=labeled)


def progress_axis(ax: Any, layout: DriftLayout, operation: str, fontsize: float | None = None) -> None:
    """The x-axis of a drift panel: ticks at the stages' progress in percent, reversed for a delete."""

    from matplotlib.ticker import FixedLocator

    xs, labeled = layout.xs, layout.labeled
    ax.xaxis.set_major_locator(FixedLocator(labeled))
    ax.xaxis.set_minor_locator(FixedLocator(xs))
    ax.set_xticklabels([f"{x * 100:.0f}" for x in labeled], fontsize=fontsize)
    # A delete shrinks the live set: reverse the axis so that the updates advance to the right.
    margin = 0.04 * (xs[-1] - xs[0])
    ax.set_xlim((xs[-1] + margin, xs[0] - margin) if operation == "delete" else (xs[0] - margin, xs[-1] + margin))


def draw(points: list[dict[str, Any]], column: str, ylabel: str, log: bool, stem: Path, title: str,
         batch_sizes: list[int], target: float | None, operation: str) -> Path:
    """One panel per workload with one line per (method, update setting); write ``<stem>.pdf`` and ``.png``.

    The QPS figure (``column`` other than ``RECALL_COLUMN``) draws each point
    by its class (``point``); the recall figure draws every point filled.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    layout = drift_layout(points)
    workloads = layout.workloads
    styles = {m: method_style(m, layout.names) for m in layout.names}
    classed = column != RECALL_COLUMN
    fig, axes = plt.subplots(1, len(workloads), figsize=(2.8 * len(workloads), 3.0), sharey=True, squeeze=False)
    handles = []
    for key in layout.series:
        mine = [p for p in points if (p["method_name"], p["update_params"]) == key]
        st, color, zshift = series_style(styles[key[0]], layout.execution[key], key[0] in layout.with_single)
        for ax, wid in zip(axes[0], workloads):
            pts = sorted((p for p in mine if p["workload_id"] == wid), key=lambda p: p["progress"])
            draw_series(ax, [p["progress"] for p in pts], [p[column] for p in pts],
                        [p["point"] if classed else "filled" for p in pts], st, color=color, zshift=zshift,
                        xlog=False, ylog=log)
        handles.append(Line2D([], [], color=color, linewidth=st["linewidth"],
                              **legend_marker(st), label=line_label(mine[0], batch_sizes)))
    for ax, wid in zip(axes[0], workloads):
        ax.set_title(f"Selectivity {percent_label(layout.selectivity[wid])}", fontsize=8)
        ax.set_xlabel(PROGRESS_LABELS[operation], fontsize=8)
        progress_axis(ax, layout, operation, fontsize=7)
        if log:
            ax.set_yscale("log")
        if target is not None and not classed:
            ax.axhline(target, color="gray", linewidth=0.8, linestyle=":", zorder=1)
        ax.grid(True, which="major", linewidth=0.4, alpha=0.5)
    axes[0][0].set_ylabel(ylabel)
    if target is not None and not classed:
        handles.append(Line2D([], [], color="gray", linewidth=0.8, linestyle=":", label=f"target {target:g}"))
    if target is not None and classed:
        # The point classes, as in the static QPS figure.
        handles += recall_handles(target)
    fig.suptitle(title, fontsize=9)
    fig.legend(handles=handles, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.tight_layout()
    return write_figure(fig, stem)


def plot_drift(results_csv: Path, selection_json: Path, out_dir: Path, name: str, *, operation: str,
               base_count: int, batch_sizes: list[int], target: float | None = None) -> list[Path]:
    """Draw the drift figures (``FIGURES``) of one dynamic experiment; return their PDF paths (none without points).

    ``operation`` is the problem's update operation (``manifest.dynamic.operation``)
    and ``base_count`` the size of its base set (``N``), which set the x-axis;
    ``batch_sizes`` are the item counts of the update operations (the ``B``
    of the legend); ``target`` is the recall target of the tuning.
    """

    selection = json.loads(selection_json.read_text(encoding="utf-8"))
    points = drift_points(results_csv, selection, operation, base_count, target)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / f"{name}_drift_points.csv", POINT_COLUMNS, points)
    if not points:
        return []
    return [draw(points, column, label, log, out_dir / f"{name}{suffix}", name, batch_sizes, target, operation)
            for suffix, column, label, log in FIGURES]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, required=True, help="results.csv of a dynamic experiment")
    parser.add_argument("--selection", type=Path, required=True, help="selection.json of the pipeline")
    parser.add_argument("--problem", type=Path, required=True,
                        help="the problem directory (for the update operation, N and B)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--name", default=None, help="file name (default: the experiment name)")
    parser.add_argument("--target", type=float, default=None, help="recall target drawn in the recall figure")
    args = parser.parse_args(argv)
    name = args.name or json.loads(args.selection.read_text(encoding="utf-8"))["experiment"]
    problem = Problem(args.problem)
    sizes = [int(op["count"]) for op in problem.update_ops]
    for pdf in plot_drift(args.results, args.selection, args.out, name, operation=problem.manifest["dynamic"]["operation"],
                          base_count=int(problem.dataset["base"]["count"]), batch_sizes=sizes, target=args.target):
        print(pdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
