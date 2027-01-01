"""Tests of the paper figures (bfct_bench.paper), on small inputs written here.

The inputs have the columns that the pipeline writes (``results.csv`` and
``selection.json`` of a static experiment, the drift points CSV), so these
tests do not run the pipeline; the pipeline's tests check those files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from bfct_bench.paper.common import legend_handles
from bfct_bench.paper.costs import plot_costs_panels
from bfct_bench.paper.drift import (
    check_target,
    operation_of,
    plot_drift_panels,
    series_name,
)
from bfct_bench.paper.drift_selectivity import plot_drift_selectivity, select_workload
from bfct_bench.paper.panels import decade_label, parse_panel, plot_panels
from bfct_bench.paper.update_time import (
    LEGEND_PAD,
    panel_width,
    parse_panel_skip,
    plot_update_time,
    read_groups,
)
from bfct_bench.plot import format_axes, point_class, write_figure
from bfct_bench.plot_drift import POINT_COLUMNS as DRIFT_COLUMNS
from bfct_bench.plot_drift import progress

SELECTIVITIES = (0.001, 0.01, 0.1)
TARGET = 0.95


def write_csv(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_static(directory: Path, target: float = TARGET, methods: tuple[str, ...] = ("a", "b"),
                 selectivities: tuple[float, ...] = SELECTIVITIES) -> Path:
    """The results of a static experiment: method "a" without, "b" with a separate search-only QPS.

    The run-level costs are those of a loaded index; "b" has no build time
    (loaded on another machine).
    """

    directory.mkdir(parents=True)
    rows = []
    for method, value, search_only in (("a", 10, 1.0), ("b", 20, 2.0)):
        if method not in methods:
            continue
        costs = {"build_time_sec": "" if method == "b" else 2.0, "index_size_bytes": value * 2**20,
                 "aux_size_bytes": 0, "search_rss_bytes": value * 2**21, "post_build_rss_bytes": value * 2**21,
                 "peak_rss_bytes": value * 2**22, "index_source": "loaded", "build_host_match": method == "a"}
        for i, sel in enumerate(selectivities):
            qps = 100.0 * (i + 1)
            rows.append({"problem": "p", "method_name": method, "status": "ok",
                         "search_params": json.dumps({"ef": value}), "workload_id": f"w{i}",
                         "selectivity_target": sel, "selectivity_realized": sel, "recall": 0.97,
                         "recall_tie": 0.97, "qps": qps, "search_only_qps": qps * search_only, **costs})
    write_csv(directory / "results.csv", rows)
    entries = [{"method_name": m, "param": "ef", "status": "ok", "chosen": v, "reaches_target": True,
                "tuning_capped": False, "excluded": []} for m, v in (("a", 10), ("b", 20)) if m in methods]
    (directory / "selection.json").write_text(json.dumps({"target": target, "metric": "recall_tie",
                                                          "methods": entries}))
    return directory


def write_drift(path: Path, live: tuple[int, ...], target: float = TARGET) -> Path:
    """A drift points CSV: "a" single and batch, "b" single; "b" misses the target at the last stage."""

    base = max(live)
    operation = "update_attr" if len(set(live)) == 1 else "insert" if live[-1] > live[0] else "delete"
    rows = []
    for method, execution in (("a", "single"), ("a", "batch"), ("b", "single")):
        for i, sel in enumerate(SELECTIVITIES):
            for stage, n in enumerate(live):
                recall = 0.92 if method == "b" and stage == len(live) - 1 else 0.98
                rows.append({
                    "problem": "p", "method_name": method, "update_params": json.dumps({"execution": execution}),
                    "execution": execution, "param": "ef", "p": 10, "p_capped": False, "value": 10,
                    "value_capped": False, "workload_id": f"w{i}", "selectivity_target": sel, "stage": stage,
                    "change_ratio": stage / (len(live) - 1), "live_count": n,
                    "progress": progress(operation, stage / (len(live) - 1), n, base),
                    "recall": recall, "recall_tie": recall, "qps": 1000.0 / (i + 1), "search_only_qps": 1000.0,
                    "point": point_class(recall, target)})
    assert list(rows[0]) == DRIFT_COLUMNS
    return write_csv(path, rows)


def test_panels(tmp_path):
    # Each panel's points, with its title, in the order given; the QPS figure only, with a PNG.
    results = write_static(tmp_path / "results")
    pdf = plot_panels([("A", results), ("B", results)], tmp_path / "out", "row")
    assert pdf.name == "row.pdf"
    assert pdf.stat().st_size > 0 and pdf.with_suffix(".png").stat().st_size > 0
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["row.pdf", "row.png", "row_points.csv"]
    with (tmp_path / "out/row_points.csv").open() as f:
        rows = list(csv.DictReader(f))
    per_panel = 2 * len(SELECTIVITIES)
    assert [r["panel"] for r in rows] == ["A"] * per_panel + ["B"] * per_panel
    # A narrower figure, with more legend rows.
    from PIL import Image

    narrow = plot_panels([("A", results), ("B", results)], tmp_path / "out", "narrow", width=4.0, legend_rows=3)
    assert Image.open(narrow.with_suffix(".png")).width < Image.open(pdf.with_suffix(".png")).width
    # One column, with the compact legend and the recall classes in a row below the methods.
    column = plot_panels([("A", results), ("B", results)], tmp_path / "out", "column", width=3.3, legend_rows=3,
                         recall_classes=True)
    assert Image.open(column.with_suffix(".png")).width < Image.open(narrow.with_suffix(".png")).width
    # One panel, one column wide, with the legend right of it: about as wide as the one-column figure.
    right = plot_panels([("A", results)], tmp_path / "out", "right", width=3.3, legend_right=True)
    assert abs(Image.open(right.with_suffix(".png")).width - Image.open(column.with_suffix(".png")).width) < 200
    # Four panels with plot areas wider than tall (the width binds them): as wide, and lower.
    four = [(t, results) for t in "ABCD"]
    row = plot_panels(four, tmp_path / "out", "four")
    low = plot_panels(four, tmp_path / "out", "low", aspect=0.75)
    row_png, low_png = Image.open(row.with_suffix(".png")), Image.open(low.with_suffix(".png"))
    assert abs(low_png.width - row_png.width) <= 2 and low_png.height < row_png.height


def capture_figures(monkeypatch) -> dict[str, dict]:
    """The y label, legend texts, and lines and markers of every paper figure saved from now on, by name.

    ``dotted`` counts the dotted half segments, ``hollow`` and ``filled`` the markers of each kind.
    """

    from bfct_bench.paper import common

    seen = {}
    save = common.save

    def capture(fig, stem, *pads):
        lines = [line for ax in fig.axes for line in ax.lines]
        marked = [line for line in lines if line.get_marker() not in ("None", "", None)]
        seen[stem.name] = {
            "ylabel": fig.get_supylabel(),
            "legend": [t.get_text() for legend in fig.legends for t in legend.get_texts()],
            "legends": len(fig.legends),
            "dotted": sum(line.get_linestyle() == ":" for line in lines),
            "hollow": sum(len(line.get_xdata()) for line in marked if line.get_markerfacecolor() == "white"),
            "filled": sum(len(line.get_xdata()) for line in marked if line.get_markerfacecolor() != "white"),
        }
        return save(fig, stem, *pads)

    monkeypatch.setattr(common, "save", capture)
    return seen


AT_TARGET = "QPS@Recall$\\geq$0.95"
CLASSES = ["recall ≥ 0.95", "0.9 ≤ recall < 0.95"]


@pytest.mark.parametrize("layout", [{}, {"width": 3.3, "legend_rows": 3}, {"width": 3.3, "legend_right": True}])
def test_panels_recall_classes(tmp_path, monkeypatch, layout):
    # Only the points at the target are drawn, which the y label states; with the recall classes, those
    # from 0.9 too, hollow, with the classes in the legend.
    results = write_static(tmp_path / "results", methods=("a",))
    with (results / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row, recall in zip(rows, (0.97, 0.92, 0.85)):
        row["recall_tie"] = recall
    write_csv(results / "results.csv", rows)
    seen = capture_figures(monkeypatch)
    plot_panels([("A", results)], tmp_path / "out", "x", **layout)
    plot_panels([("A", results)], tmp_path / "out", "classes", recall_classes=True, **layout)
    assert seen["x"]["ylabel"] == AT_TARGET and seen["classes"]["ylabel"] == "QPS"
    assert [t for t in seen["x"]["legend"] if t] == ["a"]
    assert [t for t in seen["classes"]["legend"] if t] == ["a", *CLASSES]
    assert [seen["x"][k] for k in ("filled", "hollow", "dotted")] == [1, 0, 0]
    assert [seen["classes"][k] for k in ("filled", "hollow", "dotted")] == [1, 1, 1]
    # The points CSV keeps every point with its class either way.
    for name in ("x", "classes"):
        with (tmp_path / f"out/{name}_points.csv").open() as f:
            assert {float(row["recall_tie"]): row["point"] for row in csv.DictReader(f)} == \
                {0.97: "filled", 0.92: "hollow", 0.85: "hidden"}


def test_right_legend_clears_the_last_tick_label(tmp_path, monkeypatch):
    # With selectivity 1, the last x tick label ("100%") reaches past the panel's box toward the
    # legend; the legend still starts RIGHT_LEGEND_GAP right of everything the panel draws.
    from bfct_bench.paper import common

    gaps = []
    save = common.save

    def measure(fig, *args, **kwargs):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        panels_right = max(ax.get_tightbbox(renderer).x1 for ax in fig.axes)
        gaps.append((fig.legends[-1].get_window_extent(renderer).x0 - panels_right) / fig.dpi)
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(common, "save", measure)
    results = write_static(tmp_path / "results", selectivities=(0.001, 0.01, 0.1, 1.0))
    plot_panels([("A", results)], tmp_path / "out", "right", width=3.3, legend_right=True)
    assert gaps == [pytest.approx(common.RIGHT_LEGEND_GAP, abs=0.01)]


def test_panels_need_one_target(tmp_path):
    # Panels with different targets share no recall legend.
    a, b = write_static(tmp_path / "a", 0.95), write_static(tmp_path / "b", 0.9)
    with pytest.raises(ValueError, match="target or metric"):
        plot_panels([("a", a), ("b", b)], tmp_path / "out", "x")
    with pytest.raises(ValueError, match="no panels"):
        plot_panels([], tmp_path / "out", "x")


def test_costs(tmp_path):
    # Two figures with PNGs; the costs CSV holds every method of every dataset, with the dataset name.
    one, two = write_static(tmp_path / "one"), write_static(tmp_path / "two", methods=("b",))
    with pytest.warns(UserWarning, match="no positive build_time_sec"):
        pdfs = plot_costs_panels([("D1", one), ("D2", two)], tmp_path / "out", "c")
    assert [p.name for p in pdfs] == ["c_index.pdf", "c_memory.pdf"]
    assert all(p.stat().st_size > 0 and p.with_suffix(".png").stat().st_size > 0 for p in pdfs)
    with (tmp_path / "out/c_costs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["dataset"], r["method_name"]) for r in rows] == [("D1", "a"), ("D1", "b"), ("D2", "b")]
    assert rows[0]["index_size_bytes"] == str(10 * 2**20)
    with pytest.raises(ValueError, match="no panels"):
        plot_costs_panels([], tmp_path / "out", "c")


def test_panel_helpers():
    from matplotlib.lines import Line2D

    assert parse_panel("arXiv=work/x/results") == ("arXiv", Path("work/x/results"))
    for bad in ("arXiv", "=dir", "arXiv="):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_panel(bad)
    # Only powers of ten are labelled.
    assert [decade_label(v) for v in (0.001, 0.002, 0.01, 0.1, 0.5)] == ["0.1%", "", "1%", "10%", ""]
    # The methods fill whole columns of two rows; the extra entries take the last column.
    methods, extra = [Line2D([], [], label=str(i)) for i in range(3)], [Line2D([], [], label="r")] * 2
    assert [h.get_label() for h in legend_handles(methods, extra)] == ["0", "1", "2", "", "r", "r"]
    assert [h.get_label() for h in legend_handles(methods, extra, rows=3)] == ["0", "1", "2", "r", "r", ""]


@pytest.mark.parametrize("count, rows", [(3, 2), (4, 4), (5, 4), (7, 3), (2, 5), (6, 1)])
def test_legend_columns(count, rows):
    # As matplotlib lays the legend out (np.array_split into ncol columns, the
    # ncol of common.finish), every column holds `rows` entries and the extra
    # entries start a column of their own.
    from matplotlib.lines import Line2D

    methods = [Line2D([], [], label=f"m{i}") for i in range(count)]
    extra = [Line2D([], [], label=f"x{i}") for i in range(2)]
    labels = [h.get_label() for h in legend_handles(methods, extra, rows=rows)]
    columns = [list(c) for c in np.array_split(np.array(labels, dtype=object), math.ceil(len(labels) / rows))]
    assert all(len(c) == rows for c in columns)
    first = next(i for i, c in enumerate(columns) if "x0" in c)
    assert columns[first][0] == "x0"
    assert all(label.startswith("m") or label == "" for c in columns[:first] for label in c)


@pytest.mark.parametrize("live", [(500, 750, 1000), (1000, 750, 500), (1000, 1000, 1000)])
def test_drift(tmp_path, live):
    # The recall and QPS figures of insert, delete and update_attr, each with a PNG.
    points = write_drift(tmp_path / "points.csv", live)
    pdfs = plot_drift_panels(points, TARGET, tmp_path / "out", "drift")
    assert [p.name for p in pdfs] == ["drift_recall.pdf", "drift_qps.pdf"]
    assert all(p.stat().st_size > 0 and p.with_suffix(".png").stat().st_size > 0 for p in pdfs)
    # The points drawn are written again, the same rows in the same columns.
    with points.open() as f, (tmp_path / "out/drift_points.csv").open() as g:
        given, written = list(csv.DictReader(f)), list(csv.DictReader(g))
    assert list(written[0]) == DRIFT_COLUMNS
    assert [(r["method_name"], r["workload_id"], r["stage"]) for r in written] == \
        [(r["method_name"], r["workload_id"], r["stage"]) for r in given]
    assert [float(r["qps"]) for r in written] == [float(r["qps"]) for r in given]
    # Plot areas three quarters as tall as wide: the figure starts tall enough that the width binds,
    # so it keeps its width.
    from PIL import Image

    wide = plot_drift_panels(points, TARGET, tmp_path / "wide", "drift", aspect=0.75)
    assert all(abs(Image.open(a.with_suffix(".png")).width - Image.open(b.with_suffix(".png")).width) <= 2
               for a, b in zip(wide, pdfs))


def test_drift_checks_the_target(tmp_path):
    # A target that disagrees with the point classes is refused.
    points = write_drift(tmp_path / "points.csv", (500, 750, 1000))
    with pytest.raises(ValueError, match="does not match"):
        plot_drift_panels(points, 0.99, tmp_path / "out", "drift")
    rows = [{"method_name": "a", "workload_id": "w", "stage": 0, "recall_tie": 0.92, "point": "hollow"}]
    check_target(rows, TARGET)
    with pytest.raises(ValueError):
        check_target(rows, 0.9)


def test_drift_selectivity(tmp_path):
    # One workload of an insert, a delete and an update_attr experiment, side by side.
    panels = [(title, write_drift(tmp_path / f"{title}.csv", live))
              for title, live in (("Insert", (500, 750, 1000)), ("Delete", (1000, 750, 500)),
                                  ("Attribute update", (1000, 1000, 1000)))]
    pdfs = plot_drift_selectivity(panels, 0.01, TARGET, tmp_path / "out", "drift_sel")
    assert [p.name for p in pdfs] == ["drift_sel_recall.pdf", "drift_sel_qps.pdf"]
    assert all(p.stat().st_size > 0 and p.with_suffix(".png").stat().st_size > 0 for p in pdfs)
    # The points drawn, with their panel: only the workload at the selectivity, every panel in order.
    with (tmp_path / "out/drift_sel_points.csv").open() as f:
        written = list(csv.DictReader(f))
    assert list(written[0]) == ["panel", *DRIFT_COLUMNS]
    assert list(dict.fromkeys(r["panel"] for r in written)) == ["Insert", "Delete", "Attribute update"]
    assert {float(r["selectivity_target"]) for r in written} == {0.01}
    # Plot areas three quarters as tall as wide: the figure starts tall enough that the width binds.
    from PIL import Image

    wide = plot_drift_selectivity(panels, 0.01, TARGET, tmp_path / "wide", "drift_sel", aspect=0.75)
    assert all(abs(Image.open(a.with_suffix(".png")).width - Image.open(b.with_suffix(".png")).width) <= 2
               for a, b in zip(wide, pdfs))
    # A selectivity without a workload, and a target that disagrees with the classes, are refused.
    with pytest.raises(ValueError, match="no workload"):
        plot_drift_selectivity(panels, 0.05, TARGET, tmp_path / "out", "drift_sel")
    with pytest.raises(ValueError, match="does not match"):
        plot_drift_selectivity(panels, 0.01, 0.99, tmp_path / "out", "drift_sel")


def test_drift_qps_draws_the_points_at_the_target(tmp_path, monkeypatch):
    # "b" misses the target at the last stage: the QPS figures leave that point out and state the
    # target in the y label, while the recall figures draw it.
    path = write_drift(tmp_path / "points.csv", (500, 750, 1000))
    seen = capture_figures(monkeypatch)
    plot_drift_panels(path, TARGET, tmp_path / "out", "all")
    plot_drift_selectivity([("Insert", path)], 0.01, TARGET, tmp_path / "out", "one")
    for name, panels in (("all", len(SELECTIVITIES)), ("one", 1)):
        qps, recall = seen[f"{name}_qps"], seen[f"{name}_recall"]
        assert qps["ylabel"] == AT_TARGET and recall["ylabel"] == "Recall"
        assert [text for text in qps["legend"] if text] == ["a", "a (batch)", "b"]
        assert [text for text in recall["legend"] if text] == ["a", "a (batch)", "b", "target 0.95"]
        assert (qps["filled"], qps["hollow"], qps["dotted"]) == (8 * panels, 0, 0)
        assert recall["filled"] == 9 * panels
        # The points CSV keeps the point left out, with its class.
        with (tmp_path / f"out/{name}_points.csv").open() as f:
            assert sum(row["point"] == "hollow" for row in csv.DictReader(f)) == panels


def set_recall(path: Path, recall: float, **where: str) -> None:
    """Set the recall, and the point class if there is one, of the rows of a CSV that match ``where``."""

    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if all(row[k] == v for k, v in where.items()):
            row["recall_tie"] = recall
            if "point" in row:
                row["point"] = point_class(recall, TARGET)
    write_csv(path, rows)


@pytest.mark.parametrize("kind", ["panels", "drift", "drift_selectivity"])
def test_qps_panels_below_the_target(tmp_path, monkeypatch, kind):
    # A line that reaches the target nowhere in a panel is left out with a warning that names both; a
    # panel where no line reaches it is refused before anything is written.
    out = tmp_path / "out"
    if kind == "panels":
        source = write_static(tmp_path / "results") / "results.csv"
        where, title, line = {}, "A", "b"

        def plot():
            return plot_panels([("A", source.parent)], out, "x")
    else:
        source = write_drift(tmp_path / "points.csv", (500, 750, 1000))
        where, line = {"workload_id": "w1"}, r"a \(batch\)"
        title = "Selectivity 1%" if kind == "drift" else "Insert"

        def plot():
            if kind == "drift":
                return plot_drift_panels(source, TARGET, out, "x")
            return plot_drift_selectivity([("Insert", source)], 0.01, TARGET, out, "x")

    one = {"method_name": "b"} if kind == "panels" else {"method_name": "a", "execution": "batch"}
    set_recall(source, 0.93, **one, **where)
    seen = capture_figures(monkeypatch)
    with pytest.warns(UserWarning, match=f"panel '{title}': no point of {line} reaches") as caught:
        plot()
    assert len(caught) == 1
    assert seen["x" if kind == "panels" else "x_qps"]["hollow"] == 0

    out = tmp_path / "refused"
    set_recall(source, 0.93, **where)
    with pytest.raises(ValueError, match=f"panel '{title}': no point reaches the recall target 0.95"):
        plot()
    assert not out.exists()
    if kind == "panels":
        # With the recall classes, the points below the target are drawn, so there is nothing to refuse.
        plot_panels([("A", source.parent)], out, "x", recall_classes=True)
        assert (out / "x.pdf").stat().st_size > 0


def test_drift_selectivity_settings_per_panel(tmp_path):
    # One method may use a different update setting in each experiment: the pooled legend
    # gets an entry for each, while two such settings within one panel are still refused.
    def with_setting(path: Path, update: dict) -> Path:
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if r["method_name"] == "b":
                r["update_params"] = json.dumps(update)
        return write_csv(path, rows)

    insert = write_drift(tmp_path / "insert.csv", (500, 750, 1000))
    delete = with_setting(write_drift(tmp_path / "delete.csv", (1000, 750, 500)),
                          {"execution": "single", "refresh": True})
    pdfs = plot_drift_selectivity([("Insert", insert), ("Delete", delete)], 0.01, TARGET, tmp_path / "out", "mixed")
    assert all(p.stat().st_size > 0 for p in pdfs)
    with insert.open() as f:
        rows = list(csv.DictReader(f))
    with delete.open() as f:
        rows += [r for r in csv.DictReader(f) if r["method_name"] == "b"]
    both = write_csv(tmp_path / "both.csv", rows)
    with pytest.raises(ValueError, match="same execution 'single'"):
        plot_drift_selectivity([("Both", both)], 0.01, TARGET, tmp_path / "refused", "both")
    assert not (tmp_path / "refused").exists()


def test_select_workload():
    # The target selectivity is matched with a tolerance; two workloads at one selectivity are refused.
    rows = [{"workload_id": "w1", "selectivity_target": 0.1 * 0.1}, {"workload_id": "w2", "selectivity_target": 0.5}]
    assert [r["workload_id"] for r in select_workload(rows, 0.01, Path("x"))] == ["w1"]
    rows.append({"workload_id": "w3", "selectivity_target": 0.01})
    with pytest.raises(ValueError, match="several workloads"):
        select_workload(rows, 0.01, Path("x"))


def test_drift_helpers():
    # The operation follows the live set across the stages; a batch line is named as such.
    def pts(*live: int) -> list[dict]:
        return [{"stage": s, "live_count": n} for s, n in enumerate(live)]

    assert operation_of(pts(500, 750, 1000)) == "insert"
    assert operation_of(pts(1000, 750, 500)) == "delete"
    assert operation_of(pts(1000, 1000, 1000)) == "update_attr"
    assert series_name("BFCT", '{"execution":"single"}', "single") == "BFCT"
    assert series_name("BFCT", '{"execution":"batch"}', "batch") == "BFCT (batch)"
    # The other keys of the update setting tell two settings of one method apart.
    assert series_name("BFCT", '{"execution":"batch","threads":8}', "batch") == "BFCT (threads=8) (batch)"


def write_update_times(path: Path, op: str) -> Path:
    """An update_times.csv: "a" single (10 items per stage) and batch, "b" single with a zero time, two stages."""

    rows = []
    for stage in (1, 2):
        for method, execution in (("a", "single"), ("a", "batch"), ("b", "single")):
            items = 1 if execution == "batch" else 10
            for i in range(items):
                seconds = 0.0 if method == "b" and stage == 1 and i == 0 else 1e-6 * (stage + i)
                rows.append({"problem": "p", "method_name": method, "runner": method, "build_params": "{}",
                             "update_params": json.dumps({"execution": execution}),
                             "op_id": f"{op}_s{stage:02d}" + ("" if execution == "batch" else f"_{i}"),
                             "stage": stage, "op": op, "count": 100 if execution == "batch" else 1,
                             "execution": execution, "seconds": seconds, "operation_seconds": seconds,
                             "extra_seconds": 0.0, "condition_index_seconds": ""})
    return write_csv(path, rows)


def test_update_time(tmp_path):
    # One panel per experiment, left to right, with a PNG; a skipped method is left out.
    paths = [write_update_times(tmp_path / f"{op}.csv", op) for op in ("insert", "delete", "update_attr")]
    pdf = plot_update_time([(p.stem, p) for p in paths], tmp_path / "out", "upd", skip={"b"})
    assert pdf.name == "upd.pdf"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["upd.pdf", "upd.png", "upd_stats.csv"]
    # One row per drawn group, the skipped method left out; the points of a batch group only.
    with (tmp_path / "out/upd_stats.csv").open() as f:
        stats = list(csv.DictReader(f))
    assert [(r["panel"], r["method_name"], r["execution"]) for r in stats] == \
        [(p.stem, "a", e) for p in paths for e in ("single", "batch")]
    single, batch = stats[0], stats[1]
    assert single["n"] == "20" and single["points"] == "" and single["whisker_percentiles"] == "1;99"
    assert float(single["median"]) == pytest.approx(np.median([1e-6 * (s + i) for s in (1, 2) for i in range(10)]))
    assert [float(v) for v in batch["points"].split(";")] == pytest.approx([1e-6, 2e-6])
    assert batch["batch_sizes"] == "100"
    with pytest.raises(ValueError, match="no update times"):
        plot_update_time([("x", paths[0])], tmp_path / "out", "x", skip={"a", "b"})
    with pytest.raises(ValueError, match="no panels"):
        plot_update_time([], tmp_path / "out", "x")
    # A method left out of one panel only; a skip for a panel that is not drawn is refused.
    plot_update_time([(p.stem, p) for p in paths], tmp_path / "out", "upd", panel_skip={"delete": {"a"}})
    with pytest.raises(ValueError, match="names no panel"):
        plot_update_time([(p.stem, p) for p in paths], tmp_path / "out", "upd", panel_skip={"x": {"a"}})
    # A method name to skip that no panel (or not that panel) has is refused: a misspelling.
    with pytest.raises(ValueError, match=r"--skip: no such method in any panel: \['c'\]"):
        plot_update_time([(p.stem, p) for p in paths], tmp_path / "out", "upd", skip={"b", "c"})
    with pytest.raises(ValueError, match=r"--panel-skip delete: no such method"):
        plot_update_time([(p.stem, p) for p in paths], tmp_path / "out", "upd", panel_skip={"delete": {"c"}})


def test_title_pad(tmp_path, monkeypatch):
    # The panel titles sit TITLE_PAD points above their plot areas in the saved figures, not
    # matplotlib's default 6 points: set_title reads axes.titlepad when it is called, so the pad
    # must be passed there.
    from bfct_bench.paper import common

    pads = []
    save = common.save

    def capture(fig, stem, *pads_):
        for ax in fig.axes:
            if ax.get_title():
                # titleOffsetTrans shifts the title up by the pad, in display units.
                pads.append(ax.titleOffsetTrans.get_matrix()[1, 2] * 72 / fig.dpi)
        return save(fig, stem, *pads_)

    monkeypatch.setattr(common, "save", capture)
    results = write_static(tmp_path / "results")
    plot_panels([("A", results), ("B", results)], tmp_path / "out", "row")
    path = write_update_times(tmp_path / "insert.csv", "insert")
    plot_update_time([("Insert", path)], tmp_path / "out", "upd")
    assert len(pads) == 3
    assert pads == pytest.approx([common.TITLE_PAD] * 3)


def test_update_time_legend_pad(tmp_path, monkeypatch):
    # The legend hangs LEGEND_PAD under the method names, closer than matplotlib's default gap.
    from bfct_bench.paper import common

    pads = []
    save = common.save

    def capture(fig, stem, *pads_):
        pads.extend(legend.borderaxespad for legend in fig.legends)
        return save(fig, stem, *pads_)

    monkeypatch.setattr(common, "save", capture)
    path = write_update_times(tmp_path / "insert.csv", "insert")
    plot_update_time([("Insert", path)], tmp_path / "out", "upd")
    assert pads == [LEGEND_PAD]
    assert LEGEND_PAD < common.LEGEND_GAP


def test_update_time_minmax(tmp_path):
    # With MINMAX_WHISKERS, the whiskers of a box are the smallest and largest samples.
    from bfct_bench.paper.update_time import MINMAX_WHISKERS
    from bfct_bench.plot_costs import Group

    values = np.array([1.0, 2.0, 3.0, 4.0, 1000.0])
    g = Group(series="a", method_name="a", update_params="{}", op="insert", execution="single", stage=None,
              values=values, clipped=0, batch_sizes=(1,))
    assert g.stats(MINMAX_WHISKERS)["whisker_high"] == 1000.0 and g.stats(MINMAX_WHISKERS)["whisker_low"] == 1.0
    assert g.stats()["whisker_high"] < 1000.0
    path = write_update_times(tmp_path / "insert.csv", "insert")
    pdf = plot_update_time([("Insert", path)], tmp_path / "out", "upd_minmax", whiskers=MINMAX_WHISKERS)
    assert pdf.stat().st_size > 0 and pdf.with_suffix(".png").stat().st_size > 0
    # The stats CSV gives the whiskers drawn: the smallest and largest samples.
    with (tmp_path / "out/upd_minmax_stats.csv").open() as f:
        rows = {(r["method_name"], r["execution"]): r for r in csv.DictReader(f)}
    a = rows[("a", "single")]
    assert a["whisker_percentiles"] == "0;100"
    assert float(a["whisker_low"]) == pytest.approx(1e-6) and float(a["whisker_high"]) == pytest.approx(11e-6)


def test_update_time_tails(tmp_path, monkeypatch):
    # --tails draws a dot at each percentile of a box, names them in the legend and writes them to the CSV,
    # in ascending order whatever the order given.
    from bfct_bench.paper import common
    from bfct_bench.paper.update_time import main as update_time_main

    labels, dots = [], []
    save = common.save

    def capture(fig, stem, *pads):
        labels.append([t.get_text() for t in fig.legends[0].get_texts()])
        dots.append([line.get_ydata() for line in fig.axes[0].lines
                     if line.get_marker() == "o" and len(line.get_ydata()) == 3])
        return save(fig, stem, *pads)

    monkeypatch.setattr(common, "save", capture)
    path = write_update_times(tmp_path / "insert.csv", "insert")
    a = next(g for g in read_groups(path, {"b"}) if g.is_box)
    expected = np.percentile(a.values, [0.1, 99.9, 100.0])
    args = ["--panel", f"Insert={path}", "--skip", "b", "--out", str(tmp_path / "out"), "--name"]
    assert update_time_main([*args, "plain"]) == 0
    assert update_time_main([*args, "tails", "--tails", "99.9", "0.1", "100"]) == 0
    assert "outliers (p0.1, p99.9, max)" in labels[1] and not any("max" in t for t in labels[0])
    assert dots[0] == [] and len(dots[1]) == 1 and dots[1][0] == pytest.approx(expected)
    for name, percentiles in (("plain", ""), ("tails", "0.1;99.9;100")):
        with (tmp_path / f"out/{name}_stats.csv").open() as f:
            rows = {r["execution"]: r for r in csv.DictReader(f)}
        assert rows["single"]["tail_percentiles"] == percentiles
        assert rows["batch"]["tail_values"] == "" and rows["batch"]["points"] != ""
    assert max(expected) == a.values.max()


def test_update_time_helpers(tmp_path):
    # A panel is as wide as its columns: "a" has two (single, batch), "b" one; 0.2 of gap per slot.
    groups = read_groups(write_update_times(tmp_path / "u.csv", "insert"))
    assert panel_width(groups) == pytest.approx(3 * 0.4 + 2 * 0.2)
    assert panel_width([g for g in groups if g.method_name == "b"]) == pytest.approx(0.4 + 0.2)
    assert parse_panel_skip("Attr=hnswlib,ACORN") == ("Attr", {"hnswlib", "ACORN"})
    for bad in ("Attr", "=a", "Attr=", "Attr=,"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_panel_skip(bad)


def test_update_time_groups(tmp_path):
    # Every stage pooled per series and execution; a zero time is raised to the floor and counted.
    groups = {(g.series, g.execution): g for g in read_groups(write_update_times(tmp_path / "u.csv", "insert"))}
    assert sorted(groups) == [("a", "batch"), ("a", "single"), ("b", "single")]
    assert groups[("a", "single")].values.size == 20 and groups[("a", "batch")].values.size == 2
    assert groups[("a", "batch")].batch_sizes == (100, 100)
    assert groups[("b", "single")].clipped == 1 and groups[("b", "single")].values.min() > 0.0


def write_ablation(path: Path, recall: float = 0.97) -> Path:
    """A study's points CSV: two datasets, three steps and a reference, three selectivities, one row not drawn."""

    rows = []
    for dataset in ("d1", "d2"):
        for i, stage in enumerate(("s1", "s2", "s3", "ref", "")):
            for s in SELECTIVITIES:
                r = recall if stage == "s1" and s == SELECTIVITIES[0] else 0.99
                rows.append({"dataset": dataset, "stage": stage, "extra": i, "selectivity_target": s,
                             "recall_tie": r, "qps": 100.0 * (i + 1) / s ** 0.2, "point": point_class(r, TARGET)})
    return write_csv(path, rows)


def test_ablation(tmp_path):
    from bfct_bench.paper.ablation import (
        STEP_COLORS,
        STEP_MARKERS,
        lines_of,
        plot_ablation,
    )

    points = write_ablation(tmp_path / "points.csv")
    series = [("s1", "first"), ("s2", "+ two"), ("s3", "+ three")]
    pdf = plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "abl", reference=("ref", "reference"),
                        panel_column="dataset", panels=[("d2", "D2\nline"), ("d1", "D1")], width=3.3,
                        legend_rows=3)
    assert pdf.name == "abl.pdf" and pdf.with_suffix(".png").stat().st_size > 0
    # The rows drawn, panel by panel in the order given, with the panel and the line's label; the empty stage is not.
    with (tmp_path / "out/abl_points.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0])[:3] == ["panel", "series", "dataset"]
    assert list(dict.fromkeys(r["panel"] for r in rows)) == ["D2\nline", "D1"]
    assert {r["series"] for r in rows} == {"first", "+ two", "+ three", "reference"}
    assert len(rows) == 2 * 4 * len(SELECTIVITIES)
    # One panel with a title, the legend on the right (filtered to one dataset).
    one = plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "one", width=3.3, legend_right=True,
                        title="Dataset", aspect=0.75, where=[("dataset", "d1")])
    assert one.stat().st_size > 0
    with (tmp_path / "out/one_points.csv").open() as f:
        assert {r["panel"] for r in csv.DictReader(f)} == {"Dataset"}
    # With fewer steps, the darkest colors with their markers; the reference is gray.
    lines = lines_of(series[:2], ("ref", "r"))
    assert [c for _, _, c, _ in lines] == [*STEP_COLORS[-2:], "#969696"]
    assert [m for _, _, _, m in lines[:2]] == list(STEP_MARKERS[-2:])


def test_ablation_where_and_note_unreached(tmp_path):
    from bfct_bench.paper.ablation import plot_ablation

    # One dataset in two metrics and another dataset; s2 never reaches the target with metric m1 of d1.
    rows = []
    for dataset, metric in (("d1", "m1"), ("d1", "m2"), ("d2", "m1")):
        for i, stage in enumerate(("s1", "s2")):
            for s in SELECTIVITIES:
                r = 0.85 if (dataset, metric, stage) == ("d1", "m1", "s2") else 0.99
                rows.append({"dataset": dataset, "metric": metric, "stage": stage, "selectivity_target": s,
                             "recall_tie": r, "qps": 100.0 * (i + 1), "point": point_class(r, TARGET)})
    points = write_csv(tmp_path / "points.csv", rows)
    series = [("s1", "A: one"), ("s2", "B: two")]
    panels = [("m1", "M1"), ("m2", "M2")]
    kwargs = {"panel_column": "metric", "panels": panels, "where": [("dataset", "d1")]}
    # Without the note, the unreached line stops the command.
    with pytest.raises(ValueError, match="'B: two' reaches the recall target in panel 'm1'"):
        plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "x", **kwargs)
    pdf = plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "w", note_unreached=True, **kwargs)
    assert pdf.stat().st_size > 0
    with (tmp_path / "out/w_points.csv").open() as f:
        drawn = list(csv.DictReader(f))
    # Only d1, and s2 left out of M1 only.
    assert {r["dataset"] for r in drawn} == {"d1"}
    assert {(r["panel"], r["series"]) for r in drawn} == {("M1", "A: one"), ("M2", "A: one"), ("M2", "B: two")}
    # A line left out of every panel, a target mismatch on an omitted line, a panel with no drawn line,
    # or a filter on a missing column, is an error.
    with pytest.raises(ValueError, match="no point of"):
        plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "x", note_unreached=True,
                      panel_column="metric", panels=[("m1", "M1")], where=[("dataset", "d1")])
    with pytest.raises(ValueError, match="does not match"):
        plot_ablation(points, 0.80, "stage", series, tmp_path / "out", "x", note_unreached=True, **kwargs)
    all_unreached = [dict(r, recall_tie=0.85, point=point_class(0.85, TARGET))
                     if (r["dataset"], r["metric"]) == ("d1", "m1") else r for r in rows]
    empty_panel_csv = write_csv(tmp_path / "empty_panel.csv", all_unreached)
    with pytest.raises(ValueError, match="no point reaches the recall target"):
        plot_ablation(empty_panel_csv, TARGET, "stage", series, tmp_path / "out", "x", note_unreached=True, **kwargs)
    with pytest.raises(ValueError, match="no column"):
        plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "x", where=[("nope", "d1")])


def test_ablation_below_target(tmp_path, monkeypatch):
    # The points below the target are left out of a line that reaches it elsewhere; the CSV keeps them.
    from bfct_bench.paper.ablation import plot_ablation

    rows = []
    for dataset in ("d1", "d2"):
        for i, stage in enumerate(("s1", "s2")):
            for s, low in zip(SELECTIVITIES, (0.99, 0.92, 0.85)):
                r = low if (dataset, stage) == ("d2", "s1") else 0.99
                rows.append({"dataset": dataset, "stage": stage, "selectivity_target": s,
                             "recall_tie": r, "qps": 100.0 * (i + 1), "point": point_class(r, TARGET)})
    points = write_csv(tmp_path / "points.csv", rows)
    series = [("s1", "A: one"), ("s2", "B: two")]
    kwargs = {"panel_column": "dataset", "panels": [("d1", "D1"), ("d2", "D2")]}
    seen = capture_figures(monkeypatch)
    # One column wide, two columns wide, and the legend on the right.
    for name, extra in (("one", {"width": 3.3}), ("two", {}), ("right", {"width": 3.3, "legend_right": True})):
        pdf = plot_ablation(points, TARGET, "stage", series, tmp_path / "out", name, aspect=0.75, **kwargs, **extra)
        assert pdf.stat().st_size > 0
        assert seen[name] == {"ylabel": AT_TARGET, "legend": ["A: one", "B: two"], "legends": 1,
                              "dotted": 0, "hollow": 0, "filled": len(rows) - 2}
        with (tmp_path / f"out/{name}_points.csv").open() as f:
            assert [row["point"] for row in csv.DictReader(f)] == [row["point"] for row in rows]
    # The reference in a last row of its own, under the last column of steps.
    kwargs_ref = {"reference": ("s2", "ref"), "legend_rows": 3, "width": 3.3, "ref_below": True, **kwargs}
    plot_ablation(points, TARGET, "stage", series[:1], tmp_path / "out", "below", **kwargs_ref)
    assert seen["below"]["legend"] == ["A: one", "", "ref"]
    for bad in ({"reference": None}, {"legend_right": True}, {"legend_rows": 1}):
        with pytest.raises(ValueError, match="--reference-below"):
            plot_ablation(points, TARGET, "stage", series[:1], tmp_path / "out", "x", **{**kwargs_ref, **bad})
    # Classes that disagree with the target, for a point below it and for one marked as hidden.
    with pytest.raises(ValueError, match="does not match"):
        plot_ablation(points, 0.91, "stage", series, tmp_path / "out", "x", **kwargs)
    bad_hidden = [dict(r, recall_tie=0.99, point="hidden") if (r["dataset"], r["stage"]) == ("d2", "s1") else r
                  for r in rows]
    with pytest.raises(ValueError, match="does not match"):
        plot_ablation(write_csv(tmp_path / "bad_hidden.csv", bad_hidden), TARGET, "stage", series, tmp_path / "out",
                      "x", **kwargs)


def test_ablation_reference_below():
    # Four steps in two by two and the reference under the fourth; an odd step leaves a blank above it.
    from matplotlib.lines import Line2D

    from bfct_bench.paper.ablation import reference_below

    steps, ref = [Line2D([], [], label=x) for x in "ABCD"], Line2D([], [], label="ref")
    assert [h.get_label() for h in reference_below(steps, ref, 3)] == ["A", "B", "", "C", "D", "ref"]
    assert [h.get_label() for h in reference_below(steps[:3], ref, 3)] == ["A", "B", "", "C", "", "ref"]


def test_ablation_y_labels(tmp_path):
    # Plain numbers at several ticks per decade within the view of the data.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bfct_bench.paper.ablation import plain_log_axis

    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.plot([1, 2], [1700.0, 12500.0])
    plain_log_axis(ax)
    low, high = ax.get_ylim()
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_yticklabels() if low <= t.get_position()[1] <= high and t.get_text()]
    assert labels == ["2000", "3000", "5000", "10000"]
    # Given the plot area's height, the densest labels that keep MIN_LABEL_GAP points apart:
    # tall enough for 3000 (log gap 0.176 of 0.87 decades), and then too low for it.
    plain_log_axis(ax, 60.0)
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_yticklabels() if low <= t.get_position()[1] <= high and t.get_text()]
    assert labels == ["2000", "3000", "5000", "10000"]
    plain_log_axis(ax, 40.0)
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_yticklabels() if low <= t.get_position()[1] <= high and t.get_text()]
    assert labels == ["2000", "5000", "10000"]
    plt.close(fig)
    # A low panel (54 pt high) over two decades must keep its labels rather than letting
    # LogLocator's auto-thinning drop every tick.
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    ax.set_position([0.2, 0.3, 0.35, 0.75 / 3.1])
    ax.set_yscale("log")
    ax.set_ylim(100.0, 10000.0)
    plain_log_axis(ax, ax.get_position().height * fig.get_figheight() * 72.0)
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_yticklabels() if 100.0 <= t.get_position()[1] <= 10000.0 and t.get_text()]
    assert labels == ["100", "300", "1000", "3000", "10000"]
    plt.close(fig)


def test_ablation_min_label_gap():
    from bfct_bench.paper.ablation import min_label_gap

    # 100..1000 drawn 100 points high: 100 and 300 are log10(3) apart (300 and 1000 more), and
    # the closest of 1, 2, 3, 5 is 200..300.
    assert min_label_gap((1.0, 3.0), 100.0, 1000.0, 100.0) == pytest.approx(100 * math.log10(3))
    assert min_label_gap((1.0, 2.0, 3.0, 5.0), 100.0, 1000.0, 100.0) == pytest.approx(100 * math.log10(1.5))
    # One tick in the view: nothing to overlap.
    assert min_label_gap((1.0,), 150.0, 900.0, 100.0) == math.inf


def test_ablation_refuses(tmp_path):
    from bfct_bench.paper.ablation import parse_pair, plot_ablation
    from bfct_bench.paper.common import check_aspect

    series = [("s1", "first"), ("s2", "second")]
    one = [("dataset", "d1")]
    points = write_ablation(tmp_path / "points.csv")
    # Duplicate selectivity in one panel (two datasets without --panel-column or --where).
    with pytest.raises(ValueError, match="duplicate selectivity"):
        plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "x")
    # A target that disagrees with the classes, a line or panel without points, a missing column.
    with pytest.raises(ValueError, match="does not match"):
        plot_ablation(points, 0.98, "stage", series, tmp_path / "out", "x", where=one)
    with pytest.raises(ValueError, match="no point of"):
        plot_ablation(points, TARGET, "stage", [*series, ("s9", "nine")], tmp_path / "out", "x", where=one)
    with pytest.raises(ValueError, match="in panel"):
        plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "x", panel_column="dataset",
                      panels=[("d9", "D9")])
    with pytest.raises(ValueError, match="no column"):
        plot_ablation(points, TARGET, "rule", series, tmp_path / "out", "x")
    with pytest.raises(ValueError, match="go together"):
        plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "x", panel_column="dataset")
    with pytest.raises(ValueError, match="--title is for one panel"):
        plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "x", panel_column="dataset",
                      panels=[("d1", "D1")], title="T")
    with pytest.raises(ValueError, match="at most"):
        plot_ablation(points, TARGET, "stage", [(f"v{i}", "l") for i in range(5)], tmp_path / "out", "x")
    # A reference row of its own needs a second legend row.
    with pytest.raises(ValueError, match="at least two legend rows"):
        plot_ablation(points, TARGET, "stage", series[:1], tmp_path / "out", "x", reference=series[1], where=one,
                      legend_rows=1, ref_below=True)
    for bad_aspect in (0.0, -0.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="finite and positive"):
            check_aspect(bad_aspect)
        with pytest.raises(ValueError, match="finite and positive"):
            plot_ablation(points, TARGET, "stage", series, tmp_path / "out", "x", aspect=bad_aspect, where=one)
    # Every refusal comes before anything is written.
    assert not (tmp_path / "out").exists()
    assert parse_pair("a=b\\nc") == ("a", "b\nc")
    for bad in ("a", "=b", "a="):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_pair(bad)


def test_selectivity_axis_keeps_minor_ticks_when_narrow() -> None:
    """A one-column panel keeps the minor ticks of each decade, as a wide one does."""

    import matplotlib.pyplot as plt

    points = [{"selectivity_target": s} for s in (0.001, 0.002, 0.005, 0.01, 0.1, 1.0)]
    for width in (0.8, 6.0):
        fig, ax = plt.subplots(figsize=(width, 1.0))
        try:
            ax.plot([0.001, 1.0], [1.0, 10.0])
            format_axes(ax, points)
            fig.canvas.draw()
            minor = [t for t in ax.xaxis.get_minorticklocs() if 0.001 <= t <= 1.0]
            # 2..9 in each of the three decades from 0.1% to 100%, but for those at
            # the major ticks 0.2% and 0.5%, which matplotlib draws only once.
            assert len(minor) == 3 * 8 - 2, width
        finally:
            plt.close(fig)


def test_pdf_embeds_no_type3_fonts(tmp_path: Path) -> None:
    """The PDF embeds TrueType fonts (Type 42), for plain text and for mathtext, not Type 3."""

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    ax.set_yscale("log")  # The powers of ten of the tick labels are mathtext.
    ax.plot([1.0, 2.0], [1.0, 1000.0])
    ax.set_ylabel("QPS@Recall$\\geq$0.95")
    data = write_figure(fig, tmp_path / "f").read_bytes()
    # The font dictionaries are uncompressed objects of the file.
    assert b"/FontFile2" in data and b"/CIDFontType2" in data
    assert b"/Type3" not in data


def test_adjusted_markers_keep_their_shape():
    """A plus or cross is larger, without an edge when filled (its notches stay open) and with a thin
    one when hollow (its arms stay white inside), and its legend entry looks like its filled points.
    A hollow triangle has a thinner edge at the same outer size, for a wider white
    face; every other marker keeps the method's size and the common edge."""

    from matplotlib.figure import Figure

    from bfct_bench.plot import (
        MARKER_EDGE,
        METHOD_STYLES,
        draw_series,
        method_handles,
        method_style,
    )

    size = 3.5
    for name, (_color, marker) in METHOD_STYLES.items():
        ax = Figure().add_subplot()
        st = {**method_style(name, [name]), "markersize": size}
        draw_series(ax, [0.1, 1.0], [10.0, 20.0], ["filled", "hollow"], st)
        filled, hollow = [ln for ln in ax.lines if ln.get_marker() == marker]
        (entry,) = method_handles([name], [], markersize=size)
        assert hollow.get_markerfacecolor() == "white"
        if marker in ("^", "v"):
            # The inscribed circle of a triangle as wide as it is high has a radius of 0.309 widths.
            inner, outer = (0.309 * hollow.get_markersize() + sign * hollow.get_markeredgewidth() / 2 for sign in (-1, 1))
            # With the common size and edge width, the ratio would be 0.29.
            assert inner / outer > 0.4
            assert outer == pytest.approx(0.309 * size + MARKER_EDGE / 2, rel=0.02)
            assert (filled.get_markersize(), filled.get_markeredgewidth()) == (size, MARKER_EDGE)
        elif marker in ("P", "X"):
            assert filled.get_markersize() > size and filled.get_markeredgewidth() == 0
            # An arm is about a third of the marker wide; half the edge width lies inside it on each side.
            assert hollow.get_markersize() / 3 - hollow.get_markeredgewidth() > 0.5
            # Both classes are about equally large, edges included.
            outer = [ln.get_markersize() + ln.get_markeredgewidth() for ln in (filled, hollow)]
            assert outer[0] == pytest.approx(outer[1], rel=0.05)
            assert (entry.get_markersize(), entry.get_markeredgewidth()) == (filled.get_markersize(), 0)
        else:
            assert {(ln.get_markersize(), ln.get_markeredgewidth()) for ln in (filled, hollow)} == {(size, MARKER_EDGE)}
            assert entry.get_markersize() == size
