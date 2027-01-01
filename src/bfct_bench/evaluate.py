"""Evaluator: compute metrics from runner outputs and write CSV files.

Usage:

    python -m bfct_bench.evaluate --problem <dir> \
        --runs <runner output dir> [...] --out <results dir>

``results.csv`` has one row per search (checkpoint and search-parameter set);
``update_times.csv`` one row per timing sample of an update operation.

Every returned ID is checked: it must be live at the checkpoint and satisfy the
query's condition with the attribute values of that point. A run that returns
any other ID gets the status ``invalid`` on all of its rows (and no update
times), so that it is not compared like an ``ok`` run. The other statuses give
one row without metrics.

The metrics are defined in docs/benchmark.md ("Metrics"). Columns whose names
do not say it all:

- ``selectivity_realized`` is that of the drawn conditions, over every ID;
  ``live_count`` and ``selectivity_checkpoint`` are those of the checkpoint and
  follow the updates;
- ``build_time_sec`` is empty for an index loaded on another machine than the
  one that built it (``build_host_match`` false);
- ``filter_time_mean_ms`` and ``search_time_mean_ms`` are empty unless the
  runner separates the two parts;
- in ``update_times.csv``, ``seconds`` is the time of one item: a sample per item
  (``single``) or the operation's time divided by its items (``batch``). The two
  are different statistics and must not be pooled. ``condition_index_seconds``
  is the untimed rebuild of the shared condition evaluator's index and is not
  comparable across methods.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .metric import check_metric
from .problem import (
    Attributes,
    ConditionTable,
    FormatError,
    Problem,
    canonical_json,
    check,
    load_npy,
    write_csv,
)

RESULT_COLUMNS = [
    "problem", "manifest_sha256",
    "method_name", "runner", "runner_version",
    "build_params", "search_params", "update_params",
    "status", "error",
    "checkpoint_id", "stage", "workload_id",
    "selectivity_target", "selectivity_realized", "change_ratio", "live_count", "selectivity_checkpoint",
    "recall", "recall_tie", "invalid_ids", "invalid_id_rate", "qps", "p95_ms", "search_only_qps",
    "filter_time_mean_ms", "search_time_mean_ms",
    "build_time_sec", "index_size_bytes", "aux_size_bytes", "index_source", "build_host_match",
    "peak_rss_bytes", "post_build_rss_bytes", "search_rss_bytes", "vector_mode",
]

# Status of the rows of a run that ended ok but returned an ID that is not
# live or does not satisfy its query's condition (see the module docstring).
INVALID = "invalid"

UPDATE_TIME_COLUMNS = [
    "problem", "method_name", "runner", "build_params", "update_params",
    "op_id", "stage", "op", "count", "execution", "seconds", "operation_seconds", "extra_seconds",
    "condition_index_seconds",
]


# ---------------------------------------------------------------------------
# Metrics


def _row_keys(ids: np.ndarray, base: int) -> np.ndarray:
    """Distinct ``(row, ID)`` pairs of a 2-D ID array as keys ``row * base + id``, ignoring ``-1``.

    Each row is sorted on its own, so the keys come out sorted overall without
    a sort of the whole array.
    """

    s = np.sort(ids, axis=1)
    keep = s >= 0
    keep[:, 1:] &= s[:, 1:] != s[:, :-1]
    return (np.arange(ids.shape[0], dtype=np.int64)[:, None] * base + s)[keep]


def _contains(sorted_keys: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Whether each of ``keys`` is in ``sorted_keys`` (ascending)."""

    if sorted_keys.size == 0:
        return np.zeros(keys.shape, dtype=bool)
    pos = np.minimum(np.searchsorted(sorted_keys, keys), sorted_keys.size - 1)
    return sorted_keys[pos] == keys


def _recall_counts(pred: np.ndarray, gt: np.ndarray):
    """Per row: ``|P|``, ``|G|`` and ``|P ∩ G|`` over distinct IDs, ignoring ``-1``.

    Every row is handled at once by encoding each pair as one key, instead of
    a Python loop over rows.
    """

    q = gt.shape[0]
    base = max(1, 1 + max(int(pred.max(initial=-1)), int(gt.max(initial=-1))))
    p = _row_keys(pred, base)
    g = _row_keys(gt, base)
    hit = _contains(g, p)
    counts = [np.bincount(keys // base, minlength=q) for keys in (p, g, p[hit])]
    return counts[0], counts[1], counts[2]


def _ratio(n_p: np.ndarray, n_g: np.ndarray, hits: np.ndarray) -> np.ndarray:
    """``hits / |G|``; for an empty ``G``, ``1`` if ``P`` is empty and ``0`` otherwise."""

    empty = n_g == 0
    return np.where(empty, (n_p == 0).astype(np.float64), hits / np.where(empty, 1, n_g))


def compute_recall(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-query recall: ``|P ∩ G| / |G|`` over IDs, ignoring ``-1``."""

    n_p, n_g, hits = _recall_counts(pred, gt)
    return _ratio(n_p, n_g, hits)


def compute_recall_tie(pred: np.ndarray, gt: np.ndarray, tie_offsets: np.ndarray, tie_ids: np.ndarray,
                       boundary: np.ndarray) -> np.ndarray:
    """Per-query tie-aware recall: ``(|P ∩ C| + min(k - |C|, |P ∩ E|)) / |G|``.

    ``C`` is the entries of the ground truth row strictly closer than its
    farthest entry: all but the last ``boundary[j]`` entries of row ``j``.
    ``E`` is every candidate at the farthest distance: those last entries and
    the ties ``T`` of the row, ``tie_ids[tie_offsets[j]:tie_offsets[j+1]]``.
    A returned ID at the boundary distance thus fills only one of the
    ``k - |C|`` boundary seats and never replaces a strictly closer entry. A
    row with fewer than ``k`` entries has ``boundary`` 0 and no ties, so its
    value is ``|P ∩ G| / |G|``. The ties are live, match the condition and lie
    at the boundary distance by construction (``bfct_bench.problem``), so a
    hit is decided by ID alone.
    """

    q, k = gt.shape
    valid = gt >= 0
    n_g = valid.sum(axis=1)
    n_c = n_g - boundary
    in_c = valid & (np.arange(k)[None, :] < n_c[:, None])
    tie_rows = np.repeat(np.arange(q, dtype=np.int64), np.diff(tie_offsets))
    base = max(1, 1 + max(int(pred.max(initial=-1)), int(gt.max(initial=-1)), int(tie_ids.max(initial=-1))))
    rows = np.broadcast_to(np.arange(q, dtype=np.int64)[:, None], gt.shape)
    c_keys = np.sort(rows[in_c] * base + gt[in_c])
    in_e = valid & ~in_c
    e_keys = np.sort(np.concatenate([rows[in_e] * base + gt[in_e], tie_rows * base + tie_ids]))
    p = _row_keys(pred, base)
    n_p = np.bincount(p // base, minlength=q)
    hit_c = np.bincount(p[_contains(c_keys, p)] // base, minlength=q)
    hit_e = np.bincount(p[_contains(e_keys, p)] // base, minlength=q)
    return _ratio(n_p, n_g, hit_c + np.minimum(k - n_c, hit_e))


def invalid_counts(ids: list[np.ndarray], live: np.ndarray, conditions: ConditionTable, query_rows: np.ndarray,
                   attrs: Attributes) -> list[int]:
    """Per ID array of ``ids`` (one per search-parameter set, ``(q, k)``), the entries that are not valid.

    An entry other than ``-1`` is valid if the ID is live and satisfies the
    condition of its query row, evaluated on the attributes ``attrs`` by
    ``ConditionTable.matches`` (which agrees with ``Condition.matches``, the
    reference evaluator of the format). Each distinct (query, ID) pair over
    all the arrays is evaluated once, all pairs together, so the memory stays
    proportional to the results, not to the number of IDs.
    """

    if not ids:
        return []
    q = ids[0].shape[0]
    base = max(1, int(live.shape[0]))
    # Distinct (query, ID) pairs as sorted keys query * base + ID.
    keys = _row_keys(np.concatenate(ids, axis=1), base)
    j, cand = keys // base, keys % base
    ok = live[cand]
    ok[ok] = conditions.matches(query_rows[j[ok]], cand[ok], attrs)
    bad = keys[~ok]
    rows = np.arange(q, dtype=np.int64)[:, None] * base
    return [int(np.count_nonzero(_contains(bad, rows + a) & (a >= 0))) for a in ids]


def latency_metrics(latency_ms: np.ndarray, search_ms: np.ndarray | None) -> dict[str, float]:
    """QPS (queries over the sum of the latencies), P95 and search-only QPS (from the mean ``search_ms``).

    The search-only QPS is the QPS when the runner does not separate the
    condition evaluation from the search.
    """

    total_sec = float(np.sum(latency_ms) / 1000.0)
    qps = latency_ms.size / total_sec if latency_ms.size and total_sec > 0 else 0.0
    p95 = float(np.percentile(latency_ms, 95)) if latency_ms.size else 0.0
    search_only = qps
    if search_ms is not None and search_ms.size and float(np.mean(search_ms)) > 0:
        search_only = 1000.0 / float(np.mean(search_ms))
    return {"qps": float(qps), "p95_ms": p95, "search_only_qps": float(search_only)}


# ---------------------------------------------------------------------------
# Runner outputs


def _load_array(path: Path, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(load_npy(path))
    check(arr.dtype == np.dtype(dtype) and arr.shape == shape, f"{path}: {arr.dtype} {arr.shape}, expected {dtype} {shape}")
    return arr


def _optional_array(path: Path, dtype: str, shape: tuple[int, ...]) -> np.ndarray | None:
    return _load_array(path, dtype, shape) if path.exists() else None


def _read_summary(problem: Problem, run_dir: Path) -> dict[str, Any]:
    """Read ``summary.json`` and check that it ran this problem's manifest."""

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    # A run that failed before reading the manifest records no digest; it still
    # gets its row. Any recorded digest must be this problem's.
    recorded = summary.get("manifest_sha256")
    check(recorded == problem.manifest_sha256 or (recorded is None and summary["status"] != "ok"),
          f"{run_dir}: ran a different manifest ({recorded})")
    return summary


def _common_fields(problem: Problem, summary: dict[str, Any]) -> dict[str, Any]:
    """The columns every ``results.csv`` row of a run shares, from its ``summary.json``."""

    config = summary.get("config") or {}
    runner = summary.get("runner") or {}
    return {
        "problem": problem.name,
        "manifest_sha256": problem.manifest_sha256,
        "method_name": config.get("name"),
        "runner": runner.get("name"),
        "runner_version": runner.get("version"),
        "build_params": canonical_json(config.get("build", {})),
        "update_params": canonical_json(config.get("update", {})),
        "status": summary["status"],
        "error": summary.get("error"),
    }


def evaluate_runs(problem: Problem, runs: list[tuple[Path, dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    """The ``results.csv`` rows of each run ``(run directory, its summary.json)`` of ``problem``, in order.

    The operations are replayed once for all the runs, and what a checkpoint
    needs (ground truth, query rows, conditions) is read once and shared, so
    the cost of the replay does not grow with the number of runs. A run that
    did not end ``ok`` gets one row with its status.
    """

    out: list[list[dict[str, Any]]] = []
    ok: list[tuple[int, Path, dict[str, Any]]] = []
    for run_dir, summary in runs:
        config = summary.get("config") or {}
        common = _common_fields(problem, summary)
        if summary["status"] == "ok":
            ok.append((len(out), run_dir, summary))
            out.append([])
        else:
            out.append([{**common, "search_params": canonical_json(config.get("search", []))}])
    if not ok:
        return out

    top_k = problem.top_k
    n_base = int(problem.dataset["base"]["count"])
    tables: dict[str, ConditionTable] = {}  # per workload; a workload is searched at several checkpoints
    for op, live, attrs in problem.states():
        cp = op["checkpoint"]
        workload = problem.workloads[op["workload"]]
        query_rows = problem.query_rows(cp)
        q = query_rows.shape[0]
        gt = problem.ground_truth(cp)
        check(gt.shape[0] == q, f"checkpoint {cp}: gt has {gt.shape[0]} rows for {q} queries")
        tie_offsets, tie_ids = problem.ground_truth_ties(cp, gt)
        boundary = problem.ground_truth_boundary(cp, gt, tie_offsets)
        stage = problem.stages.get(op["stage"])
        cp_stats = problem.manifest.get("ground_truth", {}).get(cp, {})
        if op["workload"] not in tables:
            tables[op["workload"]] = problem.condition_table(op["workload"])
        for index, run_dir, summary in ok:
            config = summary["config"]
            outs = [run_dir / f"search/{cp}/{k}" for k in range(len(config["search"]))]
            ids = [_load_array(o / "ids.npy", "int64", (q, top_k)) for o in outs]
            for o, a in zip(outs, ids):
                check(bool(np.all((a >= -1) & (a < n_base))), f"{o / 'ids.npy'}: ID out of range")
            invalid = invalid_counts(ids, live, tables[op["workload"]], query_rows, attrs)
            common = _common_fields(problem, summary)
            run_fields = {key: summary.get(key) for key in
                          ("build_time_sec", "index_size_bytes", "aux_size_bytes", "index_source",
                           "build_host_match", "peak_rss_bytes", "post_build_rss_bytes", "search_rss_bytes",
                           "vector_mode")}
            for k, params in enumerate(config["search"]):
                o = outs[k]
                latency = _load_array(o / "latency_ms.npy", "float64", (q,))
                filter_ms = _optional_array(o / "filter_ms.npy", "float64", (q,))
                search_ms = _optional_array(o / "search_ms.npy", "float64", (q,))
                recall_tie = compute_recall_tie(ids[k], gt, tie_offsets, tie_ids, boundary)
                returned = int(np.count_nonzero(ids[k] >= 0))
                out[index].append({
                    **common,
                    "search_params": canonical_json(params),
                    "checkpoint_id": cp,
                    "stage": op["stage"],
                    "workload_id": op["workload"],
                    "selectivity_target": workload.get("selectivity_target"),
                    "selectivity_realized": workload.get("selectivity_realized"),
                    "change_ratio": None if stage is None else stage.get("change_ratio"),
                    "live_count": cp_stats.get("live_count"),
                    "selectivity_checkpoint": cp_stats.get("selectivity"),
                    "recall": float(np.mean(compute_recall(ids[k], gt))) if q else None,
                    "recall_tie": float(np.mean(recall_tie)) if q else None,
                    "invalid_ids": invalid[k],
                    "invalid_id_rate": invalid[k] / returned if returned else 0.0,
                    **latency_metrics(latency, search_ms),
                    "filter_time_mean_ms": None if filter_ms is None else float(np.mean(filter_ms)),
                    "search_time_mean_ms": None if search_ms is None else float(np.mean(search_ms)),
                    **run_fields,
                })
    for index, _, _ in ok:
        _mark_invalid_run(out[index])
    return out


def _mark_invalid_run(rows: list[dict[str, Any]]) -> None:
    """Give every row of a run the status ``invalid`` if any of its searches returned an invalid ID."""

    total = sum(r["invalid_ids"] for r in rows)
    if total:
        # Any invalid ID makes the whole run invalid; its metrics stay in the
        # rows for inspection. The error names the first offending search.
        first = next(r for r in rows if r["invalid_ids"])
        error = (f"{total} returned IDs over all searches are not live or do not satisfy the condition "
                 f"(first: {first['invalid_ids']} at checkpoint {first['checkpoint_id']}, "
                 f"search {first['search_params']})")
        for r in rows:
            r.update(status=INVALID, error=error)


def evaluate_run(problem: Problem, run_dir: Path, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the ``results.csv`` rows of one runner output directory, whose ``summary.json`` is ``summary``."""

    return evaluate_runs(problem, [(run_dir, summary)])[0]


def run_is_invalid(rows: list[dict[str, Any]]) -> bool:
    """Whether the ``results.csv`` rows of one run mark it ``invalid``."""

    return any(r["status"] == INVALID for r in rows)


def update_time_rows(problem: Problem, run_dir: Path, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the ``update_times.csv`` rows of one runner output directory (none unless ``ok``)."""

    if summary["status"] != "ok":
        return []
    config = summary.get("config") or {}
    runner = summary.get("runner") or {}
    common = {
        "problem": problem.name,
        "method_name": config.get("name"),
        "runner": runner.get("name"),
        "build_params": canonical_json(config.get("build", {})),
        "update_params": canonical_json(config.get("update", {})),
    }
    rows = []
    for op in problem.update_ops:
        out = run_dir / f"updates/{op['op_id']}"
        op_summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        # The outputs must be those of this operation, not of another one
        # written under its op_id.
        check(op_summary["op"] == op["op"], f"{out}: op {op_summary['op']!r} != {op['op']!r}")
        execution = op_summary["execution"]
        check(execution in ("single", "batch"), f"{out}: execution {execution!r}")
        count = int(op["count"])
        check(int(op_summary["count"]) == count, f"{out}: count {op_summary['count']} != {count}")
        seconds = _load_array(out / "seconds.npy", "float64", (count if execution == "single" else 1,))
        for s in seconds.tolist():
            rows.append({
                **common,
                "op_id": op["op_id"],
                "stage": op["stage"],
                "op": op["op"],
                "count": count,
                "execution": execution,
                "seconds": s,
                "operation_seconds": op_summary.get("operation_seconds"),
                "extra_seconds": op_summary.get("extra_seconds"),
                # Untimed upkeep of the shared condition evaluator's index;
                # empty for runners that do not use it.
                "condition_index_seconds": op_summary.get("condition_index_seconds"),
            })
    return rows


def _update_rows(problem: Problem, run_dir: Path, summary: dict[str, Any],
                 rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``update_time_rows`` of a run whose ``results.csv`` rows are ``rows``; none for an invalid run."""

    return [] if run_is_invalid(rows) else update_time_rows(problem, run_dir, summary)


def write_run_results(problem: Problem, run_dir: Path) -> list[dict[str, Any]]:
    """Evaluate one run of ``problem`` whose runner ended ``ok`` into its own directory; return its rows.

    The run gets ``results.csv`` and, when the problem has updates,
    ``update_times.csv``, with the columns of the files ``evaluate`` writes.
    The rows' status is ``invalid`` if the run returned an invalid ID.
    """

    summary = _read_summary(problem, run_dir)
    check(summary["status"] == "ok", f"{run_dir}: runner status {summary['status']}")
    rows = evaluate_run(problem, run_dir, summary)
    _write_run_files(problem, run_dir, rows, _update_rows(problem, run_dir, summary, rows))
    return rows


def _write_run_files(problem: Problem, run_dir: Path, rows: list[dict[str, Any]],
                     update_rows: list[dict[str, Any]]) -> None:
    write_csv(run_dir / "results.csv", RESULT_COLUMNS, rows)
    if problem.update_ops:
        write_csv(run_dir / "update_times.csv", UPDATE_TIME_COLUMNS, update_rows)


# Columns of results.csv read back as numbers by read_results.
NUMERIC_COLUMNS = ("selectivity_target", "selectivity_realized", "recall", "recall_tie", "qps", "p95_ms",
                   "search_only_qps")


def read_results(path: Path) -> list[dict[str, Any]]:
    """Read a ``results.csv``; the recall, QPS and selectivity columns become floats (empty: ``None``)."""

    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for c in NUMERIC_COLUMNS:
            row[c] = float(row[c]) if row[c] != "" else None
    return rows


def evaluate(problem_dir: Path, run_dirs: list[Path], out_dir: Path) -> list[dict[str, Any]]:
    return evaluate_groups([(problem_dir, run_dirs)], out_dir)


def evaluate_groups(groups: list[tuple[Path, list[Path]]], out_dir: Path,
                    per_run: bool = False) -> list[dict[str, Any]]:
    """Evaluate each group's runs on its problem directory into one ``results.csv`` and ``update_times.csv``.

    With ``per_run``, each run that ended ``ok`` also gets its own files
    again (``write_run_results``), so that they match the combined ones.
    """

    rows: list[dict[str, Any]] = []
    update_rows: list[dict[str, Any]] = []
    for problem_dir, run_dirs in groups:
        problem = check_problem(Problem(problem_dir))
        group_rows, group_updates = evaluate_problem_runs(problem, run_dirs, per_run=per_run)
        rows += group_rows
        update_rows += group_updates
    write_evaluation(out_dir, rows, update_rows)
    return rows


def check_problem(problem: Problem) -> Problem:
    """Check the metric and the files of ``problem`` before its runs are evaluated; return it."""

    check_metric(problem.dataset["metric"])
    # The runs were checked by the run script, but the evaluator is given its
    # own problem directory: check it too, since the metrics depend on it.
    problem.verify_files()
    return problem


def evaluate_problem_runs(problem: Problem, run_dirs: list[Path], per_run: bool = False
                          ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The ``results.csv`` and ``update_times.csv`` rows of ``run_dirs`` of a checked ``problem``.

    Nothing is written but, with ``per_run``, each run's own files (as in
    ``evaluate_groups``). The caller writes the combined files with
    ``write_evaluation``, so that it can evaluate groups of runs separately.
    """

    rows: list[dict[str, Any]] = []
    update_rows: list[dict[str, Any]] = []
    # Read and check summary.json once per run directory; replay the problem once for all runs.
    runs = [(run_dir, _read_summary(problem, run_dir)) for run_dir in map(Path, run_dirs)]
    for (run_dir, summary), run_rows in zip(runs, evaluate_runs(problem, runs)):
        run_updates = _update_rows(problem, run_dir, summary, run_rows)
        if per_run and summary["status"] == "ok":
            _write_run_files(problem, run_dir, run_rows, run_updates)
        rows += run_rows
        update_rows += run_updates
    return rows, update_rows


def write_evaluation(out_dir: Path, rows: list[dict[str, Any]], update_rows: list[dict[str, Any]]) -> None:
    """Write the combined ``results.csv`` and ``update_times.csv`` into ``out_dir``."""

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "results.csv", RESULT_COLUMNS, rows)
    write_csv(out_dir / "update_times.csv", UPDATE_TIME_COLUMNS, update_rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute metrics from runner outputs.")
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="runner output directories")
    parser.add_argument("--out", type=Path, required=True, help="directory for results.csv and update_times.csv")
    args = parser.parse_args(argv)
    try:
        rows = evaluate(args.problem, args.runs, args.out)
    except (FormatError, ValueError) as exc:
        print(f"evaluate: {exc}", file=sys.stderr)
        return 1
    print(f"evaluate: wrote {len(rows)} rows to {args.out / 'results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
