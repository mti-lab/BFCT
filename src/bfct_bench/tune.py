"""Tune: find the search parameter that reaches a target recall at every selectivity (docs/benchmark.md).

Usage:

    python -m bfct_bench.tune --runner <executable> --problem <dir> \
        --base <file> --query <file> --config <run.json> --param <name> \
        --min <value> --max <value> --index-cache <dir> --out <dir> \
        [--target 0.95] [--metric recall_tie] [--queries 1000|all] [--seed 0] \
        [--step 10] [--no-remeasure] [--shards auto|<n>] [--memory-budget <GB>]

``run.json`` has exactly one search-parameter set; only ``--param`` is varied,
over the integers ``[min, max]``. The runs use a subset of the static
problem that evaluates at most ``--queries`` queries per workload
(``bfct_bench.subset``; ``all`` keeps every query, as the pipeline does with
``remeasure: false``).

``p_fix`` is the largest per-workload threshold, so once one workload's
threshold ``a`` is known, another needs only a check at ``a``, and a search of
its own only above ``a`` when it misses the target there:

1. The first value (``min``) is run on all workloads in one runner start,
   which builds the index into the cache when the cache has no entry, alone,
   so that the recorded build time is clean. The candidate ``p`` is ``min``.
2. Of the workloads that miss the target at ``p``, the one with the lowest
   recall leads: it climbs a grid (``min``, then about doubling values rounded
   to multiples of ``--step``, then ``max``) from ``p``, then searches the
   ``--step`` lattice between the grid values around the target. With spare
   jobs, a step measures several values at once (a k-ary search).
3. The leader's threshold becomes ``p``; every other workload that missed the
   target is measured at ``p`` in one step, and those that still miss it go
   back to step 2. A leader that misses the target at ``max`` is unreachable.

Every run after the first measures one value on one workload, reads the index
from the cache, and runs in parallel with the others of its step. A run can be
split by queries into shards (``--shards``; by default where its predicted
search time is long next to the overhead of a runner start); the IDs of the
shards are evaluated together on the unsharded subset, so the recall is that
of an unsharded run. The runner must save its index, and the first run must
leave the index in the cache, so that no further run builds it. Every run,
also one reused from an earlier tuning, must have been made by the same runner
executable (same SHA-256).

The parallel runs take at most ``--memory-budget`` together (default: 80 % of
``MemAvailable`` when the tuning starts). The memory of one run is the peak
RSS of a run that loads the index: the first run's, unless it built the index;
then the next run goes alone and its peak RSS is used. The number of parallel
runs is ``min(CPUs, budget / (1.1 * that))``, at least 1.

For workload ``w``, ``p*(w)`` is the smallest value from which every measured
value reaches the target (exact for a leader, an upper bound for a workload
done by a check). A workload that misses the target at ``max`` is unreachable
and excluded: ``p_fix`` is the largest ``p*(w)`` of the other workloads, so
that one selectivity the method cannot serve does not slow down the others.
Only when every workload is unreachable is ``p_fix`` ``max`` and the result
``capped``. Everything is written to ``<out>/tuning.json``; runs and subsets
under ``<out>`` are reused when the tuning is run again.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate import INVALID, compute_recall, compute_recall_tie, read_results
from .problem import (
    DEFAULT_SHA_CACHE,
    FormatError,
    Problem,
    check,
    sha256_file,
    write_json,
)
from .run import run, runner_version
from .search_param import with_param
from .subset import make_subset

METRICS = ("recall_tie", "recall")

# Share of the available memory the parallel runs may take together by default.
MEMORY_SHARE = 0.8
# Headroom over the measured peak RSS of one run, for the spread between workloads.
RSS_MARGIN = 1.1


# ---------------------------------------------------------------------------
# Parameter values


def coarse_grid(low: int, high: int, step: int) -> list[int]:
    """``low``, then about doubling values rounded to multiples of ``step``, then ``high``."""

    check(1 <= low <= high, f"bad range [{low}, {high}]")
    grid = [low]
    x = low
    while True:
        x *= 2
        v = round(x / step) * step
        if v >= high:
            break
        if v > grid[-1]:
            grid.append(v)
    if grid[-1] != high:
        grid.append(high)
    return grid


def lattice_between(low: int, high: int, step: int, count: int) -> list[int]:
    """Up to ``count`` multiples of ``step`` strictly between ``low`` and ``high``, evenly spread."""

    inner = list(range((low // step + 1) * step, high, step))
    if len(inner) <= count:
        return inner
    # Split the interval into count + 1 parts and take the point nearest each cut.
    picks = sorted({inner[round((i + 1) * (len(inner) + 1) / (count + 1)) - 1] for i in range(count)})
    return picks


def threshold(measured: dict[int, float], target: float) -> tuple[int | None, int | None]:
    """``(lo, hi)`` from the recall of each measured value.

    ``hi`` is the smallest measured value from which every larger measured
    value reaches ``target`` (``None`` if the largest does not); ``lo`` is the
    measured value just below ``hi`` (``None`` if there is none). With a recall
    that grows with the value, ``lo`` misses the target and ``hi`` reaches it;
    a larger value that misses it after a smaller one that reaches it moves
    ``hi`` above both.
    """

    values = sorted(measured)
    hi = None
    for v in reversed(values):
        if measured[v] < target:
            break
        hi = v
    if hi is None:
        return values[-1], None
    below = [v for v in values if v < hi]
    return (below[-1] if below else None), hi


def production_values(p_fix: int, low: int, high: int, step: int = 10) -> list[int]:
    """The values of the full runs: ``p_fix`` and ``p_fix + step`` within ``[low, high]``.

    Values below ``p_fix`` are not measured: ``p_fix`` is the smallest value
    that reaches the target on every workload of the subset.
    """

    return [v for v in (p_fix, p_fix + step) if low <= v <= high]


def extra_values(p_fix: int, high: int, step: int = 10) -> list[int]:
    """Values to add when no production value reaches the target: ``p_fix + 2 step``, ``+ 4 step``, ``+ 8 step``, ...

    The offset from ``p_fix`` doubles (the production values end at
    ``p_fix + step``), so a value far above ``p_fix`` takes a few runs, not
    one run per ``step``. ``high`` itself is included whenever the production
    values miss it, also off the lattice, since it is the value used when
    every other misses the target.
    """

    values = []
    offset = 2 * step
    while p_fix + offset <= high:
        values.append(p_fix + offset)
        offset *= 2
    if high > p_fix and high != p_fix + step and (not values or values[-1] != high):
        values.append(high)
    return values


def dynamic_values(p: int, low: int, high: int, step: int = 10) -> list[int]:
    """The values of a dynamic problem from the static value ``p``, within ``[low, high]``.

    They are ``p``, ``p + step``, ``p + 2 step`` and ``p + 4 step``; values
    below ``p`` are not measured.
    """

    return [v for v in (p, p + step, p + 2 * step, p + 4 * step) if low <= v <= high]


def choose_value(min_recall: dict[int, float], target: float) -> int | None:
    """The smallest value whose recall reaches ``target`` at every selectivity (``min_recall`` is the minimum over them)."""

    passing = [v for v, r in min_recall.items() if r >= target]
    return min(passing) if passing else None


def min_recall(recall: dict[int, dict[str, float]], excluded: list[str]) -> dict[int, float]:
    """Per value, the minimum recall over the workloads not in ``excluded``.

    ``recall`` maps each value to the recall of every workload. A value is left
    out when every workload is excluded, so that no value is chosen then.
    """

    result = {}
    for v, by_workload in recall.items():
        kept = [r for w, r in by_workload.items() if w not in excluded]
        if kept:
            result[v] = min(kept)
    return result


def unreachable_at(recall: dict[int, dict[str, float]], high: int, excluded: list[str], target: float) -> list[str]:
    """The workloads not in ``excluded`` whose recall at ``high`` misses ``target``, sorted."""

    return sorted(w for w, r in recall.get(high, {}).items() if w not in excluded and r < target)


# ---------------------------------------------------------------------------
# Runs


def available_memory() -> int | None:
    """``MemAvailable`` of /proc/meminfo in bytes, or ``None``."""

    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def default_memory_budget() -> int | None:
    """``MEMORY_SHARE`` of ``MemAvailable`` in bytes, or ``None`` when it is unknown."""

    memory = available_memory()
    return None if memory is None else int(memory * MEMORY_SHARE)


def parallel_jobs(budget: int | None, rss: int | None) -> int:
    """Parallel runs within the CPUs and within ``budget`` bytes at ``rss`` bytes (plus ``RSS_MARGIN``) per run."""

    jobs = os.cpu_count() or 1
    if budget and rss:
        jobs = min(jobs, int(budget // (rss * RSS_MARGIN)))
    return max(1, jobs)


class Tuning:
    """One tuning: the subsets, the runs and their measured recall under ``out``."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out: Path = args.out
        self.template = json.loads(args.config.read_text(encoding="utf-8"))
        check(len(self.template.get("search", [])) == 1, f"{args.config}: needs exactly one search-parameter set")
        self.problem = Problem(args.problem)
        check(self.problem.is_static, f"{args.problem}: tuning runs on static problems only")
        self.workloads = [w["workload_id"] for w in self.problem.manifest["workloads"]]
        # Without a saved index, every parallel run would build it again.
        self.version = runner_version(args.runner)
        check(bool(self.version.get("capabilities", {}).get("save_index")),
              f"{args.runner}: cannot save its index, which the tuning needs")
        # Runs under ``out`` are reused, so each must be checked to come from this executable.
        self.runner_sha256 = sha256_file(args.runner)
        # (workload, value) -> {"recall_tie", "recall", "phase", "run"}
        self.measurements: dict[tuple[str, int], dict[str, Any]] = {}
        # The memory budget is fixed when the tuning starts.
        self.budget: int | None = args.memory_budget or default_memory_budget()
        self.rss: int | None = None
        self.jobs: int | None = None
        self.pool: ThreadPoolExecutor | None = None
        self.subsets: dict[str, Path] = {}
        # Cost model of a runner start: the search
        # seconds of each measured (workload, value), summed over its shards,
        # and the overhead (wall time less search time) of the runs that loaded
        # the index. A run is split only so far that every shard searches at
        # least as long as the median overhead.
        self.search_seconds: dict[tuple[str, int], float] = {}
        self.overheads: list[float] = []
        # --shards: None chooses the shards from the cost model.
        args.shards = getattr(args, "shards", None)

    def log(self, message: str) -> None:
        # The pipeline passes its own log (args.log); called from several threads.
        log = getattr(self.args, "log", None)
        if log is None:
            print(f"[tune] {message}", flush=True)
        else:
            log(f"[tune] {message}")

    def config_for(self, value: int) -> Path:
        """A run.json whose one search-parameter set has ``--param`` set to ``value``."""

        path = self.out / f"configs/{self.args.param}_{value}.json"
        config = dict(self.template)
        config["search"] = [with_param(self.template["search"][0], self.args.param, value)]
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(config, indent=2) + "\n"
        if path.exists():
            check(path.read_text(encoding="utf-8") == text, f"{path}: differs from this tuning; delete {self.out}")
        else:
            tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
        return path

    @functools.cached_property
    def subset_queries(self) -> int:
        """The queries per checkpoint the subsets keep: ``--queries``, or every query when it is ``None``.

        Every query is kept as a subset of as many queries as the largest
        checkpoint evaluates, so that the runs go through the same per-workload
        subsets either way (with no sampling, the seed has no effect). It is
        computed once, since it reads the query rows of every checkpoint.
        """

        if self.args.queries is not None:
            return self.args.queries
        return max(len(self.problem.query_rows(op["checkpoint"])) for op in self.problem.search_ops)

    def subset(self, workloads: list[str] | None, name: str) -> Path:
        return make_subset(self.args.problem, self.out / f"subsets/{name}", self.subset_queries, self.args.seed,
                           workloads, log=self.log)

    def measure(self, subset_dir: Path, value: int, out: Path, phase: str) -> dict[str, Any]:
        """Run the runner on a subset with one value and record the recall of every search.

        Returns the runner's ``summary.json``, with the status ``invalid`` if
        the run returned an ID that is not live or does not satisfy its
        condition (then nothing is recorded).
        """

        a = self.args
        summary = run(a.runner, subset_dir, a.base, a.query, self.config_for(value), out,
                      sha_cache=a.sha_cache, index_cache=a.index_cache, timeouts=getattr(a, "timeouts", None),
                      log=self.log)
        # A reused run may come from an earlier build of the runner.
        recorded = self.run_info(out)["runner"]["sha256"]
        check(recorded == self.runner_sha256,
              f"{out}: made by another runner executable ({recorded}); delete {self.out}")
        if summary["status"] != "ok":
            return summary
        # The run script evaluated the run into its results.csv.
        if self.problem_of(subset_dir).manifest["subset"].get("shard") is not None:
            return summary  # one shard of a run: merged when every shard is done
        for row in read_results(out / "results.csv"):
            self.measurements[(row["workload_id"], value)] = {
                "workload_id": row["workload_id"], "value": value, "phase": phase,
                "recall_tie": row["recall_tie"], "recall": row["recall"], "run": str(out), "shards": 1,
            }
        return summary

    @staticmethod
    def problem_of(subset_dir: Path) -> Problem:
        return Problem(subset_dir)

    @staticmethod
    def run_info(out: Path) -> dict[str, Any]:
        return json.loads((out / "run_info.json").read_text(encoding="utf-8"))

    def check_index_cached(self, out: Path) -> None:
        """Check that the index of the run ``out`` is in the cache, so that the further runs load it.

        The first run may be reused from an earlier tuning whose cache entry has
        been deleted since; then every further run would build the index, in parallel.
        """

        record = self.run_info(out)["index_cache"]
        check(record is not None, f"{out}: ran without the index cache")
        entry = self.args.index_cache / self.version["name"] / record["key"]
        check((entry / "cache.json").exists(), f"{entry}: the index of {out} is not in the cache; "
              f"delete {out} to build it again")

    def recall_of(self, workload: str) -> dict[int, float]:
        return {v: m[self.args.metric] for (w, v), m in self.measurements.items() if w == workload}

    def reaches(self, workload: str, value: int) -> bool:
        return self.measurements[(workload, value)][self.args.metric] >= self.args.target

    # -- Cost model ---------------------------------------------------------

    def note_timing(self, out: Path, subset_dir: Path, workloads: list[str], value: int) -> None:
        """Record the search seconds per workload of the run ``out`` and, if it loaded the index, its overhead.

        The search seconds are the sum of the per-query latencies; the overhead
        is the rest of the run's wall time (start, checks, loading the index,
        evaluation), which every runner start pays once.
        """

        problem = Problem(subset_dir)
        total = 0.0
        for op in problem.search_ops:
            if op["workload"] not in workloads:
                continue
            seconds = float(np.sum(np.load(out / f"search/{op['checkpoint']}/0/latency_ms.npy"))) / 1000
            key = (op["workload"], value)
            self.search_seconds[key] = self.search_seconds.get(key, 0.0) + seconds
            total += seconds
        info = self.run_info(out)
        if (info.get("index_cache") or {}).get("state") == "hit":
            self.overheads.append(max(0.0, info["wall_seconds"] - total))

    def predicted_search(self, workload: str, value: int) -> float:
        """Predicted search seconds of one unsharded run of ``workload`` at ``value``.

        From the largest measured value below it, scaled in proportion to the
        value (the work of a search grows about linearly with the parameters
        tuned here); from the smallest measured value above it otherwise.
        """

        measured = {v: s for (w, v), s in self.search_seconds.items() if w == workload}
        below = [v for v in measured if v <= value]
        if below:
            v = max(below)
            return measured[v] * value / v
        above = [v for v in measured if v > value]
        return measured[min(above)] if above else 0.0

    def max_shards(self, workload: str) -> int:
        """The most shards a run of ``workload`` can be split into: its fewest queries at a checkpoint."""

        problem = Problem(self.subsets[workload])
        return min(problem.query_rows(op["checkpoint"]).shape[0] for op in problem.search_ops)

    def shards_for(self, workload: str, value: int, slots: int) -> int:
        """Shards of one run within ``slots`` parallel runs.

        With ``--shards n``, ``n``. Otherwise as many as keep each shard's
        search at least as long as the overhead of a runner start, so that at
        least half of the CPU time of the run goes to searching.
        """

        if self.args.shards is not None:
            k = self.args.shards
        else:
            overhead = statistics.median(self.overheads) if self.overheads else None
            k = int(self.predicted_search(workload, value) / overhead) if overhead else 1
        return max(1, min(k, slots, self.max_shards(workload)))

    # -- Runs of one (workload, value) ------------------------------------

    def shard_runs(self, workload: str, value: int, k: int) -> list[Path]:
        return [self.out / f"runs/shards/{workload}/{self.args.param}_{value}/k{k}/{i}" for i in range(k)]

    def reused_shards(self, workload: str, value: int) -> int | None:
        """The shards of a complete earlier run of ``(workload, value)`` under ``out`` (1: unsharded), or ``None``."""

        # run() renames a run directory into place once complete, so its existence would do;
        # run_info.json is checked as for the shards. Of several complete sharded runs, the fewest shards.
        if (self.out / f"runs/workloads/{workload}/{self.args.param}_{value}/run_info.json").exists():
            return 1
        root = self.out / f"runs/shards/{workload}/{self.args.param}_{value}"
        for d in sorted(root.glob("k*"), key=lambda d: int(d.name[1:])) if root.exists() else []:
            k = int(d.name[1:])
            if all((r / "run_info.json").exists() for r in self.shard_runs(workload, value, k)):
                return k
        return None

    def pieces(self, workload: str, value: int, k: int, phase: str) -> list[tuple[Path, Path]]:
        """``(subset, run directory)`` of every runner start of ``(workload, value)`` in ``k`` shards."""

        if k == 1:
            return [(self.subsets[workload], self.out / f"runs/workloads/{workload}/{self.args.param}_{value}")]
        subsets = [make_subset(self.args.problem, self.out / f"subsets/shards/{workload}/k{k}/{i}",
                               self.subset_queries, self.args.seed, [workload], log=self.log, shard=(i, k))
                   for i in range(k)]
        return list(zip(subsets, self.shard_runs(workload, value, k)))

    def merge(self, workload: str, value: int, k: int, phase: str) -> None:
        """Record the recall of ``(workload, value)`` from the IDs of its ``k`` shard runs.

        The IDs of the shards, in shard order, are the rows of the unsharded
        subset (``shard_positions``), so they are evaluated on that subset with
        the evaluator's functions: the recall is the one an unsharded run
        gives, bit for bit. Each shard run has been evaluated on its own
        subset as well, so its invalid IDs have been counted there.
        """

        runs = self.shard_runs(workload, value, k)
        subset = Problem(self.subsets[workload])
        ops = subset.search_ops
        check(len(ops) == 1, f"{self.subsets[workload]}: a workload of a static problem has one search")
        cp = ops[0]["checkpoint"]
        shards = [Problem(sub) for sub, _ in self.pieces(workload, value, k, phase)]
        rows = np.concatenate([p.query_rows(cp) for p in shards])
        check(np.array_equal(rows, subset.query_rows(cp)), f"{workload}: the shards do not cover its subset")
        ids = np.concatenate([np.load(r / f"search/{cp}/0/ids.npy") for r in runs])
        gt = subset.ground_truth(cp)
        check(ids.shape == gt.shape, f"{workload}: the shard runs return {ids.shape} IDs for {gt.shape}")
        offsets, tie_ids = subset.ground_truth_ties(cp, gt)
        boundary = subset.ground_truth_boundary(cp, gt, offsets)
        self.measurements[(workload, value)] = {
            "workload_id": workload, "value": value, "phase": phase,
            "recall_tie": float(np.mean(compute_recall_tie(ids, gt, offsets, tie_ids, boundary))),
            "recall": float(np.mean(compute_recall(ids, gt))),
            "run": str(runs[0].parent), "shards": k,
        }

    def run_step(self, tasks: list[tuple[str, int, int, str]]) -> dict[str, Any] | None:
        """Measure ``(workload, value, shards, phase)`` tasks, every runner start in parallel.

        Returns the tuning's result when a run ends ``timeout`` or ``invalid``,
        else ``None``. Every start of the step is waited for, so that none is
        left running when the tuning ends.
        """

        starts = []
        for w, v, k, phase in tasks:
            self.config_for(v)  # written here, before the runs that share it start
            starts += [(w, v, k, phase, sub, out) for sub, out in self.pieces(w, v, k, phase)]
        self.log("step: " + ", ".join(f"{w}={v}" + (f" ({k} shards)" if k > 1 else "") for w, v, k, _ in tasks))
        self.pool = self.pool or ThreadPoolExecutor(max_workers=self.jobs)
        futures = [self.pool.submit(self.measure, sub, v, out, phase) for w, v, k, phase, sub, out in starts]
        ended = [self.ended(f.result(), w, v) for (w, v, *_), f in zip(starts, futures)]
        stopped = next((x for x in ended if x is not None), None)
        if stopped is not None:
            return stopped
        for w, v, k, phase, sub, out in starts:
            self.note_timing(out, sub, [w], v)
        for w, v, k, phase in tasks:
            if k > 1:
                self.merge(w, v, k, phase)
        return None

    def task(self, workload: str, value: int, slots: int, phase: str) -> tuple[str, int, int, str]:
        """The task of ``(workload, value)``: with the shards of an earlier run when there is one."""

        k = self.reused_shards(workload, value)
        return workload, value, (k or self.shards_for(workload, value, slots)), phase

    # -- The tuning ---------------------------------------------------------

    def leader_values(self, workload: str, p: int, grid: list[int]) -> tuple[str, list[tuple[int, int]], int | None]:
        """The phase and the ``(value, shards)`` to measure next for the leader ``workload`` above ``p``.

        Among the measured values from ``p`` up (``p`` misses the target), while
        none reaches the target, the next grid values; then lattice points
        between the largest that misses it (``lo``) and ``hi``, the smallest
        from which every larger one reaches it. Slots that the shards of one
        run cannot use go to further values (a k-ary search). On the grid, a
        further value is taken only while its predicted search is no longer
        than the first value's or than the overhead of a runner start, so
        that it does not lengthen the step much: the grid values double, and
        so does their search. With ``--shards n``, ``jobs // n`` values are
        taken, independent of timing. Returns ``hi`` with no values when the
        leader is done; ``None`` with no values when it misses the target at
        ``max``.
        """

        a = self.args
        jobs = self.jobs
        measured = {v: r for v, r in self.recall_of(workload).items() if v >= p}
        lo, hi = threshold(measured, a.target)
        if hi is None:
            ups = [v for v in grid if v > max(measured)]
            if not ups:
                return "grid", [], None
            if a.shards is not None:
                k = self.shards_for(workload, ups[0], jobs)
                return "grid", [(v, k) for v in ups[:max(1, jobs // k)]], None
            limit = max(self.predicted_search(workload, ups[0]),
                        statistics.median(self.overheads) if self.overheads else 0.0)
            picked: list[tuple[int, int]] = []
            used = 0
            for v in ups:
                k = self.shards_for(workload, v, jobs)
                if picked and (used + k > jobs or self.predicted_search(workload, v) > limit):
                    break
                picked.append((v, k))
                used += k
            return "grid", picked, None
        width = max(1, jobs // self.shards_for(workload, hi, jobs))
        values = lattice_between(lo if lo is not None else p, hi, a.step, width)
        return "search", [(v, self.shards_for(workload, v, max(1, jobs // len(values)))) for v in values], hi

    def check_tasks(self, workloads: list[str], value: int) -> list[tuple[str, int, int, str]]:
        """Tasks that measure ``workloads`` at ``value``, sharing ``jobs`` slots.

        Each task takes one slot; the spare slots go, one at a time, to the
        task with the longest predicted search per shard, while its shards
        would still search at least as long as a runner start's overhead (with
        ``--shards n``, every task has ``n`` shards). Without a known positive
        overhead, every task keeps one shard, as in ``shards_for``: with an
        overhead of 0 any split would pass the test above.
        """

        overhead = statistics.median(self.overheads) if self.overheads else 0.0
        if self.args.shards is not None or overhead <= 0.0:
            return [self.task(w, value, self.jobs, "check") for w in workloads]
        shards = {w: self.reused_shards(w, value) for w in workloads}
        # Only the workloads without an earlier run take spare slots.
        growing = {w for w, k in shards.items() if k is None}
        shards = {w: k or 1 for w, k in shards.items()}
        spare = self.jobs - len(workloads)
        while spare > 0 and growing:
            w = max(sorted(growing), key=lambda w: self.predicted_search(w, value) / shards[w])
            if self.predicted_search(w, value) / (shards[w] + 1) < overhead or shards[w] >= self.max_shards(w):
                growing.remove(w)
                continue
            shards[w] += 1
            spare -= 1
        return [(w, value, shards[w], "check") for w in workloads]

    def tune(self) -> dict[str, Any]:
        a = self.args
        grid = coarse_grid(a.min, a.max, a.step)
        self.log(f"grid {a.param} = {grid} on {len(self.workloads)} workloads")
        # The first run covers every workload and builds the index when the
        # cache has no entry, alone.
        all_dir = self.subset(None, "all")
        first = self.out / f"runs/all/{a.param}_{grid[0]}"
        summary = self.measure(all_dir, grid[0], first, "grid")
        if summary["status"] != "ok":
            return {"status": summary["status"], "error": summary.get("error")}
        self.check_index_cached(first)
        self.note_timing(first, all_dir, self.workloads, grid[0])
        # A run that built the index peaks higher than one that loads it.
        if self.run_info(first)["index_cache"]["state"] == "hit":
            self.jobs = self.set_jobs(summary.get("peak_rss_bytes"), first)

        self.subsets = {w: self.subset([w], f"workloads/{w}") for w in self.workloads}
        p = grid[0]
        failing = [w for w in self.workloads if not self.reaches(w, p)]
        try:
            while failing:
                # The leader is the workload farthest from the target at p:
                # likely the one that sets p_fix, so that the others need one
                # check at its value.
                leader = min(failing, key=lambda w: self.measurements[(w, p)][a.metric])
                failing.remove(leader)
                if self.jobs is None and grid[-1] > p:
                    # The first run built the index: run the next one alone, to
                    # measure the memory of a run that loads it.
                    v = next(v for v in grid if v > p)
                    out = self.out / f"runs/workloads/{leader}/{a.param}_{v}"
                    self.log(f"alone: {leader}={v}")
                    self.config_for(v)
                    done = self.measure(self.subsets[leader], v, out, "grid")
                    stopped = self.ended(done, leader, v)
                    if stopped is not None:
                        return stopped
                    self.note_timing(out, self.subsets[leader], [leader], v)
                    self.jobs = self.set_jobs(done.get("peak_rss_bytes"), out)
                self.jobs = self.jobs or 1
                while True:
                    phase, values, hi = self.leader_values(leader, p, grid)
                    if not values:
                        break
                    tasks = [(leader, v, self.reused_shards(leader, v) or k, phase)
                             for v, k in values if (leader, v) not in self.measurements]
                    # The values are never measured yet (above every measured
                    # value, or strictly between two adjacent ones).
                    check(bool(tasks), f"{leader}: no new value to measure above {p}")
                    stopped = self.run_step(tasks)
                    if stopped is not None:
                        return stopped
                if hi is None:
                    self.log(f"{leader} misses {a.target} at {a.max}: unreachable")
                    continue
                p = hi
                self.log(f"{leader}: p* = {p}")
                todo = [w for w in failing if (w, p) not in self.measurements]
                if todo:
                    stopped = self.run_step(self.check_tasks(todo, p))
                    if stopped is not None:
                        return stopped
                failing = [w for w in failing if not self.reaches(w, p)]
        finally:
            if self.pool is not None:
                self.pool.shutdown()
        return self.result(grid, self.jobs)

    def ended(self, summary: dict[str, Any], workload: str, value: int) -> dict[str, Any] | None:
        """Check how a tuning run after the first ended: ``None`` when ``ok``, the tuning's result on a timeout.

        A timeout or an invalid result ends the whole tuning with that status
        (``timeout`` or ``invalid``), as on the first run, so that the method is
        done (run again only with ``--rerun``). Any other status is an error.
        """

        what = f"tuning run of {workload} at {self.args.param} = {value}"
        if summary["status"] in ("timeout", INVALID):
            self.log(f"{what} ended {summary['status']}: {summary.get('error')}")
            return {"status": summary["status"], "error": f"{what}: {summary.get('error')}"}
        check(summary["status"] == "ok", f"{what} ended {summary['status']}: {summary.get('error')}")
        return None

    def set_jobs(self, rss: int | None, run_dir: Path) -> int:
        """Fix the parallel runs from the peak RSS of ``run_dir``, a run that loaded the index."""

        self.rss = rss
        jobs = parallel_jobs(self.budget, rss)
        gib = 1 << 30
        self.log(f"{jobs} parallel jobs: {'?' if rss is None else f'{rss / gib:.2f}'} GiB per run "
                 f"({run_dir.name}), budget {'?' if self.budget is None else f'{self.budget / gib:.2f}'} GiB")
        return jobs

    def result(self, grid: list[int], jobs: int | None) -> dict[str, Any]:
        a = self.args
        workloads = []
        for w in self.workloads:
            _, hi = threshold(self.recall_of(w), a.target)
            entry = self.problem.workloads[w]
            workloads.append({"workload_id": w, "selectivity_target": entry.get("selectivity_target"),
                              "selectivity_realized": entry.get("selectivity_realized"), "p_star": hi})
        # A workload that misses the target at max is excluded from p_fix, so
        # that it does not push the value of every other workload up to max.
        unreachable = [w["workload_id"] for w in workloads if w["p_star"] is None]
        reached = [w["p_star"] for w in workloads if w["p_star"] is not None]
        p_fix = max(reached) if reached else a.max
        return {
            "status": "ok",
            "p_fix": p_fix,
            "capped": not reached,
            "unreachable": unreachable,
            # Without remeasuring (--no-remeasure, the pipeline's remeasure: false), the full runs measure p_fix only.
            "production_values": production_values(p_fix, a.min, a.max, a.step) if a.remeasure else [p_fix],
            "workloads": workloads,
            "grid": grid,
            "jobs": jobs,
            "memory_budget_bytes": self.budget,
            "rss_per_run_bytes": self.rss,
            "measurements": sorted(self.measurements.values(), key=lambda m: (m["workload_id"], m["value"])),
        }


def tune(args: argparse.Namespace) -> dict[str, Any]:
    """Run the tuning and write ``<out>/tuning.json``; return its content."""

    tuning = Tuning(args)
    found = tuning.tune()
    record = {
        "problem": {"path": str(args.problem.resolve()), "name": tuning.problem.name,
                       "manifest_sha256": tuning.problem.manifest_sha256},
        "runner": {"path": str(args.runner.resolve()), "sha256": tuning.runner_sha256, "version": tuning.version},
        "config": tuning.template,
        "param": args.param, "min": args.min, "max": args.max, "step": args.step,
        "target": args.target, "metric": args.metric, "queries": args.queries, "seed": args.seed,
        "remeasure": args.remeasure, "shards": args.shards,
        **found,
    }
    write_json(args.out / "tuning.json", record)
    if found["status"] == "ok":
        unreachable = found["unreachable"]
        note = ""
        if unreachable:
            note = (" (capped: every workload" if found["capped"] else " (excluded: " + ", ".join(unreachable)) \
                + f" misses {args.target} at {args.max})"
        tuning.log(f"p_fix {args.param} = {found['p_fix']}{note}")
    else:
        tuning.log(f"runner status {found['status']}: {found.get('error')}")
    return record


def _queries(text: str) -> int | None:
    """``--queries``: an integer, or ``all`` (``None``: every query)."""

    return None if text == "all" else int(text)


def _shards(text: str) -> int | None:
    """``--shards``: an integer >= 1, or ``auto`` (``None``)."""

    if text == "auto":
        return None
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1 or auto")
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runner", type=Path, required=True, help="runner executable")
    parser.add_argument("--problem", type=Path, required=True, help="static problem")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="run.json with one search-parameter set")
    parser.add_argument("--param", required=True, help="search parameter to vary")
    parser.add_argument("--min", type=int, required=True)
    parser.add_argument("--max", type=int, required=True)
    parser.add_argument("--index-cache", type=Path, required=True, help="root directory of the index cache")
    parser.add_argument("--out", type=Path, required=True, help="tuning directory (reused when it exists)")
    parser.add_argument("--target", type=float, default=0.95)
    parser.add_argument("--metric", choices=METRICS, default="recall_tie")
    parser.add_argument("--queries", type=_queries, default=1000,
                        help="evaluated queries per workload, or 'all' for every query")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step", type=int, default=10, help="lattice of the search")
    parser.add_argument("--remeasure", action=argparse.BooleanOptionalAction, default=True,
                        help="whether the full runs measure larger values when p_fix misses the target "
                        "(production_values); the pipeline passes its tuning.remeasure")
    parser.add_argument("--shards", type=_shards, default=None,
                        help="runner starts each measured value of a workload is split into, by queries "
                        "(default: auto, from the search time against the overhead of a runner start)")
    parser.add_argument("--memory-budget", type=float, default=None,
                        help="GB the parallel runs may take together (default: 80%% of MemAvailable)")
    parser.add_argument("--sha-cache", type=Path, default=DEFAULT_SHA_CACHE)
    args = parser.parse_args(argv)
    if args.step < 1 or (args.queries is not None and args.queries < 1):
        parser.error("--step and --queries must be at least 1")
    if args.memory_budget is not None:
        if args.memory_budget <= 0:
            parser.error("--memory-budget must be positive")
        args.memory_budget = int(args.memory_budget * 1e9)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        record = tune(args)
    except (FormatError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"tune: {exc}", file=sys.stderr)
        return 1
    return 0 if record["status"] in ("ok", "unsupported") else 1


if __name__ == "__main__":
    sys.exit(main())
