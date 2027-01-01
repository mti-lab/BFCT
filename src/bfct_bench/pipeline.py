"""Pipeline: generate, tune, run, evaluate and plot one experiment (docs/benchmark.md).

Usage:

    bfct-bench generate <experiment.yaml> [--paths paths.yaml]
    bfct-bench run      <experiment.yaml> [--paths paths.yaml] [--methods <name> ...] [--rerun]
                                          [--memory-budget <GB>] [--no-oracle]
    bfct-bench report   <experiment.yaml> [--paths paths.yaml] [--no-oracle] [--include-stale]
    bfct-bench status   <experiment.yaml> [--paths paths.yaml]
    bfct-bench methods  <experiment.yaml>

(or ``python -m bfct_bench.pipeline ...``). An experiment YAML holds one
problem, the methods and the tuning settings (``bfct_bench.config``);
``paths.yaml`` holds the machine paths.

The problem directory goes to ``<cache>/problems/``, under a name made from its
content (the problem block, the dataset files and the attribute index), so
experiments with the same problem share it. Indexes go to
``<cache>/indexes/``. Everything else goes to ``<work>/<experiment>/``, one
directory per method under ``methods/``:

- static: the tuning (``bfct_bench.tune``), then the production runs. With
  ``tuning.remeasure: false`` (the default), the tuning evaluates every query
  and one runner start measures ``p_fix``, which is used. With ``remeasure:
  true``, the tuning evaluates a subset of the queries, then one runner start
  per production value in ascending order, from ``p_fix`` up to the first
  value that reaches the target at every selectivity that is not excluded (one
  that misses the target at ``max``; when every one misses it in the tuning,
  ``max`` is judged on all queries instead).
- dynamic with searches: the value chosen for the method in the static
  experiment named by ``tuned_on`` (with ``remeasure`` there, also a few
  larger values), one runner start per update setting.
- update-only: one runner start per update setting.

A method's ``method.json`` records what its outputs were made from (the
fingerprint). A method whose fingerprint matches is done when it has
``selection.json`` and is resumed otherwise; one whose fingerprint differs is
an error until it is run again with ``--rerun``, which moves its outputs to
``trash/``. ``report`` evaluates every run and draws the figures again.

Outputs::

    <cache>/sha256.json                 dataset digests
    <cache>/problems/<dataset>-<key>/   problem directories (Pipeline.problem_dir)
    <cache>/indexes/<runner>/<key>/     cached indexes (bfct_bench.run)
    <work>/<experiment>/
      experiment.yaml, problem.json     the YAML and the problem of the last run
      run.log                           the log of every run and report
      methods/<method>/
        method.json                     the fingerprint
        tuning/                         static: tuning.json, subsets and runs (bfct_bench.tune)
        configs/<run>.json              the run.json of every run
        runs/<run>/                     runner outputs, run_info.json, runner.log and results.csv
        selection.json                  when the method is done
        error.txt                       when the pipeline failed on the method
      results/                          results.csv, update_times.csv, selection.json, failures.csv
      figures/                          redrawn as a whole by every report
      reports/include_stale/            report --include-stale: results/ and figures/, for inspection only
      trash/<method>-<time>/            outputs moved away by --rerun

An entry of ``selection.json`` (one per static method, one per update setting
of a dynamic one) holds ``status`` and ``error`` and, for a static method that
ended ``ok``: ``p_fix`` and ``tuning_capped`` (from the tuning), ``chosen``,
``reaches_target`` (whether it reaches the target on all queries at every
selectivity not excluded), ``excluded`` (the workloads that miss the target at
``max``; ``excluded_full``: those found on all queries), and ``min_recall`` and
``recall`` per measured value. A dynamic entry holds ``run`` (the run directory)
and ``update`` (its setting) and, if the experiment searches: ``p`` (the value
chosen in the ``tuned_on`` experiment), ``p_capped`` (whether that value is a
fallback) and ``values`` (those measured).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import __version__
from .attributes import ATTRIBUTE_INDEX
from .config import (
    DEFAULT_PATHS,
    TUNED_FIELDS,
    Experiment,
    Paths,
    load_experiment,
    load_paths,
    update_label,
)
from .evaluate import (
    INVALID,
    check_problem,
    evaluate_problem_runs,
    read_results,
    write_evaluation,
)
from .generate import PROBLEM_FILES_VERSION, ConfigError, generate
from .problem import (
    FormatError,
    Problem,
    canonical_json,
    check,
    dataset_sha256,
    sha256_file,
    write_csv,
    write_json,
)
from .run import run, runner_version
from .search_param import get_param, with_param
from .tune import (
    choose_value,
    dynamic_values,
    extra_values,
    min_recall,
    production_values,
    tune,
    unreachable_at,
)

# Errors of one method: recorded, and the pipeline goes on with the next method.
RUN_ERRORS = (FormatError, ConfigError, RuntimeError, OSError, subprocess.CalledProcessError)


# Errors from saved outputs of a stale method in an older format (a missing
# key, a value of another type): with --include-stale, that method is left out
# as a failure instead of stopping the whole inspection. A normal report reads
# outputs the current code made, where such an error is a bug and surfaces.
OLD_FORMAT_ERRORS = (KeyError, TypeError, ValueError)

# Keys of a selection entry that the report and its figures read: every entry,
# an ok static one, and every dynamic one (with searches: also DRIFT_ENTRY_KEYS).
ENTRY_KEYS = ("method_name", "status")
STATIC_OK_ENTRY_KEYS = ("param", "remeasure", "p_fix", "tuning_capped", "chosen", "reaches_target")
DYNAMIC_ENTRY_KEYS = ("run", "update")
DRIFT_ENTRY_KEYS = ("param", "remeasure", "p", "p_capped")


# The fingerprint field of the problem: a stale method whose recorded value
# differs ran another problem, which --include-stale must never evaluate.
PROBLEM_FIELD = "problem_manifest_sha256"


@dataclass(frozen=True)
class MethodState:
    """The state of a method (``Pipeline.method_state``)."""

    state: str
    detail: str
    # The fingerprint fields that changed (stale only; see method_state).
    changed: frozenset[str] = frozenset()


class Skipped(Exception):
    """A dynamic method has no value to start from: its tuned_on method is not done or did not end ok."""


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def file_lock(path: Path, what: str) -> Iterator[None]:
    """Hold an exclusive lock on ``path``; fail at once if another process holds it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"{what} is in use by another process ({path})") from None
        yield


def describe(entry: dict[str, Any]) -> str:
    """One selection entry in a few words, e.g. ``ok, patience = 80`` or ``execution_single: timeout``."""

    if "chosen" in entry:
        return (f"{entry['status']}, {entry['param']} = {entry['chosen']}"
                + ("" if entry["reaches_target"] else " (misses the target)"))
    return f"{entry['run']}: {entry['status']}" if "run" in entry else entry["status"]


def mark_invalid(entries: list[dict[str, Any]], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The selection entries, with status ``invalid`` for an ``ok`` one whose runs the evaluator marks invalid.

    A run is matched to an entry by method and update setting (none in a
    static problem, where any invalid run of the method marks it). The run
    script records each run's outcome when it makes the run, so an entry
    changes here only when the evaluation of a run changed since (an entry
    written by an older evaluator).
    """

    bad: dict[tuple[str, str], str] = {}
    for r in rows:
        if r["status"] == INVALID:
            bad.setdefault((r["method_name"], r["update_params"]), r["error"])
    out = []
    for x in entries:
        error = bad.get((x["method_name"], canonical_json(x.get("update", {}))))
        out.append({**x, "status": INVALID, "error": error} if x["status"] == "ok" and error else x)
    return out


# results/failures.csv: one row per failed measurement (failure_rows).
FAILURE_COLUMNS = ["method", "run", "status", "error"]


def failure_rows(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per selection entry that did not end ``ok`` (``invalid`` included).

    ``run`` names what failed: ``tuning`` or ``production`` for a static
    method (the tuning, or a production run at one of its values), or the run
    of the update setting (``execution_single``, ...) for a dynamic one.
    """

    rows = []
    for x in entries:
        if x["status"] == "ok":
            continue
        if "update" in x:
            run = x["run"]
        else:
            # A static entry has p_fix once its tuning ended ok.
            run = "production" if "p_fix" in x else "tuning"
        rows.append({"method": x["method_name"], "run": run, "status": x["status"], "error": x.get("error") or ""})
    return rows


def replace_dir(new: Path, old: Path) -> None:
    """Put directory ``new`` in place of ``old`` (which may not exist), discarding what ``old`` held."""

    trash = old.with_name(f".{old.name}.old-{os.getpid()}")
    if old.exists():
        os.replace(old, trash)
    os.replace(new, old)
    shutil.rmtree(trash, ignore_errors=True)


class Pipeline:
    """One experiment on one machine: its problem, its methods and its outputs."""

    def __init__(self, experiment: Experiment, paths: Paths, *, memory_budget: int | None = None) -> None:
        self.e = experiment
        self.paths = paths
        self.work = experiment.work_dir(paths.work)
        # Removing an experiment's directory must not remove the cache, nor a
        # cache entry the outputs of an experiment (e.g. an experiment named cache).
        check(not self.work.is_relative_to(paths.cache) and not paths.cache.is_relative_to(self.work),
              f"{experiment.path}: its work directory {self.work} overlaps the cache {paths.cache}")
        self.memory_budget = memory_budget  # bytes; None: the tuning's default
        self.timeouts = {"build": experiment.timeout["build_hours"] * 3600,
                         "update": experiment.timeout["update_hours"] * 3600}
        self.failures: list[str] = []
        self._log_lock = threading.Lock()  # the tuning logs from several threads
        self._runner_sha: dict[str, str] = {}
        self._runner_env: dict[str, Any] = {}
        self._problem_dir: Path | None = None
        # The tuned_on experiment and its pipeline, made once: they do not change
        # while this pipeline runs, and its pipeline caches the runner hashes.
        self._upstream: Pipeline | None = None

    def log(self, message: str) -> None:
        """Print a message and append it to ``run.log`` of the work directory."""

        line = f"[{self.e.name}] {message}"
        with self._log_lock:
            print(line, flush=True)
            if self.work.exists():
                with (self.work / "run.log").open("a", encoding="utf-8") as f:
                    f.write(f"{datetime.now().isoformat(timespec='seconds')} {line}\n")

    def fail(self, what: str, exc: Exception | str) -> None:
        self.log(f"{what}: FAILED: {exc}")
        self.failures.append(f"{what}: {exc}")

    # -- problem ---------------------------------------------------------------

    def dataset_files(self) -> dict[str, Path]:
        return self.paths.dataset(self.e.problem["dataset"]["name"])

    def problem_dir(self) -> Path:
        """``<cache>/problems/<dataset>-<key>``, the key made from what the problem directory depends on.

        The key covers the problem block with its defaults (not its comments
        or layout), the generator version, the version of the files the
        generator and the ground truth tool write (``PROBLEM_FILES_VERSION``),
        the content of the base and query files and, for attributes read from
        files, the attribute index.
        """

        if self._problem_dir is None:
            files = self.dataset_files()
            inputs: dict[str, Any] = {
                "problem": self.e.problem,
                "generator": __version__,
                "problem_files_version": PROBLEM_FILES_VERSION,
                "base_sha256": dataset_sha256(files["base"], self.paths.sha_cache),
                "query_sha256": dataset_sha256(files["query"], self.paths.sha_cache),
                "attributes_index_sha256": None,
            }
            if self.e.file_attributes:
                check("attributes" in files, f"{self.paths.file}: datasets.{self.e.problem['dataset']['name']} "
                      "needs attributes (the problem reads attributes from files)")
                inputs["attributes_index_sha256"] = sha256_file(files["attributes"] / ATTRIBUTE_INDEX)
            key = hashlib.sha256(canonical_json(inputs).encode("ascii")).hexdigest()
            self._problem_dir = self.paths.problems / f"{self.e.problem['dataset']['name']}-{key[:12]}"
        return self._problem_dir

    def generate(self) -> Problem:
        """The problem in the cache, generated first if it is not there yet."""

        out = self.problem_dir()
        if out.exists():
            self.log(f"problem {out} exists")
            return Problem(out)
        # Another experiment with the same problem may be generating it.
        with file_lock(out.with_name(f".{out.name}.lock"), f"generation of {out.name}"):
            if not out.exists():
                self.log(f"generate {out}")
                files = self.dataset_files()
                generate({"name": out.name, **self.e.problem_source}, files["base"], files["query"], out,
                         self.paths.ground_truth, sha_cache=self.paths.sha_cache, log=self.log,
                         attributes_dir=files.get("attributes"))
        return Problem(out)

    def problem(self) -> Problem | None:
        """The problem in the cache, or ``None`` when it has not been generated."""

        out = self.problem_dir()
        return Problem(out) if out.exists() else None

    # -- methods ---------------------------------------------------------------

    def method_dir(self, name: str) -> Path:
        return self.work / "methods" / name

    def runner_sha256(self, runner: str) -> str:
        if runner not in self._runner_sha:
            self._runner_sha[runner] = sha256_file(self.paths.runner(runner))
        return self._runner_sha[runner]

    def runner_env(self, runner: str) -> Any:
        """What the runner picks when it runs (``index_env`` of its ``--version``: BLAS library, SIMD level)."""

        if runner not in self._runner_env:
            self._runner_env[runner] = runner_version(self.paths.runner(runner)).get("index_env")
        return self._runner_env[runner]

    def upstream(self) -> Pipeline:
        """The pipeline of the tuned_on experiment, made once (its YAML is read once per pipeline)."""

        assert self.e.tuned_on is not None
        if self._upstream is None:
            self._upstream = Pipeline(load_experiment(self.e.tuned_on), self.paths)
        return self._upstream

    def source(self, name: str) -> tuple[Experiment, dict[str, Any], str]:
        """The tuned_on experiment, the selection entry of method ``name`` there and the SHA-256 of its file.

        The method must be defined the same way in both experiments (an error
        otherwise). Raises ``Skipped`` when the method is not done there with
        its current inputs, or did not end ``ok``.
        """

        upstream = self.upstream()
        source = upstream.e
        check(source.static, f"tuned_on {source.name} is not a static experiment")
        # A chosen value holds for its dataset and metric only.
        mine, theirs = self.e.problem["dataset"], source.problem["dataset"]
        check(mine == theirs, f"dataset {mine} differs from {theirs} of the tuned_on experiment {source.name}")
        mine, theirs = self.e.methods[name], source.methods.get(name)
        check(theirs is not None, f"{name}: not in the tuned_on experiment {source.name}")
        differ = [f for f in TUNED_FIELDS if mine[f] != theirs[f]]
        check(not differ, f"{name}: {', '.join(differ)} differ from the tuned_on experiment {source.name}")
        state, detail = upstream.state(name)
        if state != "done":
            raise Skipped(f"{name} is {state} in {source.name}" + (f" ({detail})" if detail else ""))
        path = upstream.method_dir(name) / "selection.json"
        entry = read_json(path)["entries"][0]
        if entry["status"] != "ok":
            raise Skipped(f"{name} ended {entry['status']} in {source.name}")
        return source, entry, sha256_file(path)

    def fingerprint(self, name: str, problem: Problem) -> dict[str, Any]:
        """What the outputs of method ``name`` are made from; ``method.json`` records it.

        The timeouts are left out: a run stopped by one is not run again
        unless asked (``--rerun``).
        """

        m = self.e.methods[name]
        fp: dict[str, Any] = {
            PROBLEM_FIELD: problem.manifest_sha256,
            "runner_sha256": self.runner_sha256(m["runner"]),
            # The same executable can measure differently when it loads another
            # BLAS library or dispatches to another SIMD level.
            "runner_env": self.runner_env(m["runner"]),
            "method": m,
        }
        if self.e.tuning is not None:
            fp["tuning"] = self.e.tuning
        if self.e.tuned_on is not None:
            source, _, digest = self.source(name)
            fp["tuned_on"] = {"experiment": source.name, "selection_sha256": digest}
        return fp

    def check_entries(self, name: str, entries: list[dict[str, Any]]) -> None:
        """Check that the selection entries of method ``name`` have the keys the report reads.

        A selection written by an older pipeline may lack some; the report of
        a stale method checks them before evaluating it, so that the figures
        do not stop on a missing key.
        """

        for x in entries:
            need = list(ENTRY_KEYS)
            if self.e.static:
                if x.get("status") == "ok":
                    need += STATIC_OK_ENTRY_KEYS
            else:
                need += DYNAMIC_ENTRY_KEYS + (DRIFT_ENTRY_KEYS if self.e.searches else ())
            missing = [k for k in need if k not in x]
            check(not missing, f"{name}: a selection entry lacks {', '.join(missing)} (an older format)")

    def state(self, name: str) -> tuple[str, str]:
        """The state of method ``name`` and a detail (``method_state`` without the changed fields)."""

        s = self.method_state(name)
        return s.state, s.detail

    def method_state(self, name: str, *, tolerate_inputs: bool = False) -> MethodState:
        """The state of method ``name``, a detail and, when stale, the fingerprint fields that changed.

        ``new`` (no outputs), ``stale`` (made from other inputs; the detail
        names them), ``done`` (the detail sums up the selection), ``failed``
        (stopped by an error; the detail is the error) or ``partial``. Raises
        ``Skipped`` for a new dynamic method without a value to start from.

        With ``tolerate_inputs`` (``report --include-stale``), a method with
        outputs whose current fingerprint cannot be computed (a missing
        runner, a method defined differently from its tuned_on experiment) is
        ``stale`` with the error as its detail, instead of raising it. Reading
        the recorded ``method.json`` still raises. Whether the problem changed
        is decided from the recorded manifest alone, so ``changed`` holds it
        even when the rest of the fingerprint cannot be computed.
        """

        d = self.method_dir(name)
        if not (d / "method.json").exists():
            if self.e.tuned_on is not None:
                self.source(name)
            return MethodState("new", "")
        recorded = read_json(d / "method.json")
        problem = self.problem()
        if problem is None:
            return MethodState("stale", "the problem is not in the cache", frozenset({PROBLEM_FIELD}))
        problem_changed = (frozenset({PROBLEM_FIELD}) if recorded.get(PROBLEM_FIELD) != problem.manifest_sha256
                           else frozenset())
        try:
            expected = self.fingerprint(name, problem)
        except Skipped as exc:
            return MethodState("stale", f"tuned_on: {exc}", problem_changed | {"tuned_on"})
        except RUN_ERRORS as exc:
            if not tolerate_inputs:
                raise
            # The saved outputs are read without the current runner or the
            # tuned_on definition, so they can still be inspected.
            return MethodState("stale", f"current inputs cannot be computed: {exc}", problem_changed)
        differ = sorted(k for k in recorded.keys() | expected.keys() if recorded.get(k) != expected.get(k))
        if differ:
            return MethodState("stale", ", ".join(differ) + " changed", frozenset(differ))
        if (d / "selection.json").exists():
            return MethodState("done", "; ".join(describe(x) for x in read_json(d / "selection.json")["entries"]))
        if (d / "error.txt").exists():
            return MethodState("failed", (d / "error.txt").read_text(encoding="utf-8").strip())
        return MethodState("partial", "")

    def run_one(self, name: str, problem: Problem, config: dict[str, Any], out: Path) -> dict[str, Any]:
        """Run method ``name`` with ``config`` into ``out`` (reused if it exists); return its ``summary.json``.

        The status and error are the run's outcome (``bfct_bench.run.run``):
        ``invalid`` if the run returned an ID that is not live or does not
        satisfy its condition.
        """

        m = self.e.methods[name]
        path = self.method_dir(name) / "configs" / f"{out.name}.json"
        write_json(path, config)
        files = self.dataset_files()
        summary = run(self.paths.runner(m["runner"]), problem.root, files["base"], files["query"], path, out,
                      sha_cache=self.paths.sha_cache, index_cache=self.paths.index_cache, timeouts=self.timeouts,
                      log=self.log)
        check(read_json(out / "run_info.json")["config"] == config, f"{out}: made with another run.json")
        return summary

    def tune(self, name: str, problem: Problem) -> dict[str, Any]:
        """The tuning of static method ``name``: its ``tuning.json``, made first if there is none."""

        m = self.e.methods[name]
        out = self.method_dir(name) / "tuning"
        if (out / "tuning.json").exists():
            return read_json(out / "tuning.json")
        self.log(f"{name}: tune {m['param']} in [{m['min']}, {m['max']}]")
        template = out / "template.json"
        write_json(template, {"name": name, "build": m["build"], "search": [with_param(m["search"], m["param"], m["min"])]})
        files = self.dataset_files()
        args = SimpleNamespace(
            runner=self.paths.runner(m["runner"]), problem=problem.root, base=files["base"], query=files["query"],
            config=template, param=m["param"], min=m["min"], max=m["max"], index_cache=self.paths.index_cache,
            out=out, memory_budget=self.memory_budget, sha_cache=self.paths.sha_cache, timeouts=self.timeouts,
            log=self.log, **self.e.tuning)
        return tune(args)

    def recall_by_value(self, out: Path, param: str) -> dict[int, dict[str, float]]:
        """The tuning metric per value of ``param`` and per workload, from a run's ``results.csv``."""

        result: dict[int, dict[str, float]] = {}
        for row in read_results(out / "results.csv"):
            value = get_param(json.loads(row["search_params"]), param)
            result.setdefault(value, {})[row["workload_id"]] = row[self.e.tuning["metric"]]
        return result

    def run_static(self, name: str, problem: Problem) -> list[dict[str, Any]]:
        """Tune, then run ``p_fix`` (and, with ``remeasure``, larger values up to the first that reaches the target).

        Returns the selection. Without ``remeasure`` (the default), the tuning
        evaluated every query, so ``p_fix`` reaches the target in its full run
        whenever the runs are deterministic; ``p_fix`` is measured alone and
        used either way, and a miss is recorded (``reaches_target`` false) and
        logged instead of measuring larger values.
        """

        m = self.e.methods[name]
        target, step = self.e.tuning["target"], self.e.tuning["step"]
        remeasure = self.e.tuning["remeasure"]
        entry: dict[str, Any] = {"method_name": name, "param": m["param"], "min": m["min"], "max": m["max"],
                                 "remeasure": remeasure}
        tuning = self.tune(name, problem)
        if tuning["status"] != "ok":
            self.log(f"{name}: tuning ended {tuning['status']}: {tuning.get('error')}")
            return [{**entry, "status": tuning["status"], "error": tuning.get("error")}]
        p_fix = tuning["p_fix"]
        # The workloads that miss the target at max in the tuning are left out
        # of the choice; the full runs never take them back. When every
        # workload misses it (capped), the tuning excludes none of them: the
        # full runs measure max on all queries and exclude by the same rule,
        # so that reaches_target comes from all queries.
        excluded = [] if tuning["capped"] else list(tuning["unreachable"])
        entry.update(p_fix=p_fix, tuning_capped=tuning["capped"])
        if remeasure:
            production = production_values(p_fix, m["min"], m["max"], step)
            values = production + extra_values(p_fix, m["max"], step)
        else:
            production = values = [p_fix]
        recall: dict[int, dict[str, float]] = {}
        chosen = None
        # One runner start per value in ascending order; the first value that
        # reaches the target at every selectivity not excluded is the smallest
        # measured one that does, so the larger values are not run.
        for v in values:
            extra = "" if v in production else f" (no smaller value reaches {target})"
            self.log(f"{name}: {m['param']} = {v}{extra}")
            config = {"name": name, "build": m["build"], "search": [with_param(m["search"], m["param"], v)]}
            out = self.method_dir(name) / "runs" / f"{m['param']}_{v}"
            summary = self.run_one(name, problem, config, out)
            if summary["status"] != "ok":
                return [{**entry, "status": summary["status"], "error": summary.get("error"), "run": out.name}]
            recall.update(self.recall_by_value(out, m["param"]))
            chosen = choose_value(min_recall(recall, excluded), target)
            if chosen is not None:
                break
        if chosen is None and not remeasure and not tuning["capped"]:
            # The tuning saw p_fix reach the target on these very queries at
            # every workload not excluded (also when p_fix is max): a miss
            # means the runs are not deterministic. p_fix stays the value, and
            # no workload is excluded for it.
            self.log(f"{name}: warning: {m['param']} = {p_fix} misses {target} on the queries it reached it on "
                     "in the tuning (not deterministic?); using it")
            return [{**entry, "status": "ok", "chosen": p_fix, "reaches_target": False,
                     "excluded": sorted(excluded), "excluded_full": [],
                     "min_recall": {str(v): r for v, r in sorted(min_recall(recall, excluded).items())},
                     "recall": {str(v): dict(sorted(r.items())) for v, r in sorted(recall.items())}}]
        # No value reached the target: max was measured last (without
        # remeasure, only when the tuning was capped, so that p_fix is max). The workloads that miss
        # the target at max on all queries are excluded as well, by the same
        # rule as in the tuning, and the choice is made again.
        excluded_full = [] if chosen is not None else unreachable_at(recall, m["max"], excluded, target)
        if excluded_full:
            self.log(f"{name}: " + ", ".join(excluded_full) + f" miss {target} at {m['max']} on all queries; excluded")
            excluded += excluded_full
            chosen = choose_value(min_recall(recall, excluded), target)
        reaches = chosen is not None
        if chosen is None:
            chosen = m["max"]
            self.log(f"{name}: {m['max']} misses {target}; using it")
        return [{**entry, "status": "ok", "chosen": chosen, "reaches_target": reaches,
                 "excluded": sorted(excluded), "excluded_full": excluded_full,
                 "min_recall": {str(v): r for v, r in sorted(min_recall(recall, excluded).items())},
                 # Every workload, excluded or not, so that how far an excluded one misses stays on record.
                 "recall": {str(v): dict(sorted(r.items())) for v, r in sorted(recall.items())}}]

    def run_dynamic(self, name: str, problem: Problem) -> list[dict[str, Any]]:
        """Run the dynamic problem once per update setting; return one selection entry per run."""

        m = self.e.methods[name]
        entry: dict[str, Any] = {"method_name": name}
        search: list[dict[str, Any]] = []
        if self.e.searches:
            source, chosen, _ = self.source(name)
            p = chosen["chosen"]
            # With remeasure (of the tuned_on experiment), p and a few larger
            # values, the figure taking the smallest that reaches the target at
            # stage 0; without it, p alone, used at every stage.
            remeasure = source.tuning["remeasure"]
            values = dynamic_values(p, m["min"], m["max"], source.tuning["step"]) if remeasure else [p]
            search = [with_param(m["search"], m["param"], v) for v in values]
            # Whether p is a fallback: capped in the tuning or missing the target in the full runs.
            entry.update(param=m["param"], tuned_on=source.name, remeasure=remeasure, p=p,
                         p_capped=chosen["tuning_capped"] or not chosen["reaches_target"],
                         excluded=chosen.get("excluded", []), values=values)
        entries = []
        for update in m["update"]:
            label = update_label(update)
            self.log(f"{name}: {label}" + (f", {m['param']} = {entry['values']}" if search else ""))
            config = {"name": name, "build": m["build"], "search": search, "update": update}
            summary = self.run_one(name, problem, config, self.method_dir(name) / "runs" / label)
            entries.append({**entry, "run": label, "update": update, "status": summary["status"],
                            "error": summary.get("error")})
        return entries

    def run_method(self, name: str, problem: Problem, rerun: bool) -> None:
        """Run method ``name`` unless it is done; with ``rerun``, discard its outputs to ``trash/`` first."""

        d = self.method_dir(name)
        if rerun and d.exists():
            # Check that the method can start before its outputs move: a missing
            # runner, or a tuned_on method that is not done, must not lose them.
            try:
                self.fingerprint(name, problem)
            except Skipped as exc:
                self.log(f"{name}: skipped, the old outputs stay: {exc}")
                return
            trash = self.work / "trash" / f"{name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            trash.parent.mkdir(parents=True, exist_ok=True)
            os.replace(d, trash)
            self.log(f"{name}: moved the old outputs to {trash}")
        try:
            state, detail = self.state(name)
        except Skipped as exc:
            self.log(f"{name}: skipped: {exc}")
            return
        if state == "stale":
            self.fail(name, f"the outputs were made from other inputs ({detail}); "
                            f"run again with --methods {name} --rerun")
            return
        if state == "done":
            self.log(f"{name}: done ({detail}), skipped")
            return
        if state == "new":
            write_json(d / "method.json", self.fingerprint(name, problem))
        else:
            self.log(f"{name}: resuming")
        (d / "error.txt").unlink(missing_ok=True)
        try:
            entries = self.run_static(name, problem) if self.e.static else self.run_dynamic(name, problem)
        except (*RUN_ERRORS, Skipped) as exc:
            # A Python-side error, not a runner status: the method resumes on the next run.
            (d / "error.txt").write_text(f"{exc}\n", encoding="utf-8")
            self.fail(name, exc)
            return
        write_json(d / "selection.json", {"experiment": self.e.name, "method_name": name, "entries": entries})
        self.log(f"{name}: done ({'; '.join(describe(x) for x in entries)})")

    # -- commands --------------------------------------------------------------

    def select(self, methods: list[str] | None) -> list[str]:
        for n in methods or []:
            check(n in self.e.methods, f"--methods: {n!r} is not in {self.e.path}")
        return [n for n in self.e.methods if not methods or n in methods]

    def run(self, methods: list[str] | None = None, rerun: bool = False, oracle: bool = True) -> None:
        """Generate the problem, run the selected methods (default: all) and report."""

        names = self.select(methods)
        self.work.mkdir(parents=True, exist_ok=True)
        with file_lock(self.work / ".lock", str(self.work)):
            (self.work / "experiment.yaml").write_text(self.e.path.read_text(encoding="utf-8"), encoding="utf-8")
            problem = self.generate()
            write_json(self.work / "problem.json", {"path": str(problem.root), "name": problem.name,
                                                    "manifest_sha256": problem.manifest_sha256})
            for name in names:
                try:
                    self.run_method(name, problem, rerun)
                except RUN_ERRORS as exc:
                    self.fail(name, exc)
            try:
                self.report_locked(oracle)
            except RUN_ERRORS as exc:
                # Recorded with the methods' failures, which are still listed below.
                self.fail("report", exc)
        if self.failures:
            raise RuntimeError(f"{len(self.failures)} failed:\n" + "\n".join(self.failures))
        self.log("done")

    def report(self, oracle: bool = True, *, include_stale: bool = False) -> None:
        check(self.work.exists(), f"{self.work}: not run yet")
        with file_lock(self.work / ".lock", str(self.work)):
            self.report_locked(oracle, include_stale=include_stale)
        if self.failures:
            raise RuntimeError(f"{len(self.failures)} failed:\n" + "\n".join(self.failures))

    def report_locked(self, oracle: bool, *, include_stale: bool = False) -> None:
        """Evaluate every run of the methods that are not stale into ``results/``; draw ``figures/``.

        Each run's own ``results.csv`` is written again too, so that it
        matches the combined file. A method whose state cannot be read (for
        example, defined differently in tuned_on) is recorded as a failure and
        left out; the other methods are still reported.

        With ``include_stale``, include stale methods of the same problem in
        ``reports/include_stale/``. Leave the normal report and every method's
        files alone, and record the stale reasons in the combined selection.
        A stale method is evaluated on its own, so that saved outputs it cannot
        read leave out that method only; one without ``selection.json`` has
        no chosen value to show and is left out.
        """

        report_dir = self.work / "reports" / "include_stale" if include_stale else self.work
        problem = self.problem()
        if problem is None:
            # An earlier inspection is of another problem: remove it so that
            # it does not look like this one's (it is made again each time).
            if include_stale:
                shutil.rmtree(report_dir, ignore_errors=True)
            self.fail("report", "the problem is not in the cache; run generate first")
            return
        runs: list[Path] = []  # of the methods that are not stale, evaluated together
        stale_runs: dict[str, list[Path]] = {}  # per stale method, each evaluated on its own
        selections: dict[str, dict[str, Any]] = {}
        stale_methods: dict[str, str] = {}
        method_errors = (*RUN_ERRORS, *OLD_FORMAT_ERRORS) if include_stale else RUN_ERRORS
        for name in self.e.methods:
            try:
                s = self.method_state(name, tolerate_inputs=include_stale)
                state, detail = s.state, s.detail
                d = self.method_dir(name)
                # Dot directories are the run script's temporary outputs of
                # unfinished runs (``.<run>.tmp-<pid>``), not runs.
                mine = sorted(p.parent for p in d.glob("runs/*/summary.json") if not p.parent.name.startswith("."))
                selection = read_json(d / "selection.json") if (d / "selection.json").exists() else None
                if state == "stale":
                    if not include_stale:
                        self.log(f"report: {name} is stale ({detail}), left out")
                        continue
                    # A stale runner or parameter choice can be inspected, but
                    # results of another dataset, metric or workload must never
                    # be evaluated against this problem's ground truth.
                    check(PROBLEM_FIELD not in s.changed,
                          f"{name}: ran a different problem manifest; --include-stale requires the same problem")
                    if selection is None:
                        self.log(f"report: {name} is stale ({detail}) and has no selection, left out")
                        continue
                    self.check_entries(name, selection["entries"])
                    stale_runs[name] = mine
                    stale_methods[name] = detail
                else:
                    runs += mine
                if selection is not None:
                    selections[name] = selection
            except Skipped:
                continue
            except method_errors as exc:
                self.fail(f"report: {name}", f"left out: {exc}")
        results = report_dir / "results"
        self.log(f"report: {len(runs) + sum(map(len, stale_runs.values()))} runs into {results}")
        check_problem(problem)
        rows, update_rows = evaluate_problem_runs(problem, runs, per_run=not include_stale)
        for name, mine in stale_runs.items():
            try:
                stale_rows, stale_updates = evaluate_problem_runs(problem, mine)
            except (*RUN_ERRORS, *OLD_FORMAT_ERRORS) as exc:
                self.fail(f"report: {name}", f"left out: its saved outputs cannot be evaluated: {exc!r}")
                del selections[name], stale_methods[name]
                continue
            self.log(f"report: {name} is stale ({stale_methods[name]}), included for inspection")
            rows += stale_rows
            update_rows += stale_updates
        write_evaluation(results, rows, update_rows)
        entries = mark_invalid([x for s in selections.values() for x in s["entries"]], rows)
        # A normal report saves corrections in each method's selection.json:
        # source() reads that file and its digest for tuned_on experiments.
        # An inspection corrects only its combined selection.
        for name, selection in selections.items():
            corrected = [x for x in entries if x["method_name"] == name]
            if not include_stale and corrected != selection["entries"]:
                write_json(self.method_dir(name) / "selection.json", {**selection, "entries": corrected})
        tuning = self.e.tuning or {}
        combined = {"experiment": self.e.name, "target": tuning.get("target"),
                    "metric": tuning.get("metric"), "methods": entries}
        if include_stale:
            combined.update(include_stale=True, stale_methods=stale_methods)
        write_json(results / "selection.json", combined)
        failures = failure_rows(entries)
        write_csv(results / "failures.csv", FAILURE_COLUMNS, failures)
        self.log(f"report: {len(failures)} failed measurements"
                 + (f" ({results.relative_to(self.work)}/failures.csv)" if failures else ""))
        for f in failures:
            self.log(f"report:   {f['method']} {f['run']}: {f['status']}" + (f": {f['error']}" if f["error"] else ""))
        # The figures are drawn into a new directory that then replaces
        # figures/ as a whole, so that a figure this report does not draw (no
        # method ended ok, a method is left out) does not stay from an earlier
        # one. If drawing fails, what was drawn still replaces figures/.
        figures = report_dir / "figures"
        tmp = report_dir / f".figures.tmp-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        pdfs: list[Path] = []
        try:
            figure_name = f"{self.e.name}_including_stale" if include_stale else self.e.name
            pdfs = self.draw_figures(problem, results, entries, tmp, oracle, figure_name)
        finally:
            replace_dir(tmp, figures)
        for pdf in pdfs:
            self.log(f"report: {figures / pdf.name}")

    def draw_figures(self, problem: Problem, results: Path, entries: list[dict[str, Any]], out: Path,
                     oracle: bool, figure_name: str) -> list[Path]:
        """Draw the figures of the experiment into ``out``; return their PDF paths.

        Static: the QPS and cost figures, when a method ended ok. Dynamic: the
        drift figures (recall and QPS against the progress of the updates) when the problem searches at
        more than one stage and a method ended ok, and the update-time figures.
        ``figure_name`` names the files and titles of the figures.
        """

        pdfs: list[Path] = []
        any_ok = any(x["status"] == "ok" for x in entries)
        if self.e.static:
            if any_ok:
                from .plot import plot_selectivity_qps
                from .plot_costs import plot_costs

                pdfs += plot_selectivity_qps(results / "results.csv", results / "selection.json", out,
                                             figure_name, oracle=oracle)
                pdfs += plot_costs(results / "results.csv", results / "selection.json", out, figure_name)
            return pdfs
        if any_ok and len({op["stage"] for op in problem.search_ops}) > 1:
            from .plot_drift import plot_drift

            # The target of the same tuned_on experiment the selections came from.
            target = self.upstream().e.tuning["target"]
            pdfs += plot_drift(results / "results.csv", results / "selection.json", out, figure_name,
                               operation=problem.manifest["dynamic"]["operation"],
                               base_count=int(problem.dataset["base"]["count"]),
                               batch_sizes=[int(op["count"]) for op in problem.update_ops], target=target)
        from .plot_costs import plot_update_times

        pdfs += plot_update_times(results / "update_times.csv", out, figure_name, skip=set(self.e.skip_update_time))
        return pdfs

    def status(self) -> list[tuple[str, str, str]]:
        """``(method, state, detail)`` of every method; a dynamic method without a starting value is ``skipped``."""

        rows = []
        for name in self.e.methods:
            try:
                state, detail = self.state(name)
            except Skipped as exc:
                state, detail = "skipped", str(exc)
            except RUN_ERRORS as exc:
                state, detail = "error", str(exc)
            rows.append((name, state, detail))
        return rows


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="bfct-bench", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (("generate", "generate the problem into the cache"),
                               ("run", "generate the problem, run the methods and report"),
                               ("report", "evaluate every run again and draw the figures"),
                               ("status", "show the state of every method")):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("experiment", type=Path, help="experiment YAML")
        sub.add_argument("--paths", type=Path, default=DEFAULT_PATHS, help="machine paths (default: %(default)s)")
        if command == "run":
            sub.add_argument("--methods", nargs="+", default=None, help="method names (default: all)")
            sub.add_argument("--rerun", action="store_true",
                             help="move the outputs of the --methods to trash/ and run them again")
            sub.add_argument("--memory-budget", type=float, default=None,
                             help="GB the parallel tuning runs may take together (default: 80%% of MemAvailable)")
        if command in ("run", "report"):
            sub.add_argument("--oracle", action=argparse.BooleanOptionalAction, default=True,
                             help="draw the search-only QPS as Oracle in the QPS figure where it differs")
        if command == "report":
            sub.add_argument("--include-stale", action="store_true",
                             help="include stale methods of the same problem for inspection in reports/include_stale/")
    # Reads only the YAML, so it needs no machine paths.
    sub = commands.add_parser("methods", help="print the method names, one per line")
    sub.add_argument("experiment", type=Path, help="experiment YAML")
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.rerun and not args.methods:
            parser.error("--rerun needs --methods (it discards the outputs of the methods it reruns)")
        if args.memory_budget is not None and args.memory_budget <= 0:
            parser.error("--memory-budget must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        experiment = load_experiment(args.experiment)
        if args.command == "methods":
            print("\n".join(experiment.methods))
            return 0
        paths = load_paths(args.paths)
        budget = getattr(args, "memory_budget", None)
        pipeline = Pipeline(experiment, paths, memory_budget=None if budget is None else int(budget * 1e9))
        if args.command == "generate":
            pipeline.generate()
        elif args.command == "run":
            pipeline.run(args.methods, args.rerun, args.oracle)
        elif args.command == "report":
            pipeline.report(args.oracle, include_stale=args.include_stale)
        else:
            print(f"{experiment.name}: {pipeline.work}")
            for name, state, detail in pipeline.status():
                print(f"  {name:<14} {state:<8} {detail}")
    except (*RUN_ERRORS, ValueError) as exc:
        print(f"bfct-bench: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
