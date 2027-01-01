"""Run script: run one runner on one problem and record how it was run.

Usage:

    python -m bfct_bench.run --runner <executable> --problem <dir> \
        --base <file> --query <file> --config <run.json> --out <output dir> \
        [--index-cache <dir>] [--build-hours <h>] [--update-hours <h>]

The script checks the problem files and the dataset files against their
SHA-256 in ``manifest.json``, runs the runner into a temporary directory next
to ``--out``, writes ``run_info.json`` there and moves the directory into place.
An existing ``--out`` is never overwritten: the run is skipped, so an
interrupted batch of runs can be resumed by running it again.

With ``--index-cache``, the index built by the ``build`` operation is reused
across runs of a runner that can save its index. Only the state right after the
build is cached; updates are always replayed. An entry is
``<root>/<runner>/<key>/``, and its key (``index_cache_key``) covers everything
the saved index depends on. That a change of the code can alter the index is
known only from the runner's revision, which is kept by hand
(``runners/cmake/IndexVersion.cmake``). With a build that is not deterministic,
all runs that share a key share one build.

While the runner runs, the script reads the runner's ``progress.jsonl``. When
the build (including loading a saved index) or one update operation takes
longer than its limit, it stops the runner and writes ``summary.json`` with
status ``timeout``; searches have no limit.

A run that ends ``ok`` is evaluated before it is moved into place: its
``results.csv`` (and, with updates, ``update_times.csv``) goes into the output
directory, and one line per search (checkpoint and search-parameter set) with
its recall and QPS goes to the log. ``run_info.json`` records the run's
outcome: the runner's status, or ``invalid`` when the evaluator found an ID
that is not live or does not satisfy its condition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .evaluate import INVALID, _read_summary, write_run_results
from .problem import (
    DEFAULT_SHA_CACHE,
    UPDATE_OPS,
    FormatError,
    Problem,
    canonical_json,
    check,
    sha256_file,
    write_json,
)

# How often the progress of a running runner is read, in seconds (at most).
POLL_SECONDS = 2.0
# How long a runner may take to exit after SIGTERM before it is killed, in seconds.
KILL_GRACE_SECONDS = 30.0


def cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def source_commit() -> dict[str, Any] | None:
    """The git commit of this project's sources and whether they had local changes."""

    root = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=root.parents[1],
                               capture_output=True, text=True, check=True).stdout.strip() != ""
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"commit": commit, "dirty": dirty}


def runner_index_key(runner: Path, problem_dir: Path, config: Path) -> dict[str, Any]:
    """What ``<runner> --index-key`` reports for this problem and run.json.

    ``{"status": "ok", "index_key": {...}}``, or ``{"status": "unsupported" |
    "failed", "error": ...}`` when the run would end so.
    """

    proc = subprocess.run([str(runner), "--index-key", "--problem", str(problem_dir), "--config", str(config)],
                          capture_output=True, text=True, check=False)
    try:
        reply = json.loads(proc.stdout)
    except json.JSONDecodeError:
        reply = None
    if not isinstance(reply, dict) or "status" not in reply:
        raise RuntimeError(f"{runner} --index-key exited with {proc.returncode}: {proc.stderr.strip()}")
    return reply


def runner_version(runner: Path) -> dict[str, Any]:
    """The runner's ``--version`` object (``runners/common/include/bfct_bench/runner.h``)."""

    return json.loads(subprocess.run([str(runner), "--version"], capture_output=True, text=True, check=True).stdout)


def cache_key(inputs: dict[str, Any]) -> str:
    """The index cache key of its key inputs: the SHA-256 of their canonical JSON."""

    return hashlib.sha256(canonical_json(inputs).encode("ascii")).hexdigest()


def index_cache_key(version: dict[str, Any], config: dict[str, Any], problem: Problem,
                    index_key: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The index cache key and the inputs it is computed from.

    ``index_key`` is the runner's index key (``--index-key``): what the saved
    index depends on besides the build input, such as the resolved build
    parameters or the attribute the index is ordered by. The runner compares
    the same fields when it loads the index, so a cached index always loads.
    ``index_version`` covers the runner's revision, its pinned upstream, compiler,
    flags and code target; ``index_env`` what the runner picks when it runs (the
    BLAS library it loaded, the SIMD level of run-time dispatch).
    """

    inputs = {
        "runner": version["name"],
        "index_version": version["index_version"],
        "index_env": version.get("index_env"),
        "build_params": config.get("build", {}),
        "build_input": problem.ops[0]["input_digest"],
        "index_key": index_key,
    }
    return cache_key(inputs), inputs


class IndexCache:
    """One run's use of the index cache: load an entry, or store a new one.

    An entry is ``<root>/<runner>/<key>/`` holding ``index/`` (written by the
    runner) and ``cache.json``. A new entry is written to a temporary directory
    and moved into place only after the runner reports ``ok``; an existing
    entry is never overwritten.
    """

    def __init__(self, root: Path, version: dict[str, Any], config: dict[str, Any], problem: Problem,
                 index_key: dict[str, Any]) -> None:
        self.key, self.inputs = index_cache_key(version, config, problem, index_key)
        self.entry = root / version["name"] / self.key
        self.tmp = self.entry.parent / f".{self.key}.tmp-{os.getpid()}"
        cache_json = self.entry / "cache.json"
        if cache_json.exists():
            recorded = json.loads(cache_json.read_text(encoding="utf-8"))
            check(recorded.get("key_inputs") == self.inputs,
                  f"{cache_json}: key inputs differ from this run; delete the entry")
            self.state = "hit"
        else:
            self.state = "miss"

    def runner_args(self) -> list[str]:
        if self.state == "hit":
            return ["--index-in", str(self.entry / "index")]
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True)
        return ["--index-out", str(self.tmp / "index")]

    def finish(self, summary: dict[str, Any]) -> None:
        """Store the index written by a successful run; discard it otherwise.

        ``summary`` is the runner's ``summary.json``, or ``{}`` when it wrote none.
        """

        if self.state != "miss":
            return
        if summary.get("status") == "ok" and (self.tmp / "index").is_dir():
            info = {
                "key": self.key,
                "key_inputs": self.inputs,
                "build_time_sec": summary.get("build_time_sec"),
                "index_size_bytes": summary.get("index_size_bytes"),
                "build_peak_rss_bytes": summary.get("build_peak_rss_bytes"),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "host": {"name": platform.node(), "cpu_model": cpu_model(), "cpu_count": os.cpu_count()},
            }
            (self.tmp / "cache.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            try:
                os.replace(self.tmp, self.entry)
                self.state = "stored"
                return
            except OSError:
                pass  # another run stored the same entry first
        shutil.rmtree(self.tmp, ignore_errors=True)

    def record(self) -> dict[str, Any]:
        return {"key": self.key, "entry": str(self.entry.resolve()), "state": self.state}


def timeout_kind(op: str) -> str | None:
    """Which limit applies while the runner is in an operation ``op``: ``build``, ``update`` or none."""

    if op == "build":
        return "build"
    return "update" if op in UPDATE_OPS else None


def current_operation(progress: Path, started: float) -> tuple[str, str, float]:
    """``(op_id, op, start time)`` of the operation the runner is in.

    It is the last complete line of ``progress.jsonl``; before the runner has
    written one, the build, from the start of the process.
    """

    try:
        text = progress.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "build", "build", started
    # The last line may still be being written; only lines ending in a newline count.
    lines = [line for line in text.split("\n")[:-1] if line]
    if not lines:
        return "build", "build", started
    last = json.loads(lines[-1])
    return last["op_id"], last["op"], float(last["started_at"])


def stop(proc: subprocess.Popen) -> None:
    """Stop the runner: SIGTERM, then SIGKILL after ``KILL_GRACE_SECONDS``."""

    proc.terminate()
    try:
        proc.wait(timeout=KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def wait_with_timeouts(proc: subprocess.Popen, progress: Path, timeouts: dict[str, float]) -> str | None:
    """Wait for the runner; stop it when an operation exceeds its limit.

    ``timeouts`` maps ``build`` and ``update`` to a limit in seconds. Returns
    ``None`` when the runner exits by itself, or the reason it was stopped.
    """

    started = time.time()
    poll = min([POLL_SECONDS] + [t / 4 for t in timeouts.values()])
    while True:
        try:
            proc.wait(timeout=poll)
            return None
        except subprocess.TimeoutExpired:
            pass
        op_id, op, since = current_operation(progress, started)
        kind = timeout_kind(op)
        if kind not in timeouts or time.time() - since <= timeouts[kind]:
            continue
        # The runner may have exited by itself after the wait above timed out;
        # then its own summary stands.
        if proc.poll() is not None:
            return None
        stop(proc)
        return f"operation {op_id} ({op}) exceeded the {kind} timeout of {timeouts[kind] / 3600:g} h"


def timeout_summary(version: dict[str, Any], config: dict[str, Any], problem: Problem, error: str) -> dict[str, Any]:
    """The ``summary.json`` the run script writes for a runner it stopped."""

    return {"status": "timeout", "error": error, "runner": version, "config": config,
            "manifest_sha256": problem.manifest_sha256}


def log_results(rows: list[dict[str, Any]], log: Any) -> None:
    """Log one line per search of a run: checkpoint, search parameters, recall and QPS (and invalid IDs, if any)."""

    def fmt(value: float | None, spec: str) -> str:
        return "-" if value is None else format(value, spec)

    for r in rows:
        invalid = f", invalid IDs {r['invalid_ids']}" if r.get("invalid_ids") else ""
        log(f"  {r['checkpoint_id']} {r['search_params']}: recall_tie {fmt(r['recall_tie'], '.4f')}, "
            f"recall {fmt(r['recall'], '.4f')}, qps {fmt(r['qps'], '.1f')}{invalid}")
    if rows and rows[0]["status"] != "ok":
        log(f"  {rows[0]['status']}: {rows[0]['error']}")


def outcome(summary: dict[str, Any], rows: list[dict[str, Any]] | None) -> dict[str, Any]:
    """The outcome of a run (``run_info.json``): its status and error as a comparison result.

    That is the runner's, except that a run whose runner ended ``ok`` but whose
    evaluated ``rows`` are ``invalid`` gets that status and the evaluator's error.
    """

    bad = next((r for r in rows or [] if r["status"] == INVALID), None)
    if bad is not None:
        return {"status": INVALID, "error": bad["error"]}
    return {"status": summary["status"], "error": summary.get("error")}


def run(
    runner: Path,
    problem_dir: Path,
    base: Path,
    query: Path,
    config: Path,
    out: Path,
    *,
    sha_cache: Path | None = DEFAULT_SHA_CACHE,
    index_cache: Path | None = None,
    timeouts: dict[str, float] | None = None,
    log: Any = print,
) -> dict[str, Any]:
    """Run the runner and return its ``summary.json`` with the run's outcome as its status and error.

    The status is the runner's, or ``invalid`` when the run ended ``ok`` but
    returned an ID that is not live or does not satisfy its condition
    (``outcome``); every caller gets the same status from here. An existing
    ``out`` is not run again: its recorded outcome is returned.

    ``index_cache`` is the root of the index cache; it is used only when the
    runner reports ``capabilities.save_index`` and its ``--index-key`` reports
    ``ok`` (otherwise the run builds its index, and ends as the runner says).
    ``timeouts`` maps ``build`` and ``update`` to a limit in seconds (a missing
    key: no limit). The status of a stopped run is ``timeout``.
    """

    if out.exists():
        log(f"run: {out} exists, skipped")
        summary = _read_summary(Problem(problem_dir), out)
        recorded = json.loads((out / "run_info.json").read_text(encoding="utf-8")).get("outcome")
        check(recorded is not None, f"{out}: made by an older run script without an outcome; delete it")
        return {**summary, **recorded}
    problem = Problem(problem_dir)
    problem.verify_files()
    datasets = {}
    for role, path in (("base", base), ("query", query)):
        digest = problem.verify_dataset(role, path, sha_cache)
        datasets[role] = {"path": str(path.resolve()), "sha256": digest}

    version = runner_version(runner)
    run_config = json.loads(config.read_text(encoding="utf-8"))
    cache = None
    if index_cache is not None and version["capabilities"].get("save_index"):
        reply = runner_index_key(runner, problem_dir, config)
        if reply["status"] == "ok":
            cache = IndexCache(index_cache, version, run_config, problem, reply["index_key"])
        else:
            log(f"run: index cache not used ({reply['status']}: {reply.get('error')})")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    command = [str(runner), "--problem", str(problem_dir), "--base", str(base), "--query", str(query),
               "--config", str(config), "--out", str(tmp)]
    if cache is not None:
        command += cache.runner_args()
    log_path = out.parent / f".{out.name}.log-{os.getpid()}"
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as runner_log:
        proc = subprocess.Popen(command, stdout=runner_log, stderr=subprocess.STDOUT)
        try:
            stopped = wait_with_timeouts(proc, tmp / "progress.jsonl", timeouts or {})
        except BaseException:
            # An error while waiting (an unreadable progress line, Ctrl-C):
            # do not leave the runner running on its own.
            if proc.poll() is None:
                stop(proc)
            raise
    wall = time.perf_counter() - t0
    if stopped is not None:
        # Keep the partial outputs for inspection, but not the index. A runner
        # stopped before it made its output directory leaves none.
        tmp.mkdir(parents=True, exist_ok=True)
        write_json(tmp / "summary.json", timeout_summary(version, run_config, problem, stopped))
    if not (tmp / "summary.json").exists():
        # The runner died before it could report. Discard its partial outputs
        # and any index it saved, but keep its log for inspection.
        shutil.rmtree(tmp, ignore_errors=True)
        if cache is not None:
            cache.finish({})
        raise RuntimeError(f"runner exited with {proc.returncode} without summary.json; see {log_path}")
    summary = json.loads((tmp / "summary.json").read_text(encoding="utf-8"))
    shutil.move(str(log_path), tmp / "runner.log")
    if cache is not None:
        cache.finish(summary if stopped is None else {})
    # Evaluate before the move, so that a run at ``out`` always has its
    # outcome. If the evaluation fails, the outputs stay in ``tmp`` for
    # inspection and the run is not in place, so it runs again next time.
    rows = None
    if summary["status"] == "ok":
        try:
            rows = write_run_results(problem, tmp)
        except Exception as exc:
            raise RuntimeError(f"evaluation of the run failed (outputs in {tmp}): {exc}") from exc
    result = outcome(summary, rows)
    info = {
        "runner": {"path": str(runner.resolve()), "sha256": sha256_file(runner), "version": version},
        "problem": {"path": str(problem_dir.resolve()), "name": problem.name,
                    "manifest_sha256": problem.manifest_sha256},
        "dataset": datasets,
        "config": run_config,
        "command": [str(out) if arg == str(tmp) else arg for arg in command],
        "index_cache": None if cache is None else cache.record(),
        "exit_code": proc.returncode,
        "timeouts": timeouts or {},
        "started_at": started.isoformat(),
        "wall_seconds": wall,
        "host": {"name": platform.node(), "cpu_model": cpu_model(), "cpu_count": os.cpu_count()},
        "source": source_commit(),
        "outcome": result,
    }
    (tmp / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    cached = f", index cache {cache.state}" if cache is not None else ""
    log(f"run: {out}: {result['status']}{cached}" + (f" ({result['error']})" if result["error"] else ""))
    if summary.get("build_host_match") is False:
        log(f"run: {out}: the index was built on another machine ({summary.get('build_host')}); "
            "build_time_sec is null")
    if rows is not None:
        log_results(rows, log)
    return {**summary, **result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one runner on one problem.")
    parser.add_argument("--runner", type=Path, required=True, help="runner executable")
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="run.json")
    parser.add_argument("--out", type=Path, required=True, help="output directory (must not exist)")
    parser.add_argument("--sha-cache", type=Path, default=DEFAULT_SHA_CACHE,
                        help=f"file that remembers dataset SHA-256 (default: {DEFAULT_SHA_CACHE})")
    parser.add_argument("--index-cache", type=Path, default=None,
                        help="root directory of the index cache (default: no cache)")
    parser.add_argument("--build-hours", type=float, default=None, help="limit of the build (default: none)")
    parser.add_argument("--update-hours", type=float, default=None,
                        help="limit of one update operation (default: none)")
    args = parser.parse_args(argv)
    timeouts = {kind: hours * 3600 for kind, hours in (("build", args.build_hours), ("update", args.update_hours))
                if hours is not None}
    try:
        result = run(args.runner, args.problem, args.base, args.query, args.config, args.out,
                     sha_cache=args.sha_cache, index_cache=args.index_cache, timeouts=timeouts)
    except (FormatError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"run: {exc}", file=sys.stderr)
        return 1
    # An invalid run is a failed measurement, like a failed or stopped one.
    return 0 if result["status"] in ("ok", "unsupported") else 1


if __name__ == "__main__":
    sys.exit(main())
