"""List the methods of finished experiments that did not end ``ok``; exit with 1 if there are any.

``bfct-bench run`` ends with exit code 0 when a runner reports an error (status
``failed``), is stopped by a timeout or returns invalid results: the status is a
result, recorded in ``results/failures.csv`` (docs/benchmark.md), and the method
counts as done, so a plain ``run`` does not try it again. (A runner killed by a
signal leaves no status: that run fails, and the next one resumes it.) smoke.sh and run_all.sh call this script
to report such methods, with the commands that run them again.

A method that exceeds a time limit is a valid result of a measurement: with
``--allow-timeout`` (run_all.sh) it is still listed, but does not change the exit
code. smoke.sh does not pass it, since nothing on SIFT10K comes near the limits.

An experiment without a ``failures.csv`` is passed over: it was not run, or its
``bfct-bench run`` failed before the report and ended with another exit code.

Usage (from the repository root):

    uv run python reproduce/check_results.py --paths paths.yaml experiments/sift1m_static_range.yaml
    uv run python reproduce/check_results.py --paths paths.yaml studies/leaf_scan/*.yaml
"""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import sys
from pathlib import Path

from bfct_bench.config import load_paths

BENCH_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_DIR / "studies"))

from study_paths import study_work


def study_of(experiment: Path) -> str | None:
    """The study an experiment YAML belongs to (``studies/<study>/<name>.yaml``), or None."""

    parent = experiment.resolve().parent
    return parent.name if parent.parent.name == "studies" else None


def failures(experiment: Path, work: Path, allow_unsupported: list[str]) -> list[dict[str, str]]:
    """The rows of the experiment's ``failures.csv``, without the expected ``unsupported`` ones."""

    study = study_of(experiment)
    file = (work if study is None else study_work(work, study)) / experiment.stem / "results/failures.csv"
    if not file.exists():
        return []
    with file.open(encoding="utf-8", newline="") as f:
        return [row for row in csv.DictReader(f)
                if not (row["status"] == "unsupported" and row["method"] in allow_unsupported)]


def rerun_command(experiment: Path, paths: Path, methods: list[str]) -> str:
    """The command that runs ``methods`` of the experiment again."""

    study = study_of(experiment)
    if study is None:
        command = [str(BENCH_DIR / ".venv/bin/bfct-bench"), "run", str(experiment), "--paths", str(paths)]
        return shlex.join([*command, "--methods", *methods, "--rerun"])
    # Through run.sh, which also sets the study's work directory and runners and draws its figures again.
    run = experiment.resolve().parent / "run.sh"
    skip = "SKIP_YOUTUBE=1 " if os.environ.get("SKIP_YOUTUBE", "0") != "0" else ""
    return f"{skip}PATHS={shlex.quote(str(paths))} " + shlex.join([str(run), "--methods", *methods, "--rerun"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("experiments", type=Path, nargs="+", help="experiment YAMLs, of experiments/ or of a study")
    parser.add_argument("--paths", type=Path, required=True, help="the machine's paths.yaml")
    parser.add_argument("--allow-unsupported", action="append", default=[], metavar="METHOD",
                        help="a method whose status unsupported is expected (repeatable)")
    parser.add_argument("--allow-timeout", action="store_true",
                        help="list the measurements that exceeded a time limit, but accept them as results")
    args = parser.parse_args(argv)
    paths = args.paths.resolve()
    work = load_paths(paths).work
    found: list[str] = []
    timeouts: list[str] = []  # accepted as results (--allow-timeout)
    # The failed methods by what runs them again: the experiment, or the study, whose experiments share a run.sh.
    again: dict[Path | str, tuple[Path, list[str]]] = {}
    for experiment in args.experiments:
        for row in failures(experiment, work, args.allow_unsupported):
            error = f": {row['error']}" if row["error"] else ""
            line = f"{experiment.stem}: {row['method']} ({row['run']}): {row['status']}{error}"
            if args.allow_timeout and row["status"] == "timeout":
                timeouts.append(line)
                continue
            found.append(line)
            _, methods = again.setdefault(study_of(experiment) or experiment, (experiment, []))
            if row["method"] not in methods:
                methods.append(row["method"])
    if timeouts:
        print("Exceeded a time limit (recorded as results, left out of the figures):", *timeouts,
              sep="\n  ", file=sys.stderr)
    if not found:
        return 0
    print("Methods that did not end ok:", *found, sep="\n  ", file=sys.stderr)
    print("They count as done. After fixing the cause, run them again with:",
          *(rerun_command(experiment, paths, methods) for experiment, methods in again.values()),
          sep="\n  ", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
