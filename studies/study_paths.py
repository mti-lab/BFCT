"""Write the paths.yaml of a study: the machine's paths.yaml with its work directory moved to <work>/ablation/<study>.

A study runs its experiments with this copy (studies/README.md), so that its
experiment directories and figures are kept apart from those of experiments/:

    <work>/ablation/<study>/
      paths.yaml      this copy (the default --out)
      <experiment>/   the pipeline's outputs of each experiment of the study
      paper/          the figures of the study's plot.py

The cache and the datasets stay those of the machine's paths.yaml, so the
problems and indexes are shared with every other experiment. Every path is
made absolute, so the copy can live anywhere.

Usage (the run.sh of each study calls it, from the repository root):
  uv run python studies/study_paths.py <study> --paths <paths.yaml> [--runners <dir>] [--out <file>]
      writes the copy and prints its path; --runners replaces the runner build
      directory (the tree builds of ip_design)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

from bfct_bench.config import METHOD_NAME_RE, load_paths
from bfct_bench.problem import FormatError

# The directory under the machine's <work> that holds every study.
STUDIES_SUBDIR = "ablation"


def study_work(work: Path, study: str) -> Path:
    """The work directory of ``study`` under the machine's work directory ``work``."""

    if not METHOD_NAME_RE.match(study):
        raise ValueError(f"the study name {study!r} is not a directory name")
    return work / STUDIES_SUBDIR / study


def study_paths(base: Path, study: str, runners: Path | None = None) -> dict[str, Any]:
    """``base`` (a paths.yaml) with its work moved to ``<work>/ablation/<study>``, its runners replaced by
    ``runners`` when given, and every path absolute."""

    # load_paths checks the file and resolves every path against its directory.
    paths = load_paths(base)
    return {
        "cache": str(paths.cache),
        "work": str(study_work(paths.work, study)),
        "runners": str(runners.resolve() if runners is not None else paths.runners),
        "datasets": {name: {role: str(path) for role, path in files.items()}
                     for name, files in paths.datasets.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", help="the study's directory name under studies/, e.g. stopping_rule")
    parser.add_argument("--paths", type=Path, required=True, help="the machine's paths.yaml")
    parser.add_argument("--runners", type=Path, help="runner build directory (default: that of --paths)")
    parser.add_argument("--out", type=Path, help="output file (default: <study work>/paths.yaml)")
    args = parser.parse_args(argv)
    try:
        out_paths = study_paths(args.paths, args.study, args.runners)
    except (OSError, ValueError, FormatError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = args.out or Path(out_paths["work"]) / "paths.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# paths.yaml of the study {args.study}, written by studies/study_paths.py"
              f" from {args.paths.resolve()}.\n")
    out.write_text(header + yaml.safe_dump(out_paths, sort_keys=False), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
