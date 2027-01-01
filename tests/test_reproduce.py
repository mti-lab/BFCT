"""Tests of the scripts of reproduce/ with a fake bfct-bench and fake studies: what they run, skip and report."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1]
REPRODUCE = BENCH_DIR / "reproduce"
STUDIES = ("stopping_rule", "leaf_scan", "ip_design", "hnsw_l2_ip")
SETTINGS = ("BENCH_DIR", "PATHS", "WORK_DIR", "OUT_DIR", "OUT", "BUILD_ROOT", "DATASETS", "CHECK_STALE", "SKIP_YOUTUBE")


def executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def run(script: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    clean = {k: v for k, v in os.environ.items() if k not in SETTINGS}
    return subprocess.run([script, *args], check=False, capture_output=True, text=True, env={**clean, **env}, timeout=60)


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    """A repository root whose runs are only recorded, in ``events``; FAIL names those that fail."""

    root = tmp_path / "bench"
    record = 'echo "{what}" >> "$EVENTS"; case " ${{FAIL:-}} " in *" {what} "*) exit 1;; esac\n'
    executable(root / ".venv/bin/bfct-bench", '#!/bin/bash\nname="$(basename "$2" .yaml)"\n' + record.format(what="$name"))
    executable(root / ".venv/bin/python", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    shutil.copytree(BENCH_DIR / "experiments", root / "experiments")
    for study in STUDIES:
        executable(root / "studies" / study / "run.sh",
                   '#!/bin/bash\n[[ -z "${OUT:-}${DATASETS:-}" ]] || exit 9\n' + record.format(what=study))
    data = tmp_path / "data"
    data.mkdir()
    lines = ["cache: cache", "work: work", "runners: build", "datasets:"]
    for name in ("sift1m", "sift10m", "youtube_rgb1m", "arxiv2m"):
        (data / name).touch()
        lines.append(f"  {name}: {{base: ../data/{name}, query: ../data/{name}}}")
    (root / "paths.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def run_all(bench: Path, **env: str) -> tuple[subprocess.CompletedProcess, list[str]]:
    events = bench / "events"
    events.unlink(missing_ok=True)
    result = run(REPRODUCE / "run_all.sh", BENCH_DIR=str(bench), EVENTS=str(events), **env)
    return result, events.read_text().splitlines() if events.exists() else []


def test_run_all_runs_the_experiments_then_the_studies(bench: Path) -> None:
    # OUT and DATASETS are settings of single studies: the caller's are not passed on.
    result, events = run_all(bench, OUT="x", DATASETS="y")
    assert result.returncode == 0, result.stderr
    assert len(events) == 17 and events[0] == "sift1m_static_range" and events[13:] == list(STUDIES)
    static = {p.stem for p in (BENCH_DIR / "experiments").glob("*.yaml") if not p.stem.startswith("sift10k")}
    assert set(events[:13]) == static


def test_run_all_goes_on_after_failures(bench: Path) -> None:
    result, events = run_all(bench, FAIL="sift10m_static_range leaf_scan")
    assert result.returncode == 1
    assert len(events) == 17
    assert "Failed: run_experiments.sh studies/leaf_scan" in result.stderr


def write_failures(work: Path, *rows: str) -> None:
    (work / "results").mkdir(parents=True, exist_ok=True)
    (work / "results/failures.csv").write_text("\n".join(["method,run,status,error", *rows]) + "\n", encoding="utf-8")


def test_run_all_reports_methods_that_did_not_end_ok(bench: Path) -> None:
    """``bfct-bench run`` exits with 0 for a runner that reported an error: only failures.csv tells."""

    for study in ("leaf_scan", "ip_design"):
        for yaml in (BENCH_DIR / "studies" / study).glob("*.yaml"):
            shutil.copy(yaml, bench / "studies" / study)
    work = bench / "work"
    write_failures(work / "sift1m_static_range")
    write_failures(work / "sift10k_drift_attr", "iRangeGraph,execution_single,unsupported,")  # of smoke.sh
    result, _ = run_all(bench)
    assert result.returncode == 0, result.stderr

    write_failures(work / "sift10m_static_range", "EMA,tuning,failed,killed", "ACORN,production,invalid,")
    write_failures(work / "ablation/leaf_scan/sift1m_leaf_scan", "sq8,tuning,failed,")
    write_failures(work / "ablation/leaf_scan/youtube_rgb1m_leaf_scan", "rotation,tuning,invalid,")
    result, events = run_all(bench)
    assert result.returncode == 1 and len(events) == 17
    assert "Every experiment" not in result.stdout
    assert "sift10m_static_range: EMA (tuning): failed: killed" in result.stderr
    assert "sift10m_static_range.yaml --paths" in result.stderr and "--methods EMA ACORN --rerun" in result.stderr
    assert "leaf_scan/run.sh --methods sq8 rotation --rerun" in result.stderr
    # The results of YouTube-RGB are not of this run.
    result, _ = run_all(bench, SKIP_YOUTUBE="1")
    assert result.returncode == 1
    assert "  SKIP_YOUTUBE=1 PATHS=" in result.stderr
    assert "leaf_scan/run.sh --methods sq8 --rerun" in result.stderr and "youtube" not in result.stderr


def test_run_all_accepts_timeouts_as_results(bench: Path) -> None:
    static = bench / "work/sift10m_static_range"
    write_failures(static, "DIGRA,tuning,timeout,build limit")
    result, events = run_all(bench)
    assert result.returncode == 0 and len(events) == 17
    assert "Every experiment" in result.stdout
    assert "sift10m_static_range: DIGRA (tuning): timeout: build limit" in result.stderr
    assert "did not end ok" not in result.stderr and "--rerun" not in result.stderr
    # Next to a failure, the timeout is still listed but not proposed for another run.
    write_failures(static, "DIGRA,tuning,timeout,build limit", "EMA,tuning,failed,killed")
    result, _ = run_all(bench)
    assert result.returncode == 1
    assert "DIGRA (tuning): timeout" in result.stderr and "--methods EMA --rerun" in result.stderr


@pytest.mark.parametrize("experiment, row, stops", [
    ("sift10k_static_range", "ACORN,tuning,failed,out of memory", True),
    ("sift10k_static_range", "ACORN,tuning,timeout,", True),
    ("sift10k_static_range", "iRangeGraph,tuning,unsupported,", True),
    ("sift10k_drift_attr", "ACORN,execution_batch,unsupported,", True),
    ("sift10k_drift_attr", "iRangeGraph,execution_batch,failed,", True),
    ("sift10k_drift_attr", "iRangeGraph,execution_batch,unsupported,", False),
    ("sift10k_drift_attr", "DIGRA,execution_batch,unsupported,", False),
    ("sift10k_drift_vector_insert", "DIGRA,execution_batch,unsupported,", True),
])
def test_smoke_stops_at_a_method_that_did_not_end_ok(bench: Path, experiment: str, row: str, stops: bool) -> None:
    write_failures(bench / "work" / experiment, row)
    events = bench / "events"
    # The fake runs write no results, so the script stops at the figures at the latest.
    result = run(REPRODUCE / "smoke.sh", BENCH_DIR=str(bench), EVENTS=str(events))
    assert result.returncode != 0 and "passed" not in result.stdout
    assert ("did not end ok" in result.stderr) == stops
    assert (events.read_text().splitlines()[-1] == experiment) == stops


def test_run_all_without_youtube(bench: Path) -> None:
    (bench.parent / "data/youtube_rgb1m").unlink()
    result, events = run_all(bench)
    assert result.returncode == 1 and events == []
    assert "youtube_rgb1m" in result.stderr and "SKIP_YOUTUBE=1" in result.stderr
    result, events = run_all(bench, SKIP_YOUTUBE="1")
    assert result.returncode == 0, result.stderr
    assert len(events) == 12 and not any("youtube" in e for e in events)
    assert events[9:] == ["stopping_rule", "leaf_scan", "ip_design"]


@pytest.mark.parametrize("study", ["leaf_scan", "ip_design"])
@pytest.mark.parametrize("skip", ["0", "1"])
def test_studies_leave_out_youtube(study: str, skip: str, tmp_path: Path) -> None:
    """With SKIP_YOUTUBE=1, plot.py gets the experiments of the other datasets only."""

    # A fake uv that prints the arguments of plot.py; the other helpers of run.sh print nothing it needs.
    executable(tmp_path / "bin/uv", '#!/bin/bash\n'
               'case "$*" in *plot.py*) echo "$*";; *"ip_trees.py names"*) printf "l2\\nspherical\\ncapped\\n";; esac\n')
    (tmp_path / "paths.yaml").touch()
    result = run(BENCH_DIR / "studies" / study / "run.sh", "--plot-only", PATHS=str(tmp_path / "paths.yaml"),
                 SKIP_YOUTUBE=skip, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    assert result.returncode == 0, result.stderr
    yamls = [Path(a).stem for a in result.stdout.split() if a.endswith(".yaml") and "studies" in a]
    youtube = [y for y in yamls if y.startswith("youtube_rgb1m")]
    if skip == "0":
        assert youtube
    else:
        assert not youtube and yamls == {
            "leaf_scan": ["sift1m_leaf_scan"],
            "ip_design": [f"arxiv2m_ip_design_{t}" for t in ("l2", "spherical", "capped", "l2_metric")]}[study]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """The inputs that plot_all.sh --dry-run checks, on every dataset but YouTube-RGB."""

    work = tmp_path / "work"

    def add(path: str, text: str = "") -> None:
        (work / path).parent.mkdir(parents=True, exist_ok=True)
        (work / path).write_text(text, encoding="utf-8")

    for name in ("sift1m_static_range", "sift10m_static_range", "arxiv2m_ip_static_range",
                 "sift1m_static_multipredicate", "sift10m_static_multipredicate", "arxiv2m_ip_static_multipredicate"):
        add(f"{name}/results/results.csv")
        add(f"{name}/results/selection.json", '{"target": 0.95}')
    for drift in ("attr", "vector_insert", "vector_delete"):
        add(f"sift1m_drift_{drift}/figures/sift1m_drift_{drift}_drift_points.csv")
        add(f"sift1m_drift_{drift}/results/update_times.csv")
    for study, names in {"stopping_rule": ["sift1m_stopping_rule", "sift10m_stopping_rule"],
                         "ip_design": [f"arxiv2m_ip_design_{t}" for t in ("l2", "spherical", "capped", "l2_metric")],
                         }.items():
        add(f"ablation/{study}/paper/{study}_points.csv")
        for name in names:
            add(f"ablation/{study}/{name}/results/selection.json", '{"target": 0.95}')
    return work


def test_plot_all_without_youtube(workspace: Path, bench: Path) -> None:
    env = {"BENCH_DIR": str(bench), "WORK_DIR": str(workspace), "CHECK_STALE": "0"}
    result = run(REPRODUCE / "plot_all.sh", "--dry-run", **env)
    assert result.returncode == 1 and "youtube_rgb1m" in result.stderr
    result = run(REPRODUCE / "plot_all.sh", "--dry-run", SKIP_YOUTUBE="1", **env)
    assert result.returncode == 0, result.stderr
    assert "youtube_rgb" not in result.stdout and "YouTube" not in result.stdout
    names = [line.split("--name ")[1].split()[0] for line in result.stdout.splitlines()]
    assert names == ["static_range", "static_multipredicate", "static_range", "drift_attr", "drift_vector_insert",
                     "drift_vector_delete", "drift_sel_1pct", "drift_update_time",
                     "ablation_stopping_rule", "ablation_ip_design"]


def test_plot_ablation_refuses_leaf_scan_without_youtube(workspace: Path, bench: Path) -> None:
    result = run(REPRODUCE / "plot_ablation_figures.sh", "--dry-run", "leaf_scan", SKIP_YOUTUBE="1",
                 BENCH_DIR=str(bench), WORK_DIR=str(workspace))
    assert result.returncode == 2 and "YouTube-RGB only" in result.stderr


@pytest.mark.parametrize("script", ["smoke.sh", "run_all.sh", "plot_all.sh", "run_experiments.sh",
                                    "plot_figures.sh", "plot_ablation_figures.sh"])
def test_help_and_unknown_arguments(script: str) -> None:
    result = run(REPRODUCE / script, "--help")
    assert result.returncode == 0 and "Environment: BENCH_DIR, PATHS" in result.stdout
    assert run(REPRODUCE / script, "--nope").returncode == 2
