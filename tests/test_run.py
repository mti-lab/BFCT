"""Tests of the run script with a fake runner."""

from __future__ import annotations

import csv
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from bfct_bench.problem import Problem
from bfct_bench.run import index_cache_key, run, wait_with_timeouts
from synthetic import make_problem

# A runner that can save an index, writes part of its outputs and dies before
# writing summary.json.
CRASHING_RUNNER = f"""#!{sys.executable}
import json, os, sys
args = sys.argv[1:]
if args == ["--version"]:
    print(json.dumps({{"name": "crash", "version": "0", "index_version": "0",
                      "capabilities": {{"save_index": True}}}}))
    sys.exit(0)
if args[0] == "--index-key":
    print(json.dumps({{"status": os.environ.get("INDEX_KEY_STATUS", "ok"), "index_key": {{}}, "error": "e"}}))
    sys.exit(0)
opts = dict(zip(args[::2], args[1::2]))
os.makedirs(os.path.join(opts["--out"], "search"))
os.makedirs(opts["--index-out"])
open(os.path.join(opts["--index-out"], "index.bin"), "w").close()
print("crashing")
sys.exit(3)
"""


def test_crashed_runner_leaves_only_its_log(tmp_path):
    syn = make_problem(tmp_path / "e")
    runner = tmp_path / "crash_runner"
    runner.write_text(CRASHING_RUNNER)
    runner.chmod(0o755)
    config = tmp_path / "run.json"
    config.write_text('{"name": "crash", "search": [{}]}')
    cache = tmp_path / "cache"
    runs = tmp_path / "runs"
    with pytest.raises(RuntimeError, match="without summary.json"):
        run(runner, syn.root, syn.base_path, syn.query_path, config, runs / "a",
            sha_cache=None, index_cache=cache, log=lambda *_: None)
    assert not (runs / "a").exists()
    left = [p.name for p in runs.iterdir()]
    assert len(left) == 1 and left[0].startswith(".a.log-")
    assert "crashing" in Path(runs / left[0]).read_text()
    assert not list((cache / "crash").iterdir())


# A runner that writes its pid and a progress line that is not JSON, then sleeps.
HANGING_RUNNER = f"""#!{sys.executable}
import json, os, sys, time
args = sys.argv[1:]
if args == ["--version"]:
    print(json.dumps({{"name": "hang", "version": "0", "index_version": "0", "capabilities": {{}}}}))
    sys.exit(0)
opts = dict(zip(args[::2], args[1::2]))
os.makedirs(opts["--out"])
open(os.path.join(os.path.dirname(sys.argv[0]), "pid"), "w").write(str(os.getpid()))
open(os.path.join(opts["--out"], "progress.jsonl"), "w").write("not json\\n")
time.sleep(60)
"""


def test_runner_is_stopped_when_waiting_fails(tmp_path):
    # An error while waiting for the runner does not leave it running.
    syn = make_problem(tmp_path / "e")
    runner = tmp_path / "hang_runner"
    runner.write_text(HANGING_RUNNER)
    runner.chmod(0o755)
    config = tmp_path / "run.json"
    config.write_text('{"name": "hang", "search": [{}]}')
    with pytest.raises(json.JSONDecodeError):
        run(runner, syn.root, syn.base_path, syn.query_path, config, tmp_path / "runs/a",
            sha_cache=None, timeouts={"build": 0.4}, log=lambda *_: None)
    pid = int((tmp_path / "pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


class ExitedRunner:
    """A runner that exited by itself just after a wait timed out."""

    returncode = 0

    def wait(self, timeout=None):
        raise subprocess.TimeoutExpired("runner", timeout)

    def poll(self):
        return 0

    def terminate(self):
        raise AssertionError("an exited runner is not stopped")


def test_a_runner_that_exited_is_not_stopped(tmp_path):
    # The build line is over the limit, but the runner has exited: its own summary stands.
    progress = tmp_path / "progress.jsonl"
    progress.write_text(json.dumps({"op_id": "build", "op": "build", "started_at": time.time() - 100}) + "\n")
    assert wait_with_timeouts(ExitedRunner(), progress, {"build": 1.0}) is None


def test_cache_key_holds_the_runner_index_key(tmp_path):
    # The runner's index key (--index-key) separates indexes that the build
    # input and build parameters alone do not, such as one ordered by another
    # attribute; the predicates themselves are not part of the key.
    syn = make_problem(tmp_path / "e")
    version = {"name": "r", "index_version": "0"}
    config = {"build": {}}
    exp = Problem(syn.root)
    key, inputs = index_cache_key(version, config, exp, {"index_params": {"attribute": "price"}})
    assert inputs["index_key"] == {"index_params": {"attribute": "price"}}
    other_key, _ = index_cache_key(version, config, exp, {"index_params": {"attribute": "score"}})
    assert other_key != key
    manifest = json.loads((syn.root / "manifest.json").read_text())
    manifest["predicates"] = {"A": {"attribute": "score", "kind": "range"}}
    manifest["expression"] = "A"
    (syn.root / "manifest.json").write_text(json.dumps(manifest))
    assert index_cache_key(version, config, Problem(syn.root), {"index_params": {"attribute": "price"}})[0] == key


def test_cache_key_holds_the_build_identity(tmp_path):
    # index_version stands for the revision, pinned upstream, compiler, flags and
    # code target (runners/cmake/IndexVersion.cmake); index_env for what the runner picks
    # when it runs: the BLAS library and the SIMD level of run-time dispatch.
    exp = Problem(make_problem(tmp_path / "e").root)
    blas = {"library": "/usr/lib/libopenblas.so", "config": "OpenBLAS 0.3.26", "core": "Haswell"}
    version = {"name": "r", "index_version": "0", "index_env": {"blas": blas, "simd_level": "AVX2"}}
    key, inputs = index_cache_key(version, {"build": {}}, exp, {})
    assert inputs["index_env"] == version["index_env"]
    changes = [{"index_version": "1"},
               {"index_env": {"blas": {**blas, "library": "/usr/lib/libblas.so"}, "simd_level": "AVX2"}},
               {"index_env": {"blas": {**blas, "core": "SkylakeX"}, "simd_level": "AVX2"}},
               {"index_env": {"blas": blas, "simd_level": "AVX512"}},
               {"index_env": {"blas": None, "simd_level": "AVX2"}}]
    keys = {index_cache_key({**version, **c}, {"build": {}}, exp, {})[0] for c in changes}
    assert len(keys) == len(changes) and key not in keys


def build_identity(tmp_path: Path, name: str, flags: str, build_type: str = "Release") -> str:
    """The lines bfct_bench_build_identity gives for ``flags``, from a CMake project configured in ``tmp_path``."""

    src = tmp_path / name
    src.mkdir()
    module = Path(__file__).resolve().parents[1] / "runners/cmake/BuildIdentity.cmake"
    (src / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.18)
project(identity LANGUAGES CXX)
include("{module}")
bfct_bench_build_identity(id "${{FLAGS}}")
file(WRITE "${{CMAKE_BINARY_DIR}}/identity.txt" "${{id}}")
""")
    subprocess.run(["cmake", "-S", str(src), "-B", str(src / "build"), f"-DFLAGS={flags}",
                    f"-DCMAKE_BUILD_TYPE={build_type}"], check=True, capture_output=True)
    return (src / "build/identity.txt").read_text()


@pytest.mark.skipif(shutil.which("cmake") is None, reason="needs cmake and a C++ compiler")
def test_build_identity_follows_the_compiler_flags_and_target(tmp_path):
    base = build_identity(tmp_path, "base", "-O3")
    build, target = base.splitlines()
    # The compiler (id and version), the build type and the flags as written.
    assert re.fullmatch(r"build \w+ \d+\.\d+\S* Release -O3", build), build
    assert re.fullmatch(r"target [0-9a-f]{64}", target), target
    assert build_identity(tmp_path, "again", "-O3") == base
    # Other flags, another build type, and a code target the flags only imply
    # (-march=native names no instruction set) each change the identity.
    assert build_identity(tmp_path, "o2", "-O2") != base
    assert build_identity(tmp_path, "debug", "-O3", "Debug") != base
    # Some compilers enable AVX2 by default; compare explicit targets so that
    # the macro sets differ regardless of the compiler's default target.
    no_avx2 = build_identity(tmp_path, "no_avx2", "-O3 -mno-avx2")
    avx2 = build_identity(tmp_path, "avx2", "-O3 -mavx2")
    assert avx2.splitlines()[1] != no_avx2.splitlines()[1]


def test_no_cache_when_the_index_key_is_not_ok(tmp_path, monkeypatch):
    # A run the runner would not complete builds its index and leaves no entry.
    syn = make_problem(tmp_path / "e")
    runner = tmp_path / "crash_runner"
    runner.write_text(CRASHING_RUNNER)
    runner.chmod(0o755)
    config = tmp_path / "run.json"
    config.write_text('{"name": "crash", "search": [{}]}')
    monkeypatch.setenv("INDEX_KEY_STATUS", "unsupported")
    messages = []
    with pytest.raises(RuntimeError, match="without summary.json"):
        run(runner, syn.root, syn.base_path, syn.query_path, config, tmp_path / "runs/a",
            sha_cache=None, index_cache=tmp_path / "cache", log=messages.append)
    assert any("index cache not used (unsupported" in m for m in messages)
    assert not (tmp_path / "cache").exists()


def test_runner_reports_progress_and_the_run_is_evaluated(tmp_path, exact_runner):
    syn = make_problem(tmp_path / "e")
    problem = Problem(syn.root)
    config = tmp_path / "run.json"
    config.write_text('{"name": "exact", "search": [{}]}')
    messages = []
    status = run(exact_runner, syn.root, syn.base_path, syn.query_path, config, tmp_path / "runs/a",
                 sha_cache=None, timeouts={"build": 3600, "update": 3600}, log=messages.append)
    assert status["status"] == "ok"
    # One progress line per operation, in order, as each starts.
    lines = [json.loads(line) for line in (tmp_path / "runs/a/progress.jsonl").read_text().splitlines()]
    assert [x["op_id"] for x in lines] == [op["op_id"] for op in problem.ops]
    assert all(a["started_at"] <= b["started_at"] for a, b in itertools.pairwise(lines))
    # The run's results.csv and one log line per search.
    with (tmp_path / "runs/a/results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["checkpoint_id"] for r in rows] == [op["checkpoint"] for op in problem.search_ops]
    assert all(float(r["recall_tie"]) == 1.0 for r in rows)
    assert sum("recall_tie 1.0000" in m for m in messages) == len(rows)
    assert json.loads((tmp_path / "runs/a/run_info.json").read_text())["timeouts"] == {"build": 3600, "update": 3600}
