"""Tests of the exact runner, the run script and the runner contract (runners/common/include/bfct_bench/runner.h).

The runner is built once per session (conftest.py, runner_build).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bfct_bench.evaluate import evaluate
from bfct_bench.problem import FormatError, sha256_file
from bfct_bench.run import run
from synthetic import make_problem, put_label_outside
from test_bfct_runner import check_memory_fields


def run_runner(runner: Path, syn, out: Path, config: dict, *extra: str) -> subprocess.CompletedProcess:
    config_path = out.parent / f"{out.name}.json"
    config_path.write_text(json.dumps(config))
    return subprocess.run([str(runner), "--problem", str(syn.root), "--base", str(syn.base_path),
                           "--query", str(syn.query_path), "--config", str(config_path), "--out", str(out), *extra],
                          check=False, capture_output=True, text=True)


EXACT = {"name": "exact", "build": {}, "search": [{}]}


@pytest.mark.parametrize("fmt,permute", [("fvecs", False), ("fvecs", True), ("bvecs", False),
                                         ("fbin", True), ("u8bin", False), ("npy", False)])
def test_exact_returns_ground_truth(exact_runner, tmp_path, fmt, permute):
    syn = make_problem(tmp_path / "e", fmt=fmt, permute=permute)
    proc = run_runner(exact_runner, syn, tmp_path / "out", EXACT)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "ok" and summary["vector_mode"] == "native"
    assert summary["manifest_sha256"] and summary["peak_rss_bytes"] > 0
    assert 0 < summary["search_rss_bytes"] <= summary["peak_rss_bytes"]
    check_memory_fields(summary)
    assert summary["aux_size_bytes"] == 0  # the lookup structures are exact's index
    for cp, gt in syn.gt.items():
        d = tmp_path / f"out/search/{cp}/0"
        # The synthetic ground truth is ordered by (distance, ID), as the runner is.
        assert np.array_equal(np.load(d / "ids.npy"), gt)
        latency, filt, search = (np.load(d / f"{name}.npy") for name in ("latency_ms", "filter_ms", "search_ms"))
        assert latency.shape == (gt.shape[0],) and np.all(latency >= 0)
        assert np.allclose(latency, filt + search)
    rows = evaluate(syn.root, [tmp_path / "out"], tmp_path / "res")
    assert all(r["recall_tie"] == 1.0 for r in rows)


@pytest.mark.parametrize("label_any", [False, True])
def test_exact_edge_conditions(exact_runner, tmp_path, label_any):
    # No label required (with label_any: no label matches nothing), an empty
    # interval list, and two intervals (synthetic.py, edge).
    syn = make_problem(tmp_path / "e", edge=True, label_any=label_any)
    assert run_runner(exact_runner, syn, tmp_path / "out", EXACT).returncode == 0
    assert np.array_equal(np.load(tmp_path / "out/search/s00_edge/0/ids.npy"), syn.gt["s00_edge"])


def test_uint8_and_float32_files_give_the_same_ids(exact_runner, tmp_path):
    a = make_problem(tmp_path / "a", fmt="u8bin", seed=3)
    b = make_problem(tmp_path / "b", fmt="fbin", seed=3)
    for syn, out in ((a, tmp_path / "out_a"), (b, tmp_path / "out_b")):
        assert run_runner(exact_runner, syn, out, EXACT).returncode == 0
    for cp in a.gt:
        assert np.array_equal(np.load(tmp_path / f"out_a/search/{cp}/0/ids.npy"),
                              np.load(tmp_path / f"out_b/search/{cp}/0/ids.npy"))


def test_search_does_not_change_state(exact_runner, tmp_path):
    # Contract test: search-parameter sets A, B, A; the two runs of A return the same IDs.
    syn = make_problem(tmp_path / "e")
    assert run_runner(exact_runner, syn, tmp_path / "out", {**EXACT, "search": [{}, {}, {}]}).returncode == 0
    for cp in syn.gt:
        first, third = (np.load(tmp_path / f"out/search/{cp}/{k}/ids.npy") for k in (0, 2))
        assert np.array_equal(first, third)


def test_malformed_update_fails(exact_runner, tmp_path):
    # An insert must continue the known IDs; the run fails before applying it.
    syn = make_problem(tmp_path / "e", extra_ops=[{"op": "insert", "op_id": "ins", "stage": 1,
                                                       "first_id": 399, "count": 1}])
    proc = run_runner(exact_runner, syn, tmp_path / "out", EXACT)
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and "first_id must equal" in summary["error"]


def _break_query_dim(root: Path) -> None:
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["dataset"]["query"]["dim"] -= 1
    (root / "manifest.json").write_text(json.dumps(manifest))


def _break_build_count(root: Path) -> None:
    lines = (root / "ops.jsonl").read_text().splitlines()
    build = json.loads(lines[0])
    build["count"] = json.loads((root / "manifest.json").read_text())["dataset"]["base"]["count"] + 1
    (root / "ops.jsonl").write_text("\n".join([json.dumps(build), *lines[1:]]) + "\n")


def _nan_attribute(root: Path) -> None:
    score = np.load(root / "attributes/score.npy")
    score[3] = np.nan
    np.save(root / "attributes/score.npy", score)


@pytest.mark.parametrize("damage,message", [
    (_break_query_dim, "the base vectors have dimension"),
    (_break_build_count, "more IDs than the base vectors"),
    (_nan_attribute, "NaN at ID 3"),
])
def test_inconsistent_problem_fails(exact_runner, tmp_path, damage, message):
    # Checked when any runner reads the problem (problem.h), before any
    # work; the run script's checks are bypassed here.
    syn = make_problem(tmp_path / "e")
    damage(syn.root)
    proc = run_runner(exact_runner, syn, tmp_path / "out", EXACT)
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and message in summary["error"]


@pytest.mark.parametrize("label_any", [False, True])
@pytest.mark.parametrize("label", [-1, 6])
def test_label_outside_the_label_space_fails(exact_runner, tmp_path, label_any, label):
    # Checked when the conditions are read (problem.h), so every runner fails alike.
    syn = make_problem(tmp_path / "e", label_any=label_any)
    put_label_outside(syn, label)
    proc = run_runner(exact_runner, syn, tmp_path / "out", EXACT)
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and f"label {label} outside [0, 6)" in summary["error"]


@pytest.mark.parametrize("config", [
    {**EXACT, "build": {"build_threads": 1}},
    {**EXACT, "search": [{"ef": 10}]},
    {**EXACT, "extra": 1},
    {**EXACT, "update": {"execution": "lazy"}},
])
def test_unknown_parameters_fail(exact_runner, tmp_path, config):
    syn = make_problem(tmp_path / "e")
    proc = run_runner(exact_runner, syn, tmp_path / "out", config)
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed"
    # Recorded before the configuration is checked, so the output stays tied
    # to its problem and evaluates to one empty row.
    assert summary["manifest_sha256"] == sha256_file(syn.root / "manifest.json")
    rows = evaluate(syn.root, [tmp_path / "out"], tmp_path / "results")
    assert len(rows) == 1 and rows[0]["status"] == "failed"


def test_npy_base_is_mapped_once(exact_runner, tmp_path):
    # The same 25.6 MB of base vectors as .npy and .fbin. The base is read in
    # through one mapping; a second mapping of the .npy file, used by the
    # searches, would add the pages they read to the peak memory again.
    rss = {}
    for fmt in ("fbin", "npy"):
        syn = make_problem(tmp_path / fmt, fmt=fmt, n=100_000, dim=64, nq=2)
        assert run_runner(exact_runner, syn, tmp_path / f"out_{fmt}", EXACT).returncode == 0
        rss[fmt] = json.loads((tmp_path / f"out_{fmt}/summary.json").read_text())["peak_rss_bytes"]
    assert abs(rss["npy"] - rss["fbin"]) < 8 << 20, rss


def test_index_cache_arguments_are_rejected(exact_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    proc = run_runner(exact_runner, syn, tmp_path / "out", EXACT, "--index-out", str(tmp_path / "idx"))
    assert proc.returncode != 0


def test_version(exact_runner):
    info = json.loads(subprocess.run([str(exact_runner), "--version"], capture_output=True, text=True,
                                     check=True).stdout)
    assert info["name"] == "exact" and info["index_version"] is None
    assert info["capabilities"]["save_index"] is False


def test_run_script(exact_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    config = tmp_path / "exact.json"
    config.write_text(json.dumps(EXACT))
    out = tmp_path / "runs/exact"
    sha_cache = tmp_path / "sha.json"
    args = (exact_runner, syn.root, syn.base_path, syn.query_path, config, out)
    first = run(*args, sha_cache=sha_cache, log=lambda *_: None)
    assert first["status"] == "ok" and first["error"] is None
    info = json.loads((out / "run_info.json").read_text())
    assert info["outcome"] == {"status": "ok", "error": None}
    assert info["runner"]["version"]["name"] == "exact"
    assert info["dataset"]["base"]["sha256"] == json.loads((syn.root / "manifest.json").read_text())["dataset"]["base"]["sha256"]
    assert (out / "runner.log").exists() and (out / "summary.json").exists()
    assert not list(out.parent.glob(".exact*")), "temporary files must be moved or removed"
    # An existing output is never overwritten: the run is skipped and its recorded outcome returned.
    messages = []
    before = (out / "summary.json").read_text()
    assert run(*args, sha_cache=sha_cache, log=messages.append) == first
    assert messages == [f"run: {out} exists, skipped"] and (out / "summary.json").read_text() == before


def test_run_script_checks_dataset_digest(exact_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    other = make_problem(tmp_path / "other", seed=9)
    config = tmp_path / "exact.json"
    config.write_text(json.dumps(EXACT))
    with pytest.raises(FormatError):
        run(exact_runner, syn.root, other.base_path, syn.query_path, config, tmp_path / "out",
            sha_cache=None, log=lambda *_: None)
