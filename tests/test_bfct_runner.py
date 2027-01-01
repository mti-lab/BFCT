"""Tests of the BFCT runner and the index cache of the run script.

The BFCT runner needs the BFCT sources. Set BFCT_BENCH_BFCT_SOURCE to the
directory that holds BFCT's faiss fork (BFCT/ of the project), and the runner is built with CMake into
a temporary directory once per session (this compiles faiss and takes minutes).
Set BFCT_BENCH_RUNNER_BUILD to an existing build directory configured with
BFCT_SOURCE_DIR to reuse it instead. Without either, the tests are skipped.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bfct_bench.evaluate import evaluate
from bfct_bench.problem import Problem
from bfct_bench.run import run
from bfct_layout import bfct_layout
from synthetic import condition_mask, make_problem, put_label_outside
from test_dynamic import dynamic_config, mutation_only, replay_states
from test_generate import gen

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def bfct_runner(tmp_path_factory) -> Path:
    build = os.environ.get("BFCT_BENCH_RUNNER_BUILD")
    if build is not None and (Path(build) / "bfct" / "bfct_runner").exists():
        return (Path(build) / "bfct" / "bfct_runner").resolve()
    source = os.environ.get("BFCT_BENCH_BFCT_SOURCE")
    if source is None:
        pytest.skip("set BFCT_BENCH_BFCT_SOURCE (or BFCT_BENCH_RUNNER_BUILD) to test the BFCT runner")
    if shutil.which("cmake") is None:
        pytest.skip("cmake is not available")
    build = str(tmp_path_factory.mktemp("bfct_build"))
    subprocess.run(["cmake", "-S", str(PROJECT_ROOT / "runners"), "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    f"-DBFCT_SOURCE_DIR={source}"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", build, "-j", "--target", "bfct_runner"], check=True, capture_output=True)
    return Path(build) / "bfct" / "bfct_runner"


def run_runner(runner: Path, syn, out: Path, config: dict, *extra: str,
               layout: bool = True) -> subprocess.CompletedProcess:
    """Run ``runner`` on ``config``.

    For the BFCT runner, ``layout`` fills in the settings the tests share and
    puts flat BFCT parameters in its layout (bfct_layout).
    """
    if layout and runner.name == "bfct_runner":
        metric = json.loads((syn.root / "manifest.json").read_text())["dataset"]["metric"]
        config = bfct_layout(config, metric=metric)
    config_path = out.parent / f"{out.name}.json"
    config_path.write_text(json.dumps(config))
    return subprocess.run([str(runner), "--problem", str(syn.root), "--base", str(syn.base_path),
                           "--query", str(syn.query_path), "--config", str(config_path), "--out", str(out), *extra],
                          check=False, capture_output=True, text=True)


MIB = 1 << 20


def check_memory_fields(summary: dict, static: bool = True) -> None:
    """post_build_rss_bytes in every run; search_rss_bytes, the peak from there to the end of the searches, in a static run only.

    The kernel counts resident pages per thread in batches (up to 64 pages
    each), so VmRSS and VmHWM can differ by a few pages: 1 MiB of slack.
    """
    post = summary["post_build_rss_bytes"]
    assert 0 < post <= summary["peak_rss_bytes"] + MIB
    if static:
        assert post <= summary["search_rss_bytes"] <= summary["peak_rss_bytes"] + MIB
    else:
        assert summary["search_rss_bytes"] is None


def check_failed_save(run_save, tmp_path: Path, index_file: str) -> None:
    """Check that a run whose index file cannot be written in full fails and marks nothing as saved.

    ``run_save(out, idx)`` runs a runner with ``--index-out idx``. The index
    file is a directory (it cannot be opened) or a link to /dev/full (every
    write fails with ENOSPC, as on a full disk). Either way the run must end
    with ``status: failed`` and without ``index_info.json``, so that the run
    script never caches the index.
    """
    cases = {"directory": lambda p: p.mkdir()}
    if Path("/dev/full").exists():
        cases["full"] = lambda p: p.symlink_to("/dev/full")
    for name, make in cases.items():
        idx, out = tmp_path / f"idx_{name}", tmp_path / f"out_{name}"
        idx.mkdir()
        make(idx / index_file)
        proc = run_save(out, idx)
        assert proc.returncode != 0, name
        assert json.loads((out / "summary.json").read_text())["status"] == "failed", name
        assert not (idx / "index_info.json").exists(), name


def check_build_host(run_load, idx: Path, tmp_path: Path) -> None:
    """Check the build host and index_env checks of loading the saved index ``idx``.

    ``run_load(out)`` runs a runner with ``--index-in idx``. An index built on
    this machine reports the build time recorded in index_info.json; one built
    on another machine (another host name, or no build_host as written by an
    older runner) still loads but reports ``build_time_sec`` null and
    ``build_host_match`` false. An index saved under another ``index_env``
    (BLAS library or SIMD level) is refused. ``idx`` is restored afterwards.
    """
    info_path = idx / "index_info.json"
    original = info_path.read_text()
    info = json.loads(original)
    assert info["build_host"]["name"] == socket.gethostname()
    assert set(info["runner"]["index_env"]) == {"blas", "simd_level"}

    def load(name: str, saved: dict) -> tuple[subprocess.CompletedProcess, dict]:
        info_path.write_text(json.dumps(saved))
        proc = run_load(tmp_path / name)
        return proc, json.loads((tmp_path / name / "summary.json").read_text())

    try:
        proc, s = load("host_same", info)
        assert proc.returncode == 0, proc.stderr
        assert s["build_host_match"] is True and s["build_host"] == info["build_host"]
        assert s["build_time_sec"] == info["build_time_sec"]
        elsewhere = {**info, "build_host": {**info["build_host"], "name": info["build_host"]["name"] + "-other"}}
        older = {k: v for k, v in info.items() if k != "build_host"}
        for name, saved in (("host_other", elsewhere), ("host_unknown", older)):
            proc, s = load(name, saved)
            assert proc.returncode == 0, proc.stderr
            assert s["status"] == "ok" and s["index_source"] == "loaded"
            assert s["build_time_sec"] is None and s["build_host_match"] is False
            assert "built on another machine" in proc.stderr
        env = {**info, "runner": {**info["runner"], "index_env": {"blas": None, "simd_level": "other"}}}
        proc, s = load("env_other", env)
        assert proc.returncode != 0 and "index_env" in s["error"]
    finally:
        info_path.write_text(original)


# One leaf holds every vector, so the search scans all of them: the results are
# exact (up to ties), which lets the tests compare with the ground truth.
ONE_LEAF = {"name": "bfct", "build": {"max_leaf_size": 1000, "attribute_bins": {"price": 100}}, "search": [{}]}
# A real tree with SQ8 codes. The first search set uses the patience rule as in
# the paper; the second visits every leaf (a patience far above the leaf count,
# no distance cap) and computes exact leaf distances, so its results are exact.
TREE = {"name": "bfct",
        "build": {"K": 2, "max_leaf_size": 16, "leaf_codec": "sq8", "kmeans_niter": 5,
                  "attribute_bins": {"price": 50, "score": 20}},
        "search": [{"beam_width": 2, "patience": 2, "stop_gamma": 2.0, "rerank_k": 10},
                   {"beam_width": 2, "patience": 1000, "exact_leaf_scan": True}]}


def base_by_id(syn) -> np.ndarray:
    return syn.base if syn.id_to_row is None else syn.base[syn.id_to_row]


def check_results(syn, out: Path, k: int = 0, exhaustive: bool = True) -> None:
    """Returned IDs are valid; with `exhaustive`, their distances equal the ground truth's."""

    base = base_by_id(syn).astype(np.float64)
    for cp, gt in syn.gt.items():
        ids = np.load(out / f"search/{cp}/{k}/ids.npy")
        assert ids.shape == gt.shape and ids.dtype == np.int64
        for i, row in enumerate(ids):
            mask = condition_mask(syn.conditions[cp[4:]][i], syn.price, syn.score, syn.tags, syn.label_any)
            got = row[row >= 0]
            assert len(set(got.tolist())) == got.size, "duplicate IDs"
            assert np.all(mask[got]), "an ID that does not match the condition"
            assert np.all(row[got.size:] == -1), "padding must follow the results"
            if exhaustive:
                want = gt[i][gt[i] >= 0]
                q = syn.queries[i].astype(np.float64)
                got_d, want_d = (np.sort(np.sum((base[x] - q) ** 2, axis=1)) for x in (got, want))
                assert np.array_equal(got_d, want_d), f"{cp} query {i}"


@pytest.mark.parametrize("fmt,permute,label_any", [("fvecs", False, False), ("fvecs", True, False), ("u8bin", False, False),
                                                   ("npy", True, False), ("fvecs", False, True)])
def test_bfct_one_leaf_is_exact(bfct_runner, tmp_path, fmt, permute, label_any):
    syn = make_problem(tmp_path / "e", fmt=fmt, permute=permute, edge=True, label_any=label_any)
    proc = run_runner(bfct_runner, syn, tmp_path / "out", ONE_LEAF)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "ok" and summary["index_source"] == "built"
    assert summary["vector_mode"] == ("float32" if fmt == "u8bin" else "native")
    assert summary["index_size_bytes"] > 0 and summary["build_peak_rss_bytes"] > 0
    assert 0 < summary["search_rss_bytes"] <= summary["peak_rss_bytes"]
    check_memory_fields(summary)
    # BFCT keeps the attributes itself: nothing outside its index.
    assert summary["aux_size_bytes"] == 0
    check_results(syn, tmp_path / "out")
    d = tmp_path / "out/search/s00_edge/0"
    # BFCT evaluates the condition inside the search: no separate filter time.
    assert not (d / "filter_ms.npy").exists()
    stats = json.loads((d / "stats.json").read_text())
    # Every third edge query has an empty interval list and is not searched.
    assert stats["unsatisfiable_queries"] == len(range(1, syn.queries.shape[0], 3))
    # Their latency is the translation of the condition only.
    latency = np.load(d / "latency_ms.npy")
    assert np.all(latency >= 0) and np.all(np.load(d / "ids.npy")[1::3] == -1)
    rows = evaluate(syn.root, [tmp_path / "out"], tmp_path / "res")
    assert all(r["recall_tie"] == 1.0 for r in rows)


def test_bfct_int32_beyond_float32_is_exact(bfct_runner, tmp_path):
    # Prices near 1.6e9 (Unix seconds): float32 holds only every 128th
    # integer there, so BFCT must keep them as int32 to match exactly.
    syn = make_problem(tmp_path / "e", edge=True, price_offset=1_600_000_001)
    assert not np.array_equal(syn.price.astype(np.float32).astype(np.int64), syn.price)
    proc = run_runner(bfct_runner, syn, tmp_path / "out", ONE_LEAF)
    assert proc.returncode == 0, proc.stderr
    check_results(syn, tmp_path / "out")
    record = json.loads((tmp_path / "out/summary.json").read_text())
    assert record["status"] == "ok"
    rows = evaluate(syn.root, [tmp_path / "out"], tmp_path / "res")
    assert all(r["recall_tie"] == 1.0 for r in rows)


@pytest.mark.parametrize("label_any", [False, True])
def test_bfct_rejects_a_label_outside_the_label_space(bfct_runner, tmp_path, label_any):
    # BFCT used to read such a label as matching nothing; it now fails as every runner does.
    syn = make_problem(tmp_path / "e", label_any=label_any)
    put_label_outside(syn, 6)
    proc = run_runner(bfct_runner, syn, tmp_path / "out", ONE_LEAF)
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and "label 6 outside [0, 6)" in summary["error"]


def test_bfct_tree_returns_valid_ids(bfct_runner, tmp_path):
    syn = make_problem(tmp_path / "e", edge=True)
    assert run_runner(bfct_runner, syn, tmp_path / "out", TREE).returncode == 0
    check_results(syn, tmp_path / "out", k=0, exhaustive=False)
    check_results(syn, tmp_path / "out", k=1, exhaustive=True)


# Equal-frequency bins on both numeric attributes and label bins on the label
# attribute (6 labels in 3 bins), on the tree of TREE.
LEARNED = {**TREE, "build": {**TREE["build"], "attribute_bins": {"price": 50, "score": 20, "tag": 3},
                             "default_binning": "quantile", "label_prior": "frequency"}}


def test_learned_bins_return_valid_ids(bfct_runner, tmp_path):
    """Learned bins are only coarser or other bitmaps: the search still returns
    matching IDs, and the exhaustive search set the exact ones."""
    syn = make_problem(tmp_path / "e", edge=True)
    proc = run_runner(bfct_runner, syn, tmp_path / "out", LEARNED)
    assert proc.returncode == 0, proc.stderr
    check_results(syn, tmp_path / "out", k=0, exhaustive=False)
    check_results(syn, tmp_path / "out", k=1, exhaustive=True)
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    learned = summary["attribute_bins"]
    assert set(learned) == {"price", "score", "tag"}
    assert 1 <= learned["price"]["nonempty_bins"] <= 50 and "label_bin_objective" not in learned["price"]
    assert learned["tag"]["nonempty_bins"] == 3 and learned["tag"]["label_bin_objective"] >= 0.0
    # Equal-width bins and one bit per label learn nothing.
    assert run_runner(bfct_runner, syn, tmp_path / "plain", TREE).returncode == 0
    assert json.loads((tmp_path / "plain/summary.json").read_text())["attribute_bins"] == {}


def test_learned_bins_are_part_of_the_saved_index(bfct_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    idx = tmp_path / "idx"
    assert run_runner(bfct_runner, syn, tmp_path / "built", LEARNED, "--index-out", str(idx)).returncode == 0
    schema = json.loads((idx / "index_info.json").read_text())["schema"]
    by_name = {a["name"]: a for a in schema}
    assert by_name["price"]["binning"] == "quantile" and by_name["score"]["binning"] == "quantile"
    assert by_name["tag"]["bins"] == 3 and by_name["tag"]["label_prior"] == "frequency"
    proc = run_runner(bfct_runner, syn, tmp_path / "loaded", LEARNED, "--index-in", str(idx))
    assert proc.returncode == 0, proc.stderr
    for cp in syn.gt:
        for k in (0, 1):
            assert np.array_equal(np.load(tmp_path / f"built/search/{cp}/{k}/ids.npy"),
                                  np.load(tmp_path / f"loaded/search/{cp}/{k}/ids.npy"))
    # What the build learned is not in BFCT's file.
    loaded = json.loads((tmp_path / "loaded/summary.json").read_text())["attribute_bins"]
    assert loaded["tag"] == {"nonempty_bins": None, "label_bin_objective": None}
    # Other bins, edges or prior are another index. Without label bins, the
    # prior goes too (it needs them).
    no_label_bins = {k: v for k, v in LEARNED["build"].items() if k != "label_prior"}
    no_label_bins["attribute_bins"] = {"price": 50, "score": 20}
    for i, build in enumerate([{**LEARNED["build"], "default_binning": "uniform"},
                               {**LEARNED["build"], "label_prior": "uniform"},
                               {**LEARNED["build"], "attribute_bins": {"price": 50, "score": 20, "tag": 4}},
                               no_label_bins]):
        other = {**LEARNED, "build": build}
        out = tmp_path / f"other{i}"
        assert run_runner(bfct_runner, syn, out, other, "--index-in", str(idx)).returncode != 0
        assert "schema" in json.loads((out / "summary.json").read_text())["error"]


def test_label_bins_of_the_cardinality_are_one_bit_per_label(bfct_runner, tmp_path):
    """Label bins of at least the cardinality are one bit per label: the same
    schema, so the same index key, as without them."""
    syn = make_problem(tmp_path / "e")
    idx = tmp_path / "idx"
    assert run_runner(bfct_runner, syn, tmp_path / "built", TREE, "--index-out", str(idx)).returncode == 0
    same = {**TREE, "build": {**TREE["build"], "attribute_bins": {"price": 50, "score": 20, "tag": 6}}}
    proc = run_runner(bfct_runner, syn, tmp_path / "loaded", same, "--index-in", str(idx))
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("tag", [{"label_prior": "frequency"}, {"label_prior": "uniform"},
                                 {"bins": 6, "label_prior": "frequency"}, {"bins": 7, "label_prior": "uniform"}])
def test_label_prior_without_label_bins_fails(bfct_runner, tmp_path, tag):
    """label_prior has no effect without label bins below the cardinality (6
    labels), so it fails, whatever its value, rather than being ignored."""
    syn = make_problem(tmp_path / "e")
    config = {**TREE, "build": {**bfct_layout(TREE)["build"], "attributes": {"tag": tag}},
              "search": [{"patience": 4}]}
    proc = run_runner(bfct_runner, syn, tmp_path / "out", config, layout=False)
    assert proc.returncode != 0
    assert "build.attributes.tag.label_prior needs bins below the cardinality" in json.loads(
        (tmp_path / "out/summary.json").read_text())["error"]


def test_label_storages_give_the_same_ids(bfct_runner, tmp_path):
    """The label attribute (6 labels) held as bit columns (auto) and as inverted
    lists: the same IDs and counters, the resolved storage in the saved schema,
    and another storage is another index."""
    syn = make_problem(tmp_path / "e", edge=True)
    lists = {**TREE, "build": {**TREE["build"], "attribute_label_storage": {"tag": "lists"}}}
    explicit = {**TREE, "build": {**TREE["build"], "attribute_label_storage": {"tag": "bitmap"}}}
    for name, config in (("auto", TREE), ("lists", lists), ("bitmap", explicit)):
        proc = run_runner(bfct_runner, syn, tmp_path / name, config, "--index-out", str(tmp_path / f"idx_{name}"))
        assert proc.returncode == 0, proc.stderr
    by_name = {a["name"]: a for a in json.loads((tmp_path / "idx_auto/index_info.json").read_text())["schema"]}
    assert by_name["tag"]["label_storage"] == "bitmap" and "label_storage" not in by_name["price"]
    by_name = {a["name"]: a for a in json.loads((tmp_path / "idx_lists/index_info.json").read_text())["schema"]}
    assert by_name["tag"]["label_storage"] == "lists"
    for cp in syn.gt:
        for k in (0, 1):
            for name in ("lists", "bitmap"):
                for output in ("ids.npy", "stats.json"):
                    a = tmp_path / f"auto/search/{cp}/{k}/{output}"
                    b = tmp_path / f"{name}/search/{cp}/{k}/{output}"
                    if output.endswith(".npy"):
                        assert np.array_equal(np.load(a), np.load(b))
                    else:
                        assert json.loads(a.read_text())["sum"] == json.loads(b.read_text())["sum"]
    # "auto" is "bitmap" for 6 labels: the same index loads. Lists are another.
    proc = run_runner(bfct_runner, syn, tmp_path / "loaded", explicit, "--index-in", str(tmp_path / "idx_auto"))
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "mismatch"
    assert run_runner(bfct_runner, syn, out, lists, "--index-in", str(tmp_path / "idx_auto")).returncode != 0
    assert "schema" in json.loads((out / "summary.json").read_text())["error"]


def test_uint8_and_float32_files_give_the_same_ids(bfct_runner, tmp_path):
    a = make_problem(tmp_path / "a", fmt="u8bin", seed=3)
    b = make_problem(tmp_path / "b", fmt="fbin", seed=3)
    for syn, out in ((a, tmp_path / "out_a"), (b, tmp_path / "out_b")):
        assert run_runner(bfct_runner, syn, out, TREE).returncode == 0
    for cp in a.gt:
        for k in (0, 1):
            assert np.array_equal(np.load(tmp_path / f"out_a/search/{cp}/{k}/ids.npy"),
                                  np.load(tmp_path / f"out_b/search/{cp}/{k}/ids.npy"))


def test_search_does_not_change_state(bfct_runner, tmp_path):
    # Contract test: search-parameter sets A, B, A; the two runs of A return the same IDs.
    syn = make_problem(tmp_path / "e")
    a, b = TREE["search"]
    assert run_runner(bfct_runner, syn, tmp_path / "out", {**TREE, "search": [a, b, a]}).returncode == 0
    for cp in syn.gt:
        first, third = (np.load(tmp_path / f"out/search/{cp}/{k}/ids.npy") for k in (0, 2))
        assert np.array_equal(first, third)


def test_index_size_holds_the_sq8_codes(bfct_runner, tmp_path):
    # The index file holds the SQ8 code of every row: d bytes per
    # vector, plus the per-dimension min and scale (float32), over the same
    # tree as without codes.
    syn = make_problem(tmp_path / "e")
    none = {**TREE, "build": {**TREE["build"], "leaf_codec": "none"}}
    sizes = {}
    for name, config in (("sq8", TREE), ("none", none)):
        assert run_runner(bfct_runner, syn, tmp_path / name, config).returncode == 0
        summary = json.loads((tmp_path / f"{name}/summary.json").read_text())
        assert summary["index_stats"]["leaf_nodes"] > 1
        sizes[name] = summary["index_size_bytes"]
    n, d = syn.base.shape
    assert sizes["sq8"] - sizes["none"] == n * d + 2 * d * 4


def test_saved_index_gives_the_same_results(bfct_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    assert run_runner(bfct_runner, syn, tmp_path / "built", TREE, "--index-out", str(tmp_path / "idx")).returncode == 0
    proc = run_runner(bfct_runner, syn, tmp_path / "loaded", TREE, "--index-in", str(tmp_path / "idx"))
    assert proc.returncode == 0, proc.stderr
    built, loaded = (json.loads((tmp_path / f"{n}/summary.json").read_text()) for n in ("built", "loaded"))
    assert loaded["index_source"] == "loaded" and loaded["load_time_sec"] is not None
    assert loaded["build_time_sec"] == built["build_time_sec"] and loaded["build_peak_rss_bytes"] is None
    assert loaded["index_size_bytes"] == built["index_size_bytes"]
    for cp in syn.gt:
        for k in (0, 1):
            assert np.array_equal(np.load(tmp_path / f"built/search/{cp}/{k}/ids.npy"),
                                  np.load(tmp_path / f"loaded/search/{cp}/{k}/ids.npy"))
    # The saved parameters are those of the tree, without the option that is gone.
    assert "precompute_best_first_stats" not in (tmp_path / "idx/index_info.json").read_text()
    # An index built with another attribute schema is refused.
    other = {**TREE, "build": {**TREE["build"], "attribute_bins": {"price": 51, "score": 20}}}
    assert run_runner(bfct_runner, syn, tmp_path / "other", other, "--index-in", str(tmp_path / "idx")).returncode != 0
    # So is an index built with other parameters of the tree.
    for i, change in enumerate([{"K": 3}, {"max_leaf_size": 8}, {"kmeans_niter": 6}]):
        other = {**TREE, "build": {**TREE["build"], **change}}
        out = tmp_path / f"params{i}"
        assert run_runner(bfct_runner, syn, out, other, "--index-in", str(tmp_path / "idx")).returncode != 0
        assert "index_params" in json.loads((out / "summary.json").read_text())["error"]
    # And an index built from another problem's input, even with the same
    # schema, dimension and count.
    syn2 = make_problem(tmp_path / "e2", seed=1)
    proc = run_runner(bfct_runner, syn2, tmp_path / "other_input", TREE, "--index-in", str(tmp_path / "idx"))
    assert proc.returncode != 0
    assert "input_digest" in json.loads((tmp_path / "other_input/summary.json").read_text())["error"]
    # Loading checks the build host and index_env (runner.h).
    check_build_host(lambda out: run_runner(bfct_runner, syn, out, TREE, "--index-in", str(tmp_path / "idx")),
                     tmp_path / "idx", tmp_path)


def test_insert_must_continue_the_known_ids(bfct_runner, tmp_path):
    syn = make_problem(tmp_path / "e", extra_ops=[{"op": "insert", "op_id": "ins", "stage": 1,
                                                       "first_id": 399, "count": 1}])
    proc = run_runner(bfct_runner, syn, tmp_path / "out", ONE_LEAF)
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and "first_id must equal" in summary["error"]


def test_weighted_patience(bfct_runner, tmp_path):
    """patience_row_ref weights the stale leaves: a weight that never exceeds 1
    changes nothing, and a strong weight stops after fewer leaves."""
    syn = make_problem(tmp_path / "e")
    rule = {"beam_width": 2, "patience": 8, "rerank_k": 10}
    config = {**TREE, "search": [rule, {**rule, "patience_row_ref": 1e9},
                                 {**rule, "patience_row_ref": 1.0, "patience_row_exp": 1.0}]}
    out = tmp_path / "out"
    proc = run_runner(bfct_runner, syn, out, config)
    assert proc.returncode == 0, proc.stderr
    leaves = [0, 0, 0]
    for cp in syn.gt:
        ids = [np.load(out / f"search/{cp}/{k}/ids.npy") for k in range(3)]
        assert np.array_equal(ids[0], ids[1])
        for k in range(3):
            leaves[k] += json.loads((out / f"search/{cp}/{k}/stats.json").read_text())["sum"]["visited_leaf_nodes"]
        check_results(syn, out, k=2, exhaustive=False)
    assert leaves[1] == leaves[0] and leaves[2] < leaves[0]


@pytest.mark.parametrize("rotation", ["hadamard", "dense", "auto"])
def test_rotation_keeps_the_results(bfct_runner, tmp_path, rotation):
    """A random rotation in front of BFCT keeps the distances: the exhaustive
    search set stays exact. The rotation is part of the saved index and its key.
    rotation auto rotates only with partial norms (test_auto_partial_scan_from_256_dimensions)."""
    syn = make_problem(tmp_path / "e")
    extra = {"partial_dims": 2} if rotation == "auto" else {}
    config = {**TREE, "build": {**TREE["build"], "rotation": rotation, "rotation_seed": 7, **extra}}
    idx = tmp_path / "idx"
    proc = run_runner(bfct_runner, syn, tmp_path / "built", config, "--index-out", str(idx))
    assert proc.returncode == 0, proc.stderr
    check_results(syn, tmp_path / "built", k=0, exhaustive=False)
    check_results(syn, tmp_path / "built", k=1, exhaustive=True)
    params = json.loads((idx / "index_info.json").read_text())["index_params"]
    assert params["rotation"] == ("hadamard" if rotation == "auto" else rotation)  # d = 4, a power of 2
    assert params["rotation_seed"] == 7 and (idx / "rotation.faissvt").exists()
    built = json.loads((tmp_path / "built/summary.json").read_text())
    assert built["index_stats"]["rotation_bytes"] > 0
    assert built["index_size_bytes"] == (built["index_stats"]["serialized_total_bytes"]
                                         - built["index_stats"]["serialized_vector_bytes"]
                                         + built["index_stats"]["rotation_bytes"])
    proc = run_runner(bfct_runner, syn, tmp_path / "loaded", config, "--index-in", str(idx))
    assert proc.returncode == 0, proc.stderr
    for cp in syn.gt:
        for k in (0, 1):
            assert np.array_equal(np.load(tmp_path / f"built/search/{cp}/{k}/ids.npy"),
                                  np.load(tmp_path / f"loaded/search/{cp}/{k}/ids.npy"))
    # Another seed or no rotation is another index.
    for i, build in enumerate([{**config["build"], "rotation_seed": 8}, TREE["build"]]):
        out = tmp_path / f"other{i}"
        assert run_runner(bfct_runner, syn, out, {**config, "build": build}, "--index-in", str(idx)).returncode != 0
        assert "index_params" in json.loads((out / "summary.json").read_text())["error"]


def test_partial_reject(bfct_runner, tmp_path):
    """partial_reject with a margin no entry can miss drops nothing: the stats
    count every entry as fully scored. The results agree with the plain scan
    only up to rounding (the partial scan sums an entry's distance in two
    parts), so they are checked for validity, not equality.
    Without the two keys a search rejects as with true and the metric's
    margin (BFCT's defaults: auto, and partial_z 2 for l2)."""
    syn = make_problem(tmp_path / "e")
    rule = {"beam_width": 2, "patience": 8, "rerank_k": 10}
    config = {**TREE, "build": {**TREE["build"], "rotation": "hadamard", "partial_dims": 2},
              "search": [{**rule, "partial_reject": False}, {**rule, "partial_reject": True, "partial_z": 1e6},
                         {**rule, "partial_reject": True, "partial_z": 2.0}, rule]}
    out = tmp_path / "out"
    proc = run_runner(bfct_runner, syn, out, config)
    assert proc.returncode == 0, proc.stderr
    for cp in syn.gt:
        sums = [json.loads((out / f"search/{cp}/{k}/stats.json").read_text())["sum"] for k in range(4)]
        assert "full_dists_count" not in sums[0]
        assert sums[1]["full_dists_count"] == sums[1]["data_dists_count"]
        assert sums[2]["full_dists_count"] <= sums[2]["data_dists_count"]
        assert sums[3] == sums[2]
        assert (out / f"search/{cp}/3/ids.npy").read_bytes() == (out / f"search/{cp}/2/ids.npy").read_bytes()
    for k in (1, 2):
        check_results(syn, out, k=k, exhaustive=False)


def test_partial_norms_are_in_the_saved_index(bfct_runner, tmp_path):
    """The partial norms are saved with the index (8 bytes per row, in
    index_size_bytes; every file holds the partial dims); partial_dims is part of the index key,
    and a loaded index searches like the built one."""
    syn = make_problem(tmp_path / "e")
    rule = {"beam_width": 2, "patience": 8, "rerank_k": 10, "partial_reject": True}
    config = {**TREE, "build": {**TREE["build"], "partial_dims": 2}, "search": [rule]}
    idx = tmp_path / "idx"
    proc = run_runner(bfct_runner, syn, tmp_path / "built", config, "--index-out", str(idx))
    assert proc.returncode == 0, proc.stderr
    assert json.loads((idx / "index_info.json").read_text())["index_params"]["partial_dims"] == 2
    plain = {**TREE, "search": [{}]}
    proc = run_runner(bfct_runner, syn, tmp_path / "plain", plain)
    assert proc.returncode == 0, proc.stderr
    built = json.loads((tmp_path / "built/summary.json").read_text())
    without = json.loads((tmp_path / "plain/summary.json").read_text())
    rows = built["index_stats"]["code_payload_bytes"] // 4  # d = 4 code bytes per row
    assert built["index_size_bytes"] - without["index_size_bytes"] == 8 * rows
    assert (idx / "index.bfct").stat().st_size == built["index_size_bytes"]
    proc = run_runner(bfct_runner, syn, tmp_path / "loaded", config, "--index-in", str(idx))
    assert proc.returncode == 0, proc.stderr
    for cp in syn.gt:
        for name in ("ids.npy", "stats.json"):
            a, b = (tmp_path / f"{run}/search/{cp}/0/{name}" for run in ("built", "loaded"))
            assert a.read_bytes() == b.read_bytes() if name == "ids.npy" else (
                json.loads(a.read_text())["sum"] == json.loads(b.read_text())["sum"])
    # Without partial_dims it is another index.
    out = tmp_path / "other"
    assert run_runner(bfct_runner, syn, out, plain, "--index-in", str(idx)).returncode != 0
    assert "index_params" in json.loads((out / "summary.json").read_text())["error"]


@pytest.mark.parametrize("dim,rotation,expected_dims,expected_rotation", [
    (384, "auto", 96, "dense"), (1024, "auto", 256, "hadamard"), (256, "none", 64, None),
    (300, "hadamard", 128, "hadamard"),  # a quarter of the padded dimension, 512
    (200, "hadamard", 64, "hadamard"),  # BFCT's dimension, 256, decides
    (200, "auto", None, None), (128, "auto", None, None), (100, "dense", None, "dense")])
def test_auto_partial_scan_from_256_dimensions(bfct_runner, tmp_path, dim, rotation, expected_dims,
                                               expected_rotation):
    """partial_dims auto keeps partial norms from 256 dimensions of BFCT's
    index (the padded one with a Hadamard rotation), with a quarter of it rounded
    down to a multiple of 16, and none below (BFCT's bfct_auto_partial_dims);
    rotation auto rotates only with partial norms, which it decides on the
    dimension its rotation would give (BFCT's auto_partial_plan; Auto never
    pads, so that of the vectors). The index key holds the resolved values
    (neither key without them)."""
    syn = make_problem(tmp_path / "e", dim=dim)
    config = tmp_path / "key.json"
    build = {**TREE["build"], "partial_dims": "auto"}
    if rotation != "none":
        build["rotation"] = rotation
    config.write_text(json.dumps(bfct_layout({**TREE, "build": build})))
    proc = subprocess.run([str(bfct_runner), "--index-key", "--problem", str(syn.root), "--config", str(config)],
                          check=True, capture_output=True, text=True)
    params = json.loads(proc.stdout)["index_key"]["index_params"]
    assert params.get("partial_dims") == expected_dims
    assert params.get("rotation") == expected_rotation


def test_unused_rotation_seed_is_reported(bfct_runner, tmp_path):
    """A rotation_seed with rotation auto that resolves to none is accepted but
    unused (one index key for every seed); the runner says so on stderr."""

    syn = make_problem(tmp_path / "e", dim=128)
    keys = []
    for seed in (7, 8):
        config = tmp_path / f"key{seed}.json"
        build = {**TREE["build"], "rotation": "auto", "partial_dims": "auto", "rotation_seed": seed}
        config.write_text(json.dumps(bfct_layout({**TREE, "build": build})))
        proc = subprocess.run([str(bfct_runner), "--index-key", "--problem", str(syn.root), "--config", str(config)],
                              check=True, capture_output=True, text=True)
        assert "rotation_seed is unused" in proc.stderr
        keys.append(json.loads(proc.stdout)["index_key"])
    assert keys[0] == keys[1] and "rotation" not in keys[0]["index_params"]
    # An invalid seed is an error before any warning.
    config.write_text(json.dumps(bfct_layout({**TREE, "build": {**build, "rotation_seed": -1}})))
    proc = subprocess.run([str(bfct_runner), "--index-key", "--problem", str(syn.root), "--config", str(config)],
                          check=False, capture_output=True, text=True)
    assert proc.returncode != 0 and "is unused" not in proc.stderr
    assert "rotation_seed must be an int" in json.loads(proc.stdout)["error"]
    # With a rotation the seed is used, and nothing is said.
    syn = make_problem(tmp_path / "f", dim=256)
    config.write_text(json.dumps(bfct_layout({**TREE, "build": {**build, "rotation_seed": 7}})))
    proc = subprocess.run([str(bfct_runner), "--index-key", "--problem", str(syn.root), "--config", str(config)],
                          check=True, capture_output=True, text=True)
    assert "rotation_seed" not in proc.stderr
    assert json.loads(proc.stdout)["index_key"]["index_params"]["rotation_seed"] == 7


AUTO_SCAN = {"rotation": "auto", "partial_dims": "auto"}
AUTO_REJECT = {"beam_width": 2, "patience": 8, "rerank_k": 10, "partial_reject": "auto",
               "partial_z": 2.0}


@pytest.mark.parametrize("dim,rejects", [(256, True), (128, False)])
def test_auto_partial_scan_searches(bfct_runner, tmp_path, dim, rejects):
    """With every key auto, a 256-dimensional index is rotated, keeps partial
    norms and rejects (its stats count the fully scored entries); a
    128-dimensional one does none of it, with the same configuration. With
    exact_leaf_scan, partial_reject auto is off."""
    syn = make_problem(tmp_path / "e", dim=dim)
    config = {**TREE, "build": {**TREE["build"], **AUTO_SCAN},
              "search": [AUTO_REJECT, {**AUTO_REJECT, "patience": 1000, "exact_leaf_scan": True}]}
    idx = tmp_path / "idx"
    proc = run_runner(bfct_runner, syn, tmp_path / "out", config, "--index-out", str(idx))
    assert proc.returncode == 0, proc.stderr
    params = json.loads((idx / "index_info.json").read_text())["index_params"]
    assert ("partial_dims" in params, "rotation" in params) == (rejects, rejects)
    for cp in syn.gt:
        sums = [json.loads((tmp_path / f"out/search/{cp}/{k}/stats.json").read_text())["sum"] for k in range(2)]
        assert ("full_dists_count" in sums[0]) == rejects
        assert "full_dists_count" not in sums[1]
    check_results(syn, tmp_path / "out", k=0, exhaustive=False)
    check_results(syn, tmp_path / "out", k=1)


def test_emeans_index_is_saved_with_its_kmeans(bfct_runner, tmp_path):
    """e-means builds another tree; kmeans_algo and kmeans_niter (its epochs)
    are part of the index key (a Lloyd index keeps its key), the saved index
    keeps them, and a loaded index searches like the built one."""
    syn = make_problem(tmp_path / "e")
    config = {**TREE, "build": {**TREE["build"], "kmeans_algo": "emeans", "kmeans_niter": 2}, "search": [{}]}
    idx = tmp_path / "idx"
    proc = run_runner(bfct_runner, syn, tmp_path / "built", config, "--index-out", str(idx))
    assert proc.returncode == 0, proc.stderr
    params = json.loads((idx / "index_info.json").read_text())["index_params"]
    assert (params["kmeans_algo"], params["kmeans_niter"]) == ("emeans", 2)
    plain = {**TREE, "search": [{}]}
    proc = run_runner(bfct_runner, syn, tmp_path / "plain", plain, "--index-out", str(tmp_path / "plain_idx"))
    assert proc.returncode == 0, proc.stderr
    assert "kmeans_algo" not in json.loads((tmp_path / "plain_idx/index_info.json").read_text())["index_params"]
    assert (idx / "index.bfct").read_bytes() != (tmp_path / "plain_idx/index.bfct").read_bytes()
    proc = run_runner(bfct_runner, syn, tmp_path / "loaded", config, "--index-in", str(idx))
    assert proc.returncode == 0, proc.stderr
    for cp in syn.gt:
        a, b = (tmp_path / f"{run}/search/{cp}/0/ids.npy" for run in ("built", "loaded"))
        assert a.read_bytes() == b.read_bytes()
    # Another k-means or other epochs is another index.
    for i, change in enumerate([{}, {"kmeans_algo": "emeans", "kmeans_niter": 3}]):
        other = {**TREE, "build": {**TREE["build"], **change}, "search": [{}]}
        out = tmp_path / f"other{i}"
        assert run_runner(bfct_runner, syn, out, other, "--index-in", str(idx)).returncode != 0
        assert "index_params" in json.loads((out / "summary.json").read_text())["error"]


@pytest.mark.parametrize("config", [
    {**ONE_LEAF, "build": {"ef": 1}},
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "kmeans_algo": "Lloyd"}},
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "kmeans_nepochs": 3}},
    # e-means takes no default for its epochs.
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "kmeans_algo": "emeans", "kmeans_niter": 0}},
    {**ONE_LEAF, "build": {"attribute_bins": {"nothing": 10}}},
    {**ONE_LEAF, "build": {"attribute_bins": {"tag": 0}}},
    {**ONE_LEAF, "build": {"attribute_binning": {"tag": "quantile"}}},
    {**ONE_LEAF, "build": {"attribute_binning": {"price": "log"}}},
    {**ONE_LEAF, "build": {"attribute_binning": ["price"]}},
    {**ONE_LEAF, "build": {"default_binning": "equal"}},
    {**ONE_LEAF, "build": {"label_prior": "zipf"}},
    {**ONE_LEAF, "build": {"attribute_label_storage": {"tag": "dense"}}},
    {**ONE_LEAF, "build": {"attribute_label_storage": {"price": "lists"}}},
    {**ONE_LEAF, "build": {"attribute_label_storage": {"nothing": "lists"}}},
    {**ONE_LEAF, "build": {"attribute_label_storage": ["tag"]}},
    {**ONE_LEAF, "search": [{"ef": 10}]},
    {**ONE_LEAF, "search": [{"search_mode": "best_first"}]},
    {**ONE_LEAF, "search": [{"stop_gamma": 2.0}]},
    {**ONE_LEAF, "search": [{"patience_row_ref": 16.0}]},
    {**ONE_LEAF, "search": [{"patience": 8, "patience_row_ref": -1.0}]},
    {**ONE_LEAF, "search": [{"patience": 8, "patience_row_ref": 16.0, "patience_row_exp": -0.5}]},
    # Keys the search would ignore: the exponent without a stale-leaf weight,
    # the exact leaf scan of either value without SQ8.
    {**ONE_LEAF, "search": [{"patience": 8, "experimental": {"patience_row_exp": 0.3}, "patience_row_ref": 0.0}]},
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "leaf_codec": "none"},
     "search": [{"patience": 8, "experimental": {"exact_leaf_scan": False}}]},
    {**TREE, "search": [{"patience": 8, "experimental": {"exact_leaf_scan": 1}}]},
    {**TREE, "build": {**TREE["build"], "partial_dims": 2},
     "search": [{"patience": 8, "partial_reject": True, "partial_z": "wide"}]},
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "build_threads": 1.5}},
    {**ONE_LEAF, "search": [{"patience": 1.5}]},
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "leaf_codec": "sq8"}, "search": [{"patience": 1, "rerank_k": -1}]},
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "precompute_best_first_stats": False}},
    {**ONE_LEAF, "search": [{"best_first_b": 0.35}]},
    {**ONE_LEAF, "update": {"execution": "single", "lazy": True}},
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "rotation": "pca"}},
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "rotation_seed": 1}},
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "rotation": "dense", "rotation_seed": -1}},
    {**ONE_LEAF, "build": {**ONE_LEAF["build"], "partial_dims": 2}},
    {**TREE, "build": {**TREE["build"], "partial_dims": 4}},
    {**TREE, "build": {**TREE["build"], "partial_dims": "quarter"}},
    # d = 4: partial_dims auto keeps no partial norms, so partial_reject true has none to use.
    {**TREE, "build": {**TREE["build"], "partial_dims": "auto"}, "search": [{"patience": 8, "partial_reject": True}]},
    {**TREE, "search": [{"patience": 8, "partial_reject": "yes"}]},
    {**TREE, "build": {**TREE["build"], "rotation_seed": 1}},
    {**TREE, "search": [{"patience": 8, "partial_reject": True}]},
    {**TREE, "build": {**TREE["build"], "partial_dims": 2}, "search": [{"partial_reject": True}]},
    {**TREE, "build": {**TREE["build"], "partial_dims": 2},
     "search": [{"patience": 8, "partial_reject": True, "exact_leaf_scan": True}]},
    {**TREE, "build": {**TREE["build"], "partial_dims": 2},
     "search": [{"patience": 8, "partial_reject": False, "partial_z": 2.0}]},
    {**TREE, "build": {**TREE["build"], "partial_dims": 2},
     "search": [{"patience": 8, "partial_reject": True, "partial_z": -1.0}]},
])
def test_invalid_parameters_fail(bfct_runner, tmp_path, config):
    syn = make_problem(tmp_path / "e")
    proc = run_runner(bfct_runner, syn, tmp_path / "out", config)
    assert proc.returncode != 0
    assert json.loads((tmp_path / "out/summary.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("section,key,value", [
    ("build", "default_bins", 64),
    ("build", "default_binning", "quantile"),
    ("build", "attribute_bins", {"price": 10}),
    ("build", "attribute_binning", {"price": "quantile"}),
    ("build", "attribute_label_storage", {"tag": "lists"}),
    ("build", "label_prior", "frequency"),
    ("build", "rotation", "auto"),
    ("build", "partial_dims", 0),
    ("build", "split_factor", 1.5),
    ("search", "patience_row_exp", 0.3),
    ("search", "exact_leaf_scan", True),
    ("search", "partial_reject", "auto"),
    ("search", "partial_z", 2.0),
    ("search", "ef_search", 64),
    ("search", "search_mode", "hybrid"),
])
def test_keys_outside_their_place_are_unknown(bfct_runner, tmp_path, section, key, value):
    """A key that belongs elsewhere (in the attribute maps or experimental) or
    nowhere, written at the top of its section, is an unknown key there."""
    syn = make_problem(tmp_path / "e")
    config = bfct_layout(ONE_LEAF)
    if section == "build":
        config["build"][key] = value
    else:
        config["search"][0][key] = value
    proc = run_runner(bfct_runner, syn, tmp_path / "out", config, layout=False)
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert f"{section}: unknown key {key}" in summary["error"]


@pytest.mark.parametrize("build,search,message", [
    ({"attributes": ["price"]}, {}, "build.attributes must map"),
    ({"attributes": {"nothing": {"bins": 10}}}, {}, "nothing is not an attribute"),
    ({"attributes": {"price": {"label_storage": "lists"}}}, {}, "build.attributes.price: unknown key label_storage"),
    ({"attributes": {"price": {"label_prior": "frequency"}}}, {}, "build.attributes.price: unknown key label_prior"),
    ({"attributes": {"tag": {"binning": "quantile"}}}, {}, "build.attributes.tag: unknown key binning"),
    ({"attributes": {"tag": {"label_prior": "zipf"}}}, {}, "build.attributes.tag.label_prior must be"),
    ({"attribute_defaults": {"bins": 64, "label_storage": "lists"}}, {}, "build.attribute_defaults: unknown key"),
    ({"experimental": {"rotation_sed": 1}}, {}, "build.experimental: unknown key rotation_sed"),
    ({"experimental": "auto"}, {}, "build.experimental must be an object"),
    ({}, {"patience": 4, "experimental": {"ef_serch": 64}}, "search.experimental: unknown key ef_serch"),
])
def test_attribute_maps_and_experimental_are_checked(bfct_runner, tmp_path, build, search, message):
    """build.attributes takes bins and binning for a numeric attribute, bins, label_storage and
    label_prior for a label attribute; experimental takes only the research keys of its section."""
    syn = make_problem(tmp_path / "e")
    config = {"name": "bfct", "build": {"max_leaf_size": 1000, **build}, "search": [search]}
    proc = run_runner(bfct_runner, syn, tmp_path / "out", config, layout=False)
    assert proc.returncode != 0
    assert message in json.loads((tmp_path / "out/summary.json").read_text())["error"]


def test_label_prior_is_set_per_label_attribute(bfct_runner, tmp_path):
    """build.attributes.<label>.label_prior reaches that attribute's label bins (index_info.json)."""
    syn = make_problem(tmp_path / "e")
    config = {**TREE, "build": {**bfct_layout(TREE)["build"],
                                "attributes": {"price": {"bins": 50}, "score": {"bins": 20},
                                               "tag": {"bins": 3, "label_prior": "frequency"}}},
              "search": [{"patience": 4}]}
    idx = tmp_path / "idx"
    proc = run_runner(bfct_runner, syn, tmp_path / "out", config, "--index-out", str(idx), layout=False)
    assert proc.returncode == 0, proc.stderr
    attrs = {a["name"]: a for a in json.loads((idx / "index_info.json").read_text())["schema"]}
    assert attrs["tag"]["bins"] == 3 and attrs["tag"]["label_prior"] == "frequency"


@pytest.mark.parametrize("change,key", [({"K": 1}, "build.K"),
                                        ({"split_factor": 0.5}, "build.experimental.split_factor"),
                                        ({"split_factor": 0.0}, "build.experimental.split_factor")])
def test_tree_parameters_outside_bfcts_range_fail_in_the_runner(bfct_runner, tmp_path, change, key):
    """K = 1 and a split_factor below 1, which BFCT rejects, fail while the
    runner reads the parameters, before any index is built or loaded."""
    syn = make_problem(tmp_path / "e")
    config = {**TREE, "build": {**TREE["build"], **change}}
    proc = run_runner(bfct_runner, syn, tmp_path / "out", config)
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and key in summary["error"]


def test_version(bfct_runner):
    info = json.loads(subprocess.run([str(bfct_runner), "--version"], capture_output=True, text=True,
                                     check=True).stdout)
    assert info["name"] == "bfct" and len(info["index_version"]) == 16
    assert info["capabilities"]["save_index"] is True
    assert info["build"]["faiss_opt_level"] == "dd" and info["build"]["profile_phases"] is False
    assert info["index_env"]["blas"]["library"] and info["index_env"]["simd_level"]
    assert len(info["build"]["target_hash"]) == 64
    # The inner-product tree of the build: BFCT's own unless BFCT_IP_TREE was set (studies/ip_design).
    assert info["build"]["ip_tree"] in ("capped", "spherical", "l2")


def test_version_reports_the_defaults_the_runner_uses(bfct_runner, tmp_path):
    """--version's defaults are BFCT's defaults, in the run.json
    layout: a config without the keys builds the index they describe."""
    defaults = json.loads(subprocess.run([str(bfct_runner), "--version"], capture_output=True, text=True,
                                         check=True).stdout)["defaults"]
    build, search = defaults["build"], defaults["search"]
    assert set(build) == {"K", "max_leaf_size", "leaf_codec", "kmeans_algo", "kmeans_niter",
                          "attribute_defaults", "build_threads", "experimental"}
    assert set(search) == {"beam_width", "patience", "stop_gamma", "patience_row_ref", "rerank_k",
                           "ip_score_coef", "experimental"}
    assert {k: build[k] for k in ("K", "max_leaf_size", "leaf_codec", "kmeans_algo", "kmeans_niter",
                                  "build_threads")} == {"K": 16, "max_leaf_size": 1024, "leaf_codec": "sq8",
                                                        "kmeans_algo": "emeans", "kmeans_niter": "auto",
                                                        "build_threads": 0}
    assert build["attribute_defaults"] == {"bins": 8192, "binning": "quantile"}
    assert build["experimental"]["rotation"] == "auto" and build["experimental"]["partial_dims"] == "auto"
    assert search["patience"] is None and search["stop_gamma"] == "auto" and search["rerank_k"] == "2 * top_k"
    assert {k: search[k] for k in ("beam_width", "patience_row_ref", "ip_score_coef")} == {
        "beam_width": 32, "patience_row_ref": 16, "ip_score_coef": 0.7}
    assert search["experimental"]["stopping"] == "patience" and search["experimental"]["ef_search"] == "max(top_k, 64)"
    syn = make_problem(tmp_path / "e")
    config = tmp_path / "empty.json"
    config.write_text(json.dumps({"name": "bfct", "build": {}, "search": [{"patience": 4}]}))
    proc = subprocess.run([str(bfct_runner), "--index-key", "--problem", str(syn.root), "--config", str(config)],
                          check=True, capture_output=True, text=True)
    key = json.loads(proc.stdout)["index_key"]
    # e-means's 10 epochs; 4 dimensions are below the partial norms' 256, so
    # rotation and partial_dims auto resolve to none.
    assert key["index_params"] == {"K": 16, "max_leaf_size": 1024, "leaf_codec": "sq8", "kmeans_niter": 10,
                                   "kmeans_algo": "emeans"}
    numeric = [a for a in key["schema"] if a["kind"] == "numeric"]
    assert numeric and all(a["bins"] == 8192 and a.get("binning") == "quantile" for a in numeric)


def test_lloyd_without_kmeans_niter_runs_30_iterations(bfct_runner, tmp_path):
    """kmeans_niter left out is the algorithm's default: 30 iterations of Lloyd."""
    syn = make_problem(tmp_path / "e")
    config = tmp_path / "lloyd.json"
    config.write_text(json.dumps({"name": "bfct", "build": {"kmeans_algo": "lloyd"}, "search": [{"patience": 4}]}))
    proc = subprocess.run([str(bfct_runner), "--index-key", "--problem", str(syn.root), "--config", str(config)],
                          check=True, capture_output=True, text=True)
    params = json.loads(proc.stdout)["index_key"]["index_params"]
    assert params["kmeans_niter"] == 30 and "kmeans_algo" not in params


@pytest.mark.parametrize("search,message", [
    ({}, "search.patience is required"),
    ({"patience": 0}, "search.patience"),
    ({"patience": 4, "rerank_k": 0}, "search.rerank_k"),
    ({"patience": 4, "stop_gamma": "off"}, "search.stop_gamma must be a number >= 0 or auto"),
    ({"patience": 4, "experimental": {"ef_search": 64}}, "experimental.ef_search has no effect with the patience rule"),
    ({"experimental": {"stopping": "ef_search"}, "patience": 4}, "search.patience has no effect"),
    ({"experimental": {"stopping": "ef_search"}, "stop_gamma": 1.75}, "search.stop_gamma has no effect"),
    ({"experimental": {"stopping": "ef_search"}, "patience_row_ref": 16}, "search.patience_row_ref has no effect"),
    ({"experimental": {"stopping": "ef_search"}, "rerank_k": 20}, "search.rerank_k has no effect"),
    ({"experimental": {"stopping": "best"}}, "search.experimental.stopping must be patience or ef_search"),
])
def test_search_rules_fail_on_missing_or_unused_keys(bfct_runner, tmp_path, search, message):
    """The patience is required with the patience rule (the default); a key the
    search would ignore fails instead of being silently dropped."""
    syn = make_problem(tmp_path / "e")
    config = {"name": "bfct", "build": {"max_leaf_size": 1000}, "search": [search]}
    proc = run_runner(bfct_runner, syn, tmp_path / "out", config, layout=False)
    assert proc.returncode != 0
    assert message in json.loads((tmp_path / "out/summary.json").read_text())["error"]


def test_rerank_k_fails_without_the_sq8_scan(bfct_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    config = {"name": "bfct", "build": {"max_leaf_size": 1000, "leaf_codec": "none"},
              "search": [{"patience": 4, "rerank_k": 20}]}
    proc = run_runner(bfct_runner, syn, tmp_path / "out", config, layout=False)
    assert proc.returncode != 0
    assert "search.rerank_k has no effect without the SQ8 leaf scan" in \
        json.loads((tmp_path / "out/summary.json").read_text())["error"]


def test_summary_holds_the_resolved_parameters(bfct_runner, tmp_path):
    """summary.json's resolved_params: every value the run used, BFCT's defaults
    resolved (stop_gamma auto is 1.75 with l2, rerank_k 2 * top_k). "auto", the
    rule --version reports, is accepted where it stands for a default; the
    exponent of the stale-leaf weight is recorded only with the weight."""
    syn = make_problem(tmp_path / "e")
    config = {"name": "bfct", "build": {"max_leaf_size": 1000, "build_threads": 2, "kmeans_niter": "auto"},
              "search": [{"patience": 4}, {"patience": 8, "stop_gamma": 0, "rerank_k": 7},
                         {"experimental": {"stopping": "ef_search"}},
                         {"patience": 8, "patience_row_ref": 0, "experimental": {"partial_z": "auto"}}]}
    proc = run_runner(bfct_runner, syn, tmp_path / "out", config, layout=False)
    assert proc.returncode == 0, proc.stderr
    resolved = json.loads((tmp_path / "out/summary.json").read_text())["resolved_params"]
    assert resolved["build"] == {"K": 16, "max_leaf_size": 1000, "leaf_codec": "sq8", "kmeans_niter": 10,
                                 "kmeans_algo": "emeans", "rotation": "none", "partial_dims": 0,
                                 "build_threads": 2}
    top_k = syn.top_k
    common = {"beam_width": 32, "exact_leaf_scan": False, "partial_reject": False}
    assert resolved["search"] == [
        {**common, "stopping": "patience", "patience": 4, "stop_gamma": 1.75, "patience_row_ref": 16.0,
         "patience_row_exp": 0.3, "rerank_k": 2 * top_k},
        {**common, "stopping": "patience", "patience": 8, "stop_gamma": 0.0, "patience_row_ref": 16.0,
         "patience_row_exp": 0.3, "rerank_k": 7},
        {**common, "stopping": "ef_search", "ef_search": max(top_k, 64)},
        {**common, "stopping": "patience", "patience": 8, "stop_gamma": 1.75, "patience_row_ref": 0.0,
         "rerank_k": 2 * top_k},
    ]


def test_run_script_index_cache(bfct_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    config = tmp_path / "bfct.json"
    config.write_text(json.dumps(bfct_layout(TREE)))
    cache = tmp_path / "cache"
    args = (bfct_runner, syn.root, syn.base_path, syn.query_path, config)
    quiet = {"sha_cache": None, "index_cache": cache, "log": lambda *_: None}

    assert run(*args, tmp_path / "runs/a", **quiet)["status"] == "ok"
    info_a = json.loads((tmp_path / "runs/a/run_info.json").read_text())
    assert info_a["index_cache"]["state"] == "stored"
    entry = Path(info_a["index_cache"]["entry"])
    cache_json = json.loads((entry / "cache.json").read_text())
    assert cache_json["key"] == info_a["index_cache"]["key"]
    assert cache_json["key_inputs"]["build_params"] == bfct_layout(TREE)["build"]
    assert cache_json["build_peak_rss_bytes"] > 0
    assert not list(entry.parent.glob(".*")), "temporary entries must be moved or removed"

    assert run(*args, tmp_path / "runs/b", **quiet)["status"] == "ok"
    info_b = json.loads((tmp_path / "runs/b/run_info.json").read_text())
    assert info_b["index_cache"] == {**info_a["index_cache"], "state": "hit"}
    assert "--index-in" in info_b["command"]
    summary_b = json.loads((tmp_path / "runs/b/summary.json").read_text())
    assert summary_b["index_source"] == "loaded" and summary_b["build_time_sec"] == cache_json["build_time_sec"]
    for cp in syn.gt:
        assert np.array_equal(np.load(tmp_path / f"runs/a/search/{cp}/0/ids.npy"),
                              np.load(tmp_path / f"runs/b/search/{cp}/0/ids.npy"))

    # Other build parameters make another entry.
    other = tmp_path / "other.json"
    other.write_text(json.dumps(bfct_layout({**TREE, "build": {**TREE["build"], "K": 3}})))
    assert run(bfct_runner, syn.root, syn.base_path, syn.query_path, other, tmp_path / "runs/c", **quiet)["status"] == "ok"
    assert json.loads((tmp_path / "runs/c/run_info.json").read_text())["index_cache"]["state"] == "stored"
    assert len([p for p in (cache / "bfct").iterdir() if not p.name.startswith(".")]) == 2


def test_failed_run_stores_no_cache_entry(bfct_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    config = tmp_path / "bad.json"
    # Fails while checking the search parameters, before the index is saved.
    config.write_text(json.dumps(bfct_layout({**TREE, "search": [{"ef": 1}]})))
    cache = tmp_path / "cache"
    assert run(bfct_runner, syn.root, syn.base_path, syn.query_path, config, tmp_path / "runs/a",
               sha_cache=None, index_cache=cache, log=lambda *_: None)["status"] == "failed"
    assert not [p for p in (cache / "bfct").iterdir()]


# ---------------------------------------------------------------------------
# Dynamic problems (generated with the configs of test_dynamic.py)

# The generated problems have 2000 IDs and the attributes tag, price and score.
DYNAMIC_TREE = {**TREE, "build": {**TREE["build"], "max_leaf_size": 64}}


def run_dynamic(bfct_runner, tmp_path, ground_truth_tool, operation, config, name="bfct", cfg=None, **run_args):
    exp_dir = tmp_path / f"exp_{operation}"
    if not exp_dir.exists():
        gen(tmp_path, ground_truth_tool, cfg or dynamic_config(operation), name=exp_dir.name)
    base_path, query_path = tmp_path / "data_fvecs/base.fvecs", tmp_path / "data_fvecs/query.fvecs"
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(bfct_layout(config)))
    out = tmp_path / f"runs/{name}"
    assert run(bfct_runner, exp_dir, base_path, query_path, path, out, sha_cache=None, log=lambda *_: None,
               **run_args)["status"] == "ok", (out / "runner.log").read_text()
    return Problem(exp_dir), out


@pytest.mark.parametrize("operation", ["insert", "delete", "update_attr"])
@pytest.mark.parametrize("execution", ["single", "batch"])
def test_bfct_follows_the_updates(bfct_runner, ground_truth_tool, tmp_path, operation, execution):
    a, b = DYNAMIC_TREE["search"]
    # Search sets A, B, A at every checkpoint: the contract test after updates.
    config = {**DYNAMIC_TREE, "search": [a, b, a], "update": {"execution": execution}}
    exp, out = run_dynamic(bfct_runner, tmp_path, ground_truth_tool, operation, config)
    all_ids = np.arange(exp.dataset["base"]["count"])
    for op, live, attrs in replay_states(exp):
        cp = op["checkpoint"]
        conds = exp.conditions(op["workload"])
        ids = [np.load(out / f"search/{cp}/{k}/ids.npy") for k in range(3)]
        assert np.array_equal(ids[0], ids[2])
        for j, q in enumerate(exp.query_rows(cp)):
            got = ids[0][j][ids[0][j] >= 0]
            mask = conds[q].matches(all_ids, exp.predicates, attrs) & live
            assert np.all(mask[got]), f"{cp}: an ID that is deleted or does not match the current condition"
    rows = evaluate(exp.root, [out], tmp_path / "res")
    # The exhaustive search set finds the ground truth at every stage.
    assert all(r["recall_tie"] == 1.0 for r in rows if '"exact_leaf_scan":true' in r["search_params"])
    check_memory_fields(json.loads((out / "summary.json").read_text()), static=False)
    for op in exp.update_ops:
        summary = json.loads((out / f"updates/{op['op_id']}/summary.json").read_text())
        assert summary["execution"] == execution and summary["stats"]["index_size_bytes"] > 0
        n_samples = op["count"] if execution == "single" else 1
        assert np.load(out / f"updates/{op['op_id']}/seconds.npy").shape == (n_samples,)


def test_bfct_insert_splits_leaves(bfct_runner, ground_truth_tool, tmp_path):
    # 40% of the IDs are inserted into a tree of 16-row leaves: the leaves split.
    exp, out = run_dynamic(bfct_runner, tmp_path, ground_truth_tool, "insert", TREE)
    built = json.loads((out / "summary.json").read_text())["index_stats"]["leaf_nodes"]
    leaves = [json.loads((out / f"updates/{op['op_id']}/summary.json").read_text())["stats"]["leaf_nodes"]
              for op in exp.update_ops]
    assert leaves == sorted(leaves) and built < leaves[0] < leaves[-1]
    rows = evaluate(exp.root, [out], tmp_path / "res")
    assert all(r["recall_tie"] == 1.0 for r in rows if '"exact_leaf_scan":true' in r["search_params"])


def test_bfct_dynamic_with_a_cached_index(bfct_runner, ground_truth_tool, tmp_path):
    cache = tmp_path / "cache"
    exp, a = run_dynamic(bfct_runner, tmp_path, ground_truth_tool, "insert", DYNAMIC_TREE, name="a", index_cache=cache)
    _, b = run_dynamic(bfct_runner, tmp_path, ground_truth_tool, "insert", DYNAMIC_TREE, name="b", index_cache=cache)
    assert json.loads((b / "run_info.json").read_text())["index_cache"]["state"] == "hit"
    for op in exp.search_ops:
        for k in (0, 1):
            assert np.array_equal(np.load(a / f"search/{op['checkpoint']}/{k}/ids.npy"),
                                  np.load(b / f"search/{op['checkpoint']}/{k}/ids.npy"))


def test_bfct_mutation_only(bfct_runner, ground_truth_tool, tmp_path):
    cfg = mutation_only(dynamic_config("update_attr"))
    exp, out = run_dynamic(bfct_runner, tmp_path, ground_truth_tool, "update_attr", {**DYNAMIC_TREE, "search": []},
                           cfg=cfg)
    assert not (out / "search").exists() and len(exp.update_ops) == len(list((out / "updates").iterdir()))


def test_failed_save_is_reported(bfct_runner, tmp_path):
    syn = make_problem(tmp_path / "e")
    check_failed_save(lambda out, idx: run_runner(bfct_runner, syn, out, TREE, "--index-out", str(idx)),
                      tmp_path, "index.bfct")
