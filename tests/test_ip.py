"""Tests of the inner-product metric.

The ground truth and the exact runner are compared with independent NumPy
computations. The method runners are run on vectors of very different norms,
where the inner product and L2 rank differently, so a method left on L2 fails.
Their tests are skipped as those of test_<method>_runner.py are.
"""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bfct_bench.evaluate import evaluate
from bfct_bench.generate import generate
from bfct_bench.problem import Problem
from bfct_layout import bfct_layout
from synthetic import (
    brute_force,
    brute_force_boundary,
    brute_force_ties,
    make_problem,
    write_vectors,
)
from test_acorn_runner import acorn_runner  # noqa: F401
from test_bfct_runner import bfct_runner, run_runner  # noqa: F401
from test_curator_runner import curator_runner  # noqa: F401
from test_digra_runner import digra_runner  # noqa: F401
from test_ema_runner import ema_runner  # noqa: F401
from test_faiss_runner import faiss_runner  # noqa: F401
from test_generate import write_config
from test_hnswlib_runner import hnswlib_runner  # noqa: F401
from test_irangegraph_runner import irangegraph_runner  # noqa: F401

CONFIG = {
    "name": "ip_test",
    "seed": 3,
    "dataset": {"name": "synthetic", "metric": "ip"},
    "top_k": 10,
    "attributes": [{"name": "price", "kind": "numeric", "dtype": "int32", "distribution": "uniform",
                    "min": 0, "max": 9999}],
    "predicates": [{"id": "A", "attribute": "price"}],
    "selectivities": [0.5, 0.1],
}

# Build parameters and the name of the search parameter of each method. The
# large search value visits most of the matching vectors of these small problems.
LARGE_EF = 1500
METHODS = {
    "hnswlib": ({"M": 16, "ef_construction": 100}, "ef_search"),
    "faiss": ({"M": 16, "ef_construction": 100}, "ef_search"),
    "acorn": ({"M": 16, "gamma": 4, "M_beta": 32}, "ef_search"),
    "ema": ({"M": 16, "ef_construction": 100, "ft_bits": 64}, "ef"),
    "irangegraph": ({"M": 16, "ef_construction": 100}, "ef_search"),
    "digra": ({"M": 16, "ef_construction": 100}, "ef_search"),
    "bfct": ({"K": 4, "max_leaf_size": 32, "kmeans_niter": 10}, "patience"),
}
# iRangeGraph has no updates.
DYNAMIC_METHODS = [m for m in METHODS if m != "irangegraph"]


def write_dataset(root: Path, n: int = 3000, nq: int = 30, dim: int = 16) -> tuple[Path, Path, np.ndarray, np.ndarray]:
    """Gaussian vectors scaled by a wide range of norms, in both signs."""

    rng = np.random.default_rng(11)
    base = rng.standard_normal((n, dim)) * np.exp(rng.normal(0.0, 1.0, size=(n, 1)))
    queries = rng.standard_normal((nq, dim)) * np.exp(rng.normal(0.0, 0.5, size=(nq, 1)))
    root.mkdir(parents=True, exist_ok=True)
    base, queries = base.astype(np.float32), queries.astype(np.float32)
    write_vectors(root / "base.fvecs", base, "fvecs")
    write_vectors(root / "query.fvecs", queries, "fvecs")
    return root / "base.fvecs", root / "query.fvecs", base, queries


def generated(tmp: Path, tool: Path, cfg: dict, name: str = "exp") -> SimpleNamespace:
    base_path, query_path, base, queries = write_dataset(tmp / "data")
    root = generate(write_config(tmp / f"{name}.yaml", cfg), base_path, query_path, tmp / name, tool, threads=2,
                    sha_cache=None, log=lambda _: None)
    return SimpleNamespace(root=root, base_path=base_path, query_path=query_path, base=base, queries=queries)


@pytest.fixture(scope="module")
def static_problem(tmp_path_factory, ground_truth_tool) -> SimpleNamespace:
    return generated(tmp_path_factory.mktemp("ip_static"), ground_truth_tool, CONFIG)


def reference_ip(rows: np.ndarray, query: np.ndarray) -> np.ndarray:
    """The distance of float32 vectors as the format defines it, written with explicit lanes."""

    products = rows.astype(np.float64) * query.astype(np.float64)
    acc = np.zeros((rows.shape[0], 8))
    for j in range(rows.shape[1]):
        acc[:, j % 8] += products[:, j]
    total = np.zeros(rows.shape[0])
    for lane in range(8):
        total += acc[:, lane]
    return -total


def checkpoint_mask(root: Path, workload: str, row: int, price: np.ndarray) -> np.ndarray:
    lines = (root / f"workloads/{workload}/filters.jsonl").read_text(encoding="utf-8").splitlines()
    low, high = json.loads(lines[row])["A"]["intervals"][0]
    return (price >= low) & (price <= high)


# ---------------------------------------------------------------------------
# Ground truth and the exact runner


def test_ground_truth_is_the_largest_inner_products(static_problem):
    p = static_problem
    price = np.load(p.root / "attributes/price.npy")
    exp = Problem(p.root)
    searches = [op for op in exp.ops if op["op"] == "search"]
    assert len(searches) == 2
    for op in searches:
        gt = np.load(p.root / f"checkpoints/{op['checkpoint']}/gt.npy")
        for row in range(p.queries.shape[0]):
            mask = checkpoint_mask(p.root, op["workload"], row, price)
            ids = np.flatnonzero(mask)
            dist = reference_ip(p.base[ids], p.queries[row])
            assert np.array_equal(gt[row], ids[np.lexsort((ids, dist))[:10]])


def test_ip_and_l2_rank_differently_on_these_vectors(tmp_path, static_problem, ground_truth_tool):
    """Otherwise the method tests below could not tell the two metrics apart."""

    l2 = generated(tmp_path, ground_truth_tool, {**CONFIG, "dataset": {"name": "synthetic", "metric": "l2"}})
    ip_exp, l2_exp = Problem(static_problem.root), Problem(l2.root)
    assert ip_exp.ops[0]["input_digest"] != l2_exp.ops[0]["input_digest"]  # no shared index cache entry
    checkpoint = next(op["checkpoint"] for op in ip_exp.ops if op["op"] == "search")
    ip_gt = np.load(static_problem.root / f"checkpoints/{checkpoint}/gt.npy")
    l2_gt = np.load(l2.root / f"checkpoints/{checkpoint}/gt.npy")
    overlap = np.mean([np.intersect1d(a, b).size / a.size for a, b in zip(ip_gt, l2_gt)])
    assert overlap < 0.5


@pytest.mark.parametrize("fmt", ["fvecs", "u8bin"])
def test_ties_of_the_ground_truth_tool(tmp_path, ground_truth_tool, fmt):
    """Few distinct integer values, so many inner products tie; compared in exact integers."""

    rng = np.random.default_rng(5)
    dtype = "uint8" if fmt == "u8bin" else "float32"
    base = rng.integers(0, 3, size=(2000, 4)).astype(dtype)
    queries = rng.integers(0, 3, size=(20, 4)).astype(dtype)
    write_vectors(tmp_path / f"base.{fmt}", base, fmt)
    write_vectors(tmp_path / f"query.{fmt}", queries, fmt)
    root = generate(write_config(tmp_path / "c.yaml", {**CONFIG, "selectivities": [0.5]}), tmp_path / f"base.{fmt}",
                    tmp_path / f"query.{fmt}", tmp_path / "exp", ground_truth_tool, threads=2, sha_cache=None,
                    log=lambda _: None)
    exp = Problem(root)
    op = next(o for o in exp.ops if o["op"] == "search")
    cp = root / f"checkpoints/{op['checkpoint']}"
    gt = np.load(cp / "gt.npy")
    offsets, tie_ids, boundary = (np.load(cp / f"{n}.npy") for n in ("gt_ties.offsets", "gt_ties.ids", "gt_boundary"))
    price = np.load(root / "attributes/price.npy")
    assert tie_ids.size > 0
    for row in range(queries.shape[0]):
        mask = checkpoint_mask(root, op["workload"], row, price)
        want_ties = brute_force_ties(base, queries[row], mask, gt[row], "ip")
        assert np.array_equal(tie_ids[offsets[row]:offsets[row + 1]], want_ties)
        assert boundary[row] == brute_force_boundary(base, queries[row], gt[row], "ip")
        # (distance, ID) is a total order, so the row itself is determined.
        want = brute_force(base, queries[row], mask, 10, "ip")
        assert np.array_equal(gt[row], want)


@pytest.mark.parametrize("fmt,permute", [("fvecs", False), ("fvecs", True), ("u8bin", False)])
def test_exact_runner_returns_the_ground_truth(exact_runner, tmp_path, fmt, permute):
    syn = make_problem(tmp_path / "e", fmt=fmt, permute=permute, metric="ip")
    proc = run_runner(exact_runner, syn, tmp_path / "out", {"name": "exact", "build": {}, "search": [{}]})
    assert proc.returncode == 0, proc.stderr
    for cp, gt in syn.gt.items():
        assert np.array_equal(np.load(tmp_path / f"out/search/{cp}/0/ids.npy"), gt)
    rows = evaluate(syn.root, [tmp_path / "out"], tmp_path / "res")
    assert all(r["recall"] == 1.0 and r["recall_tie"] == 1.0 for r in rows)


def test_a_metric_the_format_does_not_define_fails(exact_runner, tmp_path):
    syn = make_problem(tmp_path / "e", metric="ip")
    manifest = json.loads((syn.root / "manifest.json").read_text())
    manifest["dataset"]["metric"] = "cosine"
    (syn.root / "manifest.json").write_text(json.dumps(manifest))
    proc = run_runner(exact_runner, syn, tmp_path / "out", {"name": "exact", "build": {}, "search": [{}]})
    assert proc.returncode != 0
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and "cosine" in summary["error"]


# ---------------------------------------------------------------------------
# Methods


def config(method: str, values: list[int], **update) -> dict:
    build, param = METHODS[method]
    return {"name": method, "build": {**build, "build_threads": 1}, "search": [{param: v} for v in values],
            "update": update}


def ids_of(out: Path, checkpoint: str, k: int) -> np.ndarray:
    return np.load(out / f"search/{checkpoint}/{k}/ids.npy")


@pytest.mark.parametrize("method", list(METHODS))
def test_method_finds_the_largest_inner_products(request, tmp_path, static_problem, method):
    runner = request.getfixturevalue(f"{method}_runner")
    p = static_problem
    out = tmp_path / "out"
    index = tmp_path / "index"
    # A, B, A: a search must not change the index state.
    proc = run_runner(runner, p, out, config(method, [50, LARGE_EF, 50]), "--index-out", str(index))
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "ok", summary["error"]
    assert "ip" in summary["runner"]["capabilities"]["metrics"]

    rows = evaluate(p.root, [out], tmp_path / "res")
    assert all(r["status"] == "ok" and r["invalid_ids"] == 0 for r in rows)
    # The large search value gives the best recall of each workload.
    best = {}
    for r in rows:
        best[r["workload_id"]] = max(best.get(r["workload_id"], 0.0), float(r["recall_tie"]))
    assert len(best) == 2 and all(v >= 0.9 for v in best.values()), best

    exp = Problem(p.root)
    checkpoints = [op["checkpoint"] for op in exp.ops if op["op"] == "search"]
    for cp in checkpoints:
        assert np.array_equal(ids_of(out, cp, 0), ids_of(out, cp, 2))

    # A loaded index keeps the metric: the same IDs as the built one.
    loaded = tmp_path / "loaded"
    proc = run_runner(runner, p, loaded, config(method, [50, LARGE_EF, 50]), "--index-in", str(index))
    assert proc.returncode == 0, proc.stderr
    for cp in checkpoints:
        for k in range(3):
            assert np.array_equal(ids_of(out, cp, k), ids_of(loaded, cp, k))


@pytest.mark.parametrize("method", DYNAMIC_METHODS)
@pytest.mark.parametrize("operation", ["insert", "delete"])
def test_updates_keep_the_metric(request, tmp_path, ground_truth_tool, method, operation):
    runner = request.getfixturevalue(f"{method}_runner")
    cfg = copy.deepcopy(CONFIG)
    cfg["dynamic"] = {"operation": operation, "steps": 2, "final_ratio": 0.3}
    p = generated(tmp_path, ground_truth_tool, cfg)
    out = tmp_path / "out"
    proc = run_runner(runner, p, out, config(method, [LARGE_EF], execution="batch"))
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "ok", summary["error"]
    rows = evaluate(p.root, [out], tmp_path / "res")
    assert all(r["invalid_ids"] == 0 for r in rows)
    assert min(float(r["recall_tie"]) for r in rows) >= 0.85


def test_curator_without_the_inner_product_reports_unsupported(request, tmp_path):
    runner = request.getfixturevalue("curator_runner")
    syn = make_problem(tmp_path / "e", metric="ip")
    run = {"name": "curator", "build": {"nlist": 4, "max_leaf_size": 64}, "search": [{"search_ef": 20}]}
    out = tmp_path / "out"
    proc = run_runner(runner, syn, out, run)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "unsupported" and "metric ip" in summary["error"]
    assert summary["runner"]["capabilities"]["metrics"] == ["l2"]
    # The run script asks for the index key first, and gets the same answer.
    key = subprocess.run([str(runner), "--index-key", "--problem", str(syn.root), "--config",
                          str(tmp_path / "out.json")], check=False, capture_output=True, text=True)
    assert key.returncode == 0 and json.loads(key.stdout)["status"] == "unsupported"


@pytest.fixture
def bfct(request):
    """The BFCT runner, under a name that does not shadow the imported fixture."""

    return request.getfixturevalue("bfct_runner")


def bfct_run(tmp_path, build=None, search=None):
    return {"name": "bfct", "build": {"K": 4, "max_leaf_size": 32, "kmeans_niter": 10, **(build or {})},
            "search": [{"patience": 50, **(search or {})}]}


def test_bfct_score_coefficient_is_a_search_parameter(bfct, tmp_path, static_problem):
    p = static_problem
    index = tmp_path / "index"
    a0 = tmp_path / "a0"
    run = bfct_run(tmp_path)
    run["search"] = [{"patience": 5, "beam_width": 2, "ip_score_coef": c} for c in (0.0, 0.5, 5.0)]
    proc = run_runner(bfct, p, a0, run, "--index-out", str(index))
    assert proc.returncode == 0, proc.stderr
    assert json.loads((a0 / "summary.json").read_text())["status"] == "ok"
    exp = Problem(p.root)
    cp = next(op["checkpoint"] for op in exp.ops if op["op"] == "search")
    # The coefficient changes the visit order, without a build.
    assert not np.array_equal(ids_of(a0, cp, 0), ids_of(a0, cp, 2))
    # Omitting it is the default 0.5.
    run["search"] = [{"patience": 5, "beam_width": 2}]
    a1 = tmp_path / "a1"
    proc = run_runner(bfct, p, a1, run, "--index-in", str(index))
    assert proc.returncode == 0, proc.stderr
    assert np.array_equal(ids_of(a0, cp, 1), ids_of(a1, cp, 0))


def test_bfct_sample_ratio_is_part_of_the_index_key(bfct, tmp_path, static_problem):
    p = static_problem

    def key_of(name, build):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(bfct_layout(bfct_run(tmp_path, build), metric="ip")))
        out = subprocess.run([str(bfct), "--index-key", "--problem", str(p.root), "--config", str(path)],
                             check=True, capture_output=True, text=True)
        return json.loads(out.stdout)

    default = key_of("a", None)
    assert default["status"] == "ok"
    assert default == key_of("b", {"ip_sigma_sample_ratio": 0.01})
    assert default != key_of("c", {"ip_sigma_sample_ratio": 0.5})


@pytest.mark.parametrize("build,search,message", [
    ({"ip_sigma_sample_ratio": 0.0}, None, "ip_sigma_sample_ratio"),
    ({"ip_sigma_sample_ratio": 1.5}, None, "ip_sigma_sample_ratio"),
    (None, {"ip_score_coef": -1.0}, "ip_score_coef"),
    (None, {"stop_gamma": 2.0}, "stop_gamma"),
])
def test_bfct_rejects_invalid_inner_product_parameters(bfct, tmp_path, static_problem, build, search, message):
    out = tmp_path / "out"
    proc = run_runner(bfct, static_problem, out, bfct_run(tmp_path, build, search))
    assert proc.returncode != 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "failed" and message in summary["error"]


@pytest.mark.parametrize("build,search", [
    ({"ip_sigma_sample_ratio": 0.5}, None),
    (None, {"ip_score_coef": 0.5}),
])
def test_bfct_rejects_inner_product_parameters_with_l2(bfct, tmp_path, build, search):
    syn = make_problem(tmp_path / "e", metric="l2")
    out = tmp_path / "out"
    proc = run_runner(bfct, syn, out, bfct_run(tmp_path, build, search))
    assert proc.returncode != 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "failed" and "needs the metric ip" in summary["error"]


def update_summaries(out):
    return [json.loads(f.read_text()) for f in sorted((out / "updates").glob("*/summary.json"))]


def insert_problem(tmp_path, ground_truth_tool):
    cfg = copy.deepcopy(CONFIG)
    cfg["dynamic"] = {"operation": "insert", "steps": 2, "final_ratio": 0.3}
    return generated(tmp_path, ground_truth_tool, cfg)


def bfct_update_run(update=None, build=None):
    return {"name": "bfct", "build": {"K": 4, "max_leaf_size": 32, "kmeans_niter": 10, **(build or {})},
            "search": [{"patience": 50}], "update": {"execution": "single", **(update or {})}}


NO_REPAIR = {"ip_ceiling_rebuild_divisor": 0, "ip_sq8_range_divisor": 0}


def test_bfct_repairs_can_be_turned_off(bfct, tmp_path, ground_truth_tool):
    p = insert_problem(tmp_path, ground_truth_tool)
    out = tmp_path / "out"
    proc = run_runner(bfct, p, out, bfct_update_run(NO_REPAIR, {"leaf_codec": "sq8"}))
    assert proc.returncode == 0, proc.stderr
    assert json.loads((out / "summary.json").read_text())["status"] == "ok"
    last = update_summaries(out)[-1]["stats"]
    assert last["ip_subtree_rebuilds"] == 0 and last["ip_sq8_range_grows"] == 0
    # The entries the repairs would use are still counted.
    assert last["ip_entries_over_ceiling"] > 0 and last["ip_subtrees_over_ceiling"] > 0
    assert last["ip_sq8_clipped_entries"] > 0


@pytest.mark.parametrize("execution", ["single", "batch"])
def test_bfct_repairs_at_the_end_of_an_operation(bfct, tmp_path, ground_truth_tool, execution):
    p = insert_problem(tmp_path, ground_truth_tool)
    out = tmp_path / "out"
    update = {**NO_REPAIR, "execution": execution, "ip_rebuild_capped_subtrees_after_op": True,
              "ip_grow_sq8_range_after_op": True, "ip_refresh_sigma_after_op": True}
    proc = run_runner(bfct, p, out, bfct_update_run(update, {"leaf_codec": "sq8"}))
    assert proc.returncode == 0, proc.stderr
    assert json.loads((out / "summary.json").read_text())["status"] == "ok"
    last = update_summaries(out)[-1]["stats"]
    assert last["ip_entries_over_ceiling"] == 0 and last["ip_sq8_clipped_entries"] == 0
    assert last["ip_subtree_rebuilds"] > 0 and last["ip_sq8_range_grows"] > 0
    for op_dir in sorted((out / "updates").iterdir()):
        summary = json.loads((op_dir / "summary.json").read_text())
        seconds = np.load(op_dir / "seconds.npy")
        if execution == "single":
            # Once per operation: on its own, in the operation's time.
            assert summary["extra_seconds"] > 0
            assert summary["operation_seconds"] == pytest.approx(seconds.sum() + summary["extra_seconds"])
        else:
            assert summary["extra_seconds"] == 0
            assert seconds[0] * summary["count"] == pytest.approx(summary["operation_seconds"])
    rows = evaluate(p.root, [out], tmp_path / "res")
    assert all(r["invalid_ids"] == 0 for r in rows)


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_bfct_without_repairs_at_the_end_has_no_extra_time(bfct, tmp_path, ground_truth_tool, metric):
    cfg = copy.deepcopy(CONFIG)
    cfg["dataset"]["metric"] = metric
    cfg["dynamic"] = {"operation": "insert", "steps": 2, "final_ratio": 0.3}
    p = generated(tmp_path, ground_truth_tool, cfg)
    out = tmp_path / "out"
    proc = run_runner(bfct, p, out, bfct_update_run())
    assert proc.returncode == 0, proc.stderr
    for summary in update_summaries(out):
        assert summary["extra_seconds"] == 0
        # The fields of the inner product appear only with it.
        assert ("ip_subtree_rebuilds" in summary["stats"]) == (metric == "ip")


def test_bfct_update_settings_do_not_change_the_saved_index(bfct, tmp_path, ground_truth_tool):
    p = insert_problem(tmp_path, ground_truth_tool)
    update = {**NO_REPAIR, "ip_rebuild_capped_subtrees_after_op": True}
    sq8 = {"leaf_codec": "sq8"}

    def key_of(name, run):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(bfct_layout(run, metric="ip")))
        out = subprocess.run([str(bfct), "--index-key", "--problem", str(p.root), "--config", str(path)],
                             check=True, capture_output=True, text=True)
        return json.loads(out.stdout)

    assert key_of("a", bfct_update_run(None, sq8)) == key_of("b", bfct_update_run(update, sq8))
    plain, custom = tmp_path / "plain", tmp_path / "custom"
    for name, index, run in (("p", plain, bfct_update_run(None, sq8)), ("c", custom, bfct_update_run(update, sq8))):
        proc = run_runner(bfct, p, tmp_path / name, run, "--index-out", str(index))
        assert proc.returncode == 0, proc.stderr
    assert (plain / "index.bfct").read_bytes() == (custom / "index.bfct").read_bytes()
    # A loaded index takes the settings of the run that loads it.
    loaded = tmp_path / "loaded"
    proc = run_runner(bfct, p, loaded, bfct_update_run(NO_REPAIR, sq8), "--index-in", str(plain))
    assert proc.returncode == 0, proc.stderr
    assert update_summaries(loaded)[-1]["stats"]["ip_subtree_rebuilds"] == 0


@pytest.mark.parametrize("update,build,message", [
    ({"ip_ceiling_rebuild_divisor": -1}, None, "ip_ceiling_rebuild_divisor"),
    ({"ip_ceiling_rebuild_min_entries": -1}, None, "ip_ceiling_rebuild_min_entries"),
    ({"ip_ceiling_rebuild_divisor": 1.5}, None, "ip_ceiling_rebuild_divisor"),
    ({"ip_rebuild_capped_subtrees_after_op": 1}, None, "ip_rebuild_capped_subtrees_after_op"),
    ({"ip_refresh_sigma_after_op": "yes"}, None, "ip_refresh_sigma_after_op"),
    ({"ip_sq8_range_divisor": -1}, {"leaf_codec": "sq8"}, "ip_sq8_range_divisor"),
    ({"ip_sq8_range_min_entries": -1}, {"leaf_codec": "sq8"}, "ip_sq8_range_min_entries"),
    ({"ip_grow_sq8_range_after_op": 1}, {"leaf_codec": "sq8"}, "ip_grow_sq8_range_after_op"),
    ({"ip_sq8_range_divisor": 8}, None, "needs leaf_codec sq8"),
    ({"ip_grow_sq8_range_after_op": True}, None, "needs leaf_codec sq8"),
    ({"unknown": 1}, None, "unknown"),
])
def test_bfct_rejects_invalid_update_parameters(bfct, tmp_path, static_problem, update, build, message):
    out = tmp_path / "out"
    proc = run_runner(bfct, static_problem, out, bfct_update_run(update, build))
    assert proc.returncode != 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "failed" and message in summary["error"]


@pytest.mark.parametrize("key,value", [
    ("ip_ceiling_rebuild_divisor", 8),
    ("ip_ceiling_rebuild_min_entries", 8),
    ("ip_sq8_range_divisor", 8),
    ("ip_sq8_range_min_entries", 8),
    ("ip_rebuild_capped_subtrees_after_op", True),
    ("ip_grow_sq8_range_after_op", True),
    ("ip_refresh_sigma_after_op", True),
])
def test_bfct_rejects_update_parameters_with_l2(bfct, tmp_path, key, value):
    syn = make_problem(tmp_path / "e", metric="l2")
    out = tmp_path / "out"
    proc = run_runner(bfct, syn, out, bfct_update_run({key: value}, {"leaf_codec": "sq8"}))
    assert proc.returncode != 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["status"] == "failed" and "needs the metric ip" in summary["error"]
