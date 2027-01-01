"""Tests of the generator, its attribute and condition sampling, and the ground truth tool."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from bfct_bench.attributes import (
    LabelColumn,
    NumericColumn,
    label_column,
    label_rank_frequencies,
    numeric_column,
    round_half_up,
)
from bfct_bench.conditions import LabelStats, RangeStats, accepted
from bfct_bench.evaluate import evaluate
from bfct_bench.generate import ConfigError, generate, load_config
from bfct_bench.problem import Problem, load_vectors
from bfct_bench.run import run
from synthetic import brute_force, brute_force_boundary, brute_force_ties, write_vectors

# Two range predicates on a normal and a uniform float attribute, and a label
# predicate on a zipf attribute.
CONFIG = {
    "name": "gen_test",
    "seed": 7,
    "dataset": {"name": "synthetic", "metric": "l2"},
    "top_k": 5,
    "attributes": [
        {"name": "tag", "kind": "label", "cardinality": 8, "distribution": "zipf", "max_frequency": 0.9,
         "exponent": 0.5},
        {"name": "price", "kind": "numeric", "dtype": "int32", "distribution": "normal", "mean": 50,
         "stddev": 20, "min": 0, "max": 99},
        {"name": "score", "kind": "numeric", "dtype": "float32", "distribution": "uniform", "min": 0.0,
         "max": 10.0},
    ],
    "predicates": [{"id": "A", "attribute": "tag"}, {"id": "B", "attribute": "price"},
                   {"id": "C", "attribute": "score"}],
    "selectivities": [0.5, 0.1, 0.02],
}


def write_config(path: Path, cfg: dict) -> Path:
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def make_dataset(root: Path, fmt: str = "fvecs", n: int = 2000, nq: int = 20, dim: int = 4, seed: int = 0):
    """Integer-valued vectors with few distinct values, so that many distances tie."""

    rng = np.random.default_rng(seed)
    dtype = "uint8" if fmt in ("bvecs", "u8bin") else "float32"
    base = rng.integers(0, 4, size=(n, dim)).astype(dtype)
    queries = rng.integers(0, 4, size=(nq, dim)).astype(dtype)
    root.mkdir(parents=True, exist_ok=True)
    base_path, query_path = root / f"base.{fmt}", root / f"query.{fmt}"
    write_vectors(base_path, base, fmt)
    write_vectors(query_path, queries, fmt)
    return base_path, query_path


def gen(tmp_path: Path, tool: Path, cfg: dict = CONFIG, fmt: str = "fvecs", name: str = "exp") -> tuple[Path, Path, Path]:
    base_path, query_path = make_dataset(tmp_path / f"data_{fmt}", fmt)
    out = generate(write_config(tmp_path / f"{name}.yaml", cfg), base_path, query_path, tmp_path / name, tool,
                   threads=2, sha_cache=None, log=lambda _: None)
    return out, base_path, query_path


# ---------------------------------------------------------------------------
# Attributes


def test_label_counts_follow_the_rank_frequencies():
    spec = {"kind": "label", "cardinality": 10, "distribution": "frequency_groups", "frequencies": [0.5, 0.1, 0.01]}
    # 10 ranks over 3 groups: 4, 3, 3.
    assert label_rank_frequencies(spec).tolist() == [0.5] * 4 + [0.1] * 3 + [0.01] * 3
    col = label_column(spec, 1000, np.random.default_rng(0))
    offsets, labels = col.csr()
    assert offsets.dtype == np.int64 and labels.dtype == np.int32
    counts = np.bincount(labels, minlength=10)
    assert sorted(counts.tolist(), reverse=True) == [500] * 4 + [100] * 3 + [10] * 3
    for i in range(1000):
        own = labels[offsets[i]:offsets[i + 1]]
        assert np.all(np.diff(own) > 0)
        # The CSR arrays and the posting lists describe the same pairs.
        assert own.tolist() == [lab for lab, ids in enumerate(col.postings) if i in set(ids.tolist())]
    for ids in col.postings:
        assert ids.dtype == np.int32 and np.all(np.diff(ids) > 0)


def test_zipf_frequencies():
    spec = {"kind": "label", "cardinality": 4, "distribution": "zipf", "max_frequency": 0.8, "exponent": 1.0}
    assert np.allclose(label_rank_frequencies(spec), [0.8, 0.4, 0.8 / 3, 0.2])
    col = label_column(spec, 999, np.random.default_rng(1))
    assert sorted(np.bincount(col.csr()[1], minlength=4).tolist()) == sorted(
        round_half_up(999 * label_rank_frequencies(spec)).astype(int).tolist())


@pytest.mark.parametrize("dist,dtype", [("uniform", "int32"), ("uniform", "float32"), ("normal", "int32"),
                                        ("normal", "float32")])
def test_numeric_columns_stay_in_bounds(dist, dtype):
    spec = {"kind": "numeric", "dtype": dtype, "distribution": dist, "min": -10, "max": 30, "mean": 10, "stddev": 4}
    values = numeric_column(spec, 5000, np.random.default_rng(2)).values
    assert values.dtype == np.dtype(dtype)
    assert values.min() >= -10 and values.max() <= 30
    if dist == "normal":
        assert abs(float(np.mean(values)) - 10) < 0.5 and abs(float(np.std(values)) - 4) < 0.5


@pytest.mark.parametrize("dist,low,high", [("normal", 0.1, 0.2), ("uniform", 0.1, 0.10000002)])
def test_float32_values_stay_inside_bounds_that_are_not_float32_values(dist, low, high):
    # 0.1 and 0.2 round up to float32; the normal samples all sit at max.
    spec = {"kind": "numeric", "dtype": "float32", "distribution": dist, "min": low, "max": high,
            "mean": high, "stddev": 1e-10}
    values = numeric_column(spec, 100, np.random.default_rng(4)).values.astype(np.float64)
    assert values.min() >= low and values.max() <= high


def test_label_candidates_match_the_scalar_acceptance_test():
    # The vectorized candidates must equal the per-label test of ``accepted``,
    # so that the generated conditions do not change.
    rng = np.random.default_rng(3)
    n = 1000
    counts = np.concatenate([[0], rng.integers(0, n // 10, 300), [n // 2, n // 2 + 1]])
    column = LabelColumn([np.zeros(int(c), dtype=np.int32) for c in counts], n)
    stats = LabelStats(column, keep_postings=False, need_disjoint=False)
    assert stats.postings is None
    for target in (0.5, 0.05, 0.01, 0.003, 0.001):
        for abs_tol, rel_tol in ((0.05, 0.5), (0.001, 0.1), (0.0, 0.0)):
            expected = [i for i, c in enumerate(counts) if c > 0 and accepted(c / n, target, abs_tol, rel_tol)]
            assert stats.candidates(target, False, abs_tol, rel_tol).tolist() == expected


def test_label_stats_disjoint_only_when_needed():
    one_each = LabelColumn([np.array([0, 2], dtype=np.int32), np.array([1], dtype=np.int32)], 4)
    shared = LabelColumn([np.array([0, 2], dtype=np.int32), np.array([2, 3], dtype=np.int32)], 4)
    assert LabelStats(one_each, keep_postings=True, need_disjoint=True).disjoint is True
    assert LabelStats(shared, keep_postings=True, need_disjoint=True).disjoint is False
    assert LabelStats(LabelColumn([], 4), keep_postings=True, need_disjoint=True).disjoint is True
    assert LabelStats(shared, keep_postings=True, need_disjoint=False).disjoint is None


def test_range_intervals_hit_the_target_and_avoid_attribute_values():
    rng = np.random.default_rng(3)
    raw = rng.integers(0, 50, size=3000, dtype=np.int32)
    stats = RangeStats(NumericColumn(raw))
    values = stats.values
    for target in (0.9, 0.3, 0.01, 1.0):
        for _ in range(50):
            low, high, first, last = stats.sample(target, rng)
            matched = (values >= low) & (values <= high)
            assert int(matched.sum()) == last - first
            assert set(stats.order[first:last].tolist()) == set(np.flatnonzero(matched).tolist())
            # Endpoints lie between attribute values, except at the ends of the value range.
            for x in (low, high):
                assert x not in set(values.tolist()) or x in (values.min(), values.max())
            # Within one group of equal values of the target count.
            assert abs((last - first) - target * 3000) <= np.bincount(raw).max()


# ---------------------------------------------------------------------------
# Config


@pytest.mark.parametrize("change,message", [
    (lambda c: c["predicates"].append({"id": "D", "attribute": "tag"}), "at most one predicate"),
    (lambda c: c["attributes"].append({"name": "tag2", "kind": "label", "cardinality": 3,
                                       "distribution": "zipf", "max_frequency": 0.5, "exponent": 1})
     or c["predicates"].append({"id": "D", "attribute": "tag2"}), "at most one predicate may be on a label"),
    (lambda c: c.update(extra=1), "unknown keys"),
    (lambda c: c["attributes"][1].update(min=0.5), "must be integers"),
    (lambda c: c.update(selectivities=[0.1, 0.1]), "distinct"),
    (lambda c: c["predicates"].__setitem__(0, {"id": "or", "attribute": "tag"}), "invalid id"),
    (lambda c: c["dataset"].update(metric="cosine"), "not supported"),
    (lambda c: c["attributes"][2].update(min=1.0e39, max=2.0e39), "fit in float32"),
    (lambda c: c["attributes"][2].update(min=0.1, max=0.100000001), "no finite float32 value"),
])
def test_config_errors(tmp_path, change, message):
    cfg = json.loads(json.dumps(CONFIG))
    change(cfg)
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path / "c.yaml", cfg))


def test_unreachable_label_target_fails_before_writing(tmp_path, ground_truth_tool):
    cfg = json.loads(json.dumps(CONFIG))
    cfg["predicates"] = [{"id": "A", "attribute": "tag"}]
    cfg["selectivities"] = [0.001]  # no zipf label is that rare
    with pytest.raises(ValueError, match="no label"):
        gen(tmp_path, ground_truth_tool, cfg)
    assert not (tmp_path / "exp").exists()


def test_vectors_with_nan_are_rejected(tmp_path, ground_truth_tool):
    base = np.eye(4, dtype=np.float32)[np.arange(200) % 4]  # unit vectors
    queries = np.zeros((3, 4), dtype=np.float32)
    queries[1, 0] = np.nan
    write_vectors(tmp_path / "base.fvecs", base, "fvecs")
    write_vectors(tmp_path / "query.fvecs", queries, "fvecs")
    with pytest.raises(ValueError, match="query file: row 1 holds a NaN"):
        generate(write_config(tmp_path / "c.yaml", CONFIG), tmp_path / "base.fvecs", tmp_path / "query.fvecs",
                 tmp_path / "exp", ground_truth_tool, sha_cache=None, log=lambda _: None)
    assert not (tmp_path / "exp").exists()


def test_ground_truth_tool_given_as_a_relative_path(tmp_path, ground_truth_tool, monkeypatch):
    monkeypatch.chdir(ground_truth_tool.parent)
    base_path, query_path = make_dataset(tmp_path / "data")
    generate(write_config(tmp_path / "c.yaml", CONFIG), base_path, query_path, tmp_path / "exp",
             Path("./ground_truth"), sha_cache=None, log=lambda _: None)
    assert (tmp_path / "exp" / "manifest.json").exists()


# ---------------------------------------------------------------------------
# Distances


def reference_l2(a: np.ndarray, b: np.ndarray) -> float:
    """The distance of float32 vectors as the format defines it, written as a scalar loop."""

    acc = [0.0] * 8
    for j in range(a.size):
        d = float(a[j]) - float(b[j])
        acc[j % 8] += d * d
    total = 0.0
    for x in acc:
        total += x
    return total


def test_ground_truth_follows_the_summation_order_for_non_integer_floats(tmp_path, ground_truth_tool):
    """Permutations of one vector are at the same exact distance from the zero query.

    Their float64 distances differ only by rounding, which depends on the order
    of the additions; the ground truth and its ties must follow the order the
    format defines. A few vectors are repeated, so that some are tied exactly.
    """

    rng = np.random.default_rng(10)
    v = (10 ** rng.uniform(-10, 1, size=128)).astype(np.float32)
    base = np.stack([rng.permutation(v) for _ in range(300)])
    base[200:260] = base[:60]
    queries = np.vstack([np.zeros((1, 128), dtype=np.float32), rng.standard_normal((4, 128)).astype(np.float32)])
    dists = np.array([[reference_l2(b, query) for b in base] for query in queries])
    assert np.unique(dists[0]).size > 1  # the rounding differs between permutations
    write_vectors(tmp_path / "base.fvecs", base, "fvecs")
    write_vectors(tmp_path / "query.fvecs", queries, "fvecs")
    cfg = {**CONFIG, "top_k": 10, "attributes": [CONFIG["attributes"][2]], "predicates": [{"id": "A", "attribute": "score"}],
           "selectivities": [1.0]}
    out = generate(write_config(tmp_path / "c.yaml", cfg), tmp_path / "base.fvecs", tmp_path / "query.fvecs",
                   tmp_path / "exp", ground_truth_tool, sha_cache=None, log=lambda _: None)
    exp = Problem(out)
    (op,) = exp.ops[1:]
    gt = exp.ground_truth(op["checkpoint"])
    offsets, ties = exp.ground_truth_ties(op["checkpoint"], gt)
    boundary = exp.ground_truth_boundary(op["checkpoint"], gt, offsets)
    tied = 0
    for q, d in enumerate(dists):
        expected = np.lexsort((np.arange(base.shape[0]), d))[: exp.top_k]  # by (distance, ID)
        assert np.array_equal(gt[q], expected)
        expected_ties = np.setdiff1d(np.flatnonzero(d == d[expected[-1]]), expected)
        assert np.array_equal(ties[offsets[q]:offsets[q + 1]], expected_ties)
        assert boundary[q] == np.count_nonzero(d[expected] == d[expected[-1]])
        tied += expected_ties.size
    assert tied > 0


# ---------------------------------------------------------------------------
# Generated problems


# One label and one range predicate: the sampler counts matches by binary search.
CONFIG_LABEL_RANGE = {**CONFIG, "predicates": CONFIG["predicates"][:2]}


@pytest.mark.parametrize("cfg,expression", [(CONFIG, "A and B and C"), (CONFIG_LABEL_RANGE, "A and B")])
def test_generated_problem_is_consistent(tmp_path, ground_truth_tool, cfg, expression):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, cfg)
    exp = Problem(out)
    exp.verify_files()
    assert exp.manifest["expression"] == expression and exp.is_static
    assert exp.manifest["dataset"]["normalized"] is False
    base = np.asarray(load_vectors(base_path, "fvecs"))
    queries = np.asarray(load_vectors(query_path, "fvecs"))
    all_ids = np.arange(base.shape[0])
    attrs = exp.attributes
    abs_tol, rel_tol = 0.05, 0.5
    total_ties = 0
    for op in exp.ops[1:]:
        workload = exp.workloads[op["workload"]]
        target = workload["selectivity_target"]
        conds = exp.conditions(op["workload"])
        gt = exp.ground_truth(op["checkpoint"])
        offsets, ties = exp.ground_truth_ties(op["checkpoint"], gt)
        boundary = exp.ground_truth_boundary(op["checkpoint"], gt, offsets)
        realized, matched = [], []
        for q, cond in enumerate(conds):
            assert len(cond.values["A"]["labels"]) == 1 and len(cond.values["B"]["intervals"]) == 1
            mask = cond.matches(all_ids, exp.predicates, attrs)
            r = mask.mean()
            assert abs(r - target) <= abs_tol and abs(r - target) / target <= rel_tol
            realized.append(r)
            matched.append(int(mask.sum()))
            # Ground truth: top-k by (distance, ID), as the tool defines it,
            # and its ties.
            assert np.array_equal(gt[q], brute_force(base, queries[q], mask, exp.top_k))
            assert np.array_equal(ties[offsets[q]:offsets[q + 1]], brute_force_ties(base, queries[q], mask, gt[q]))
            assert boundary[q] == brute_force_boundary(base, queries[q], gt[q])
        assert workload["selectivity_realized"] == pytest.approx(float(np.mean(realized)), abs=1e-12)
        counts = np.diff(offsets)
        assert np.array_equal(exp.matches(op["checkpoint"]), matched)
        assert exp.manifest["ground_truth"][op["checkpoint"]] == {
            "ties_max": int(counts.max()), "ties_total": int(counts.sum()), "live_count": base.shape[0],
            "selectivity": pytest.approx(workload["selectivity_realized"], abs=1e-12)}
        total_ties += int(counts.sum())
    assert total_ties > 0, "the data must contain ties at the boundary"


def test_same_seed_same_files_and_independent_attribute_streams(tmp_path, ground_truth_tool):
    a, _, _ = gen(tmp_path, ground_truth_tool, name="a")
    b, _, _ = gen(tmp_path, ground_truth_tool, name="b")
    files_a = json.loads((a / "manifest.json").read_text())["files"]
    assert files_a == json.loads((b / "manifest.json").read_text())["files"]
    # Changing the last attribute leaves the first two unchanged.
    cfg = json.loads(json.dumps(CONFIG))
    cfg["attributes"][2]["max"] = 20.0
    c, _, _ = gen(tmp_path, ground_truth_tool, cfg, name="c")
    files_c = json.loads((c / "manifest.json").read_text())["files"]
    for rel in ("attributes/tag.offsets.npy", "attributes/tag.labels.npy", "attributes/price.npy"):
        assert files_a[rel] == files_c[rel]
    assert files_a["attributes/score.npy"] != files_c["attributes/score.npy"]


@pytest.mark.parametrize("fmt", ["fvecs", "u8bin"])
def test_exact_runner_returns_the_ground_truth_exactly(tmp_path, ground_truth_tool, exact_runner, fmt):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, fmt=fmt)
    config = tmp_path / "exact.json"
    config.write_text(json.dumps({"name": "exact", "build": {}, "search": [{}]}))
    run(exact_runner, out, base_path, query_path, config, tmp_path / "runs/exact", sha_cache=None, log=lambda _: None)
    exp = Problem(out)
    for op in exp.ops[1:]:
        ids = np.load(tmp_path / f"runs/exact/search/{op['checkpoint']}/0/ids.npy")
        assert np.array_equal(ids, exp.ground_truth(op["checkpoint"]))
    rows = evaluate(out, [tmp_path / "runs/exact"], tmp_path / "res")
    assert all(r["recall"] == 1.0 and r["recall_tie"] == 1.0 for r in rows)


def test_ground_truth_does_not_depend_on_threads_or_blocks(tmp_path, ground_truth_tool):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool)
    exp = Problem(out)
    for threads, block in (("1", "1"), ("3", "7")):
        dest = tmp_path / f"gt_{threads}_{block}"
        subprocess.run([str(ground_truth_tool), "--problem", str(out), "--base", str(base_path), "--query",
                        str(query_path), "--out", str(dest), "--threads", threads, "--query-block", block],
                       check=True, capture_output=True)
        for op in exp.ops[1:]:
            cp = op["checkpoint"]
            assert np.array_equal(np.load(dest / cp / "gt.npy"), exp.ground_truth(cp))
            for name in ("gt_ties.offsets.npy", "gt_ties.ids.npy", "gt_boundary.npy", "matches.npy"):
                assert np.array_equal(np.load(dest / cp / name), np.load(out / "checkpoints" / cp / name))


def test_ground_truth_tool_rejects_a_label_outside_the_label_space(tmp_path, ground_truth_tool):
    # A label beyond the cardinality is rejected when the conditions are read
    # (problem.h); the tool exits with its error message.
    out, base_path, query_path = gen(tmp_path, ground_truth_tool)
    filters = next(out.glob("workloads/*/filters.jsonl"))
    lines = filters.read_text(encoding="utf-8").splitlines()
    cond = json.loads(lines[0])
    cond["A"]["labels"] = [CONFIG["attributes"][0]["cardinality"]]
    filters.write_text("\n".join([json.dumps(cond), *lines[1:]]) + "\n", encoding="utf-8")
    proc = subprocess.run([str(ground_truth_tool), "--problem", str(out), "--base", str(base_path), "--query",
                           str(query_path), "--out", str(tmp_path / "gt"), "--threads", "2"],
                          check=False, capture_output=True, text=True)
    assert proc.returncode == 1
    assert f"label {CONFIG['attributes'][0]['cardinality']} outside [0, " in proc.stderr


# ---------------------------------------------------------------------------
# Attributes read from files (distribution: file)


def write_attribute_dir(root: Path, n: int = 2000, seed: int = 3) -> Path:
    """An attribute directory with a numeric (``year``) and a label (``topic``) attribute."""

    rng = np.random.default_rng(seed)
    root.mkdir(parents=True)
    np.save(root / "year.npy", rng.integers(2000, 2020, size=n).astype(np.int32))
    # Each ID carries 0 to 3 distinct topics out of 6, ascending.
    per_id = [np.sort(rng.choice(6, size=rng.integers(0, 4), replace=False)) for _ in range(n)]
    offsets = np.concatenate([[0], np.cumsum([len(x) for x in per_id])]).astype(np.int64)
    np.save(root / "topic.offsets.npy", offsets)
    np.save(root / "topic.labels.npy", np.concatenate(per_id).astype(np.int32))
    write_attribute_index(root, n)
    return root


def write_attribute_index(root: Path, n: int) -> None:
    def digest(name):
        return hashlib.sha256((root / name).read_bytes()).hexdigest()
    (root / "attributes.json").write_text(json.dumps({"dataset": "synthetic", "count": n, "attributes": [
        {"name": "year", "kind": "numeric", "files": {"year.npy": digest("year.npy")}},
        {"name": "topic", "kind": "label", "files": {f: digest(f) for f in ("topic.offsets.npy", "topic.labels.npy")}},
    ]}))


CONFIG_FILE = {
    **CONFIG, "name": "gen_file",
    "attributes": [{"name": "topic", "kind": "label", "distribution": "file"},
                   {"name": "year", "kind": "numeric", "distribution": "file"},
                   CONFIG["attributes"][2]],
    "predicates": [{"id": "A", "attribute": "topic"}, {"id": "B", "attribute": "year"}],
    "selectivities": [0.2, 0.05],
}


def test_attributes_read_from_files(tmp_path, ground_truth_tool):
    attrs_dir = write_attribute_dir(tmp_path / "attrs")
    base_path, query_path = make_dataset(tmp_path / "data")
    out = generate(write_config(tmp_path / "c.yaml", CONFIG_FILE), base_path, query_path, tmp_path / "exp",
                   ground_truth_tool, threads=2, sha_cache=None, log=lambda _: None, attributes_dir=attrs_dir)
    exp = Problem(out)
    exp.verify_files()
    year = np.load(attrs_dir / "year.npy")
    assert exp.manifest["attributes"][:2] == [
        {"name": "topic", "kind": "label", "cardinality": 6},
        {"name": "year", "kind": "numeric", "dtype": "int32", "min": int(year.min()), "max": int(year.max())}]
    for name in ("year.npy", "topic.offsets.npy", "topic.labels.npy"):
        assert np.array_equal(np.load(out / "attributes" / name), np.load(attrs_dir / name))
    params = exp.manifest["generator"]["params"]
    assert params["attributes_index_sha256"] == hashlib.sha256((attrs_dir / "attributes.json").read_bytes()).hexdigest()

    # The conditions reach their targets on the real columns, and the ground truth follows them.
    base = np.asarray(load_vectors(base_path, "fvecs"))
    queries = np.asarray(load_vectors(query_path, "fvecs"))
    all_ids = np.arange(base.shape[0])
    for op in exp.ops[1:]:
        target = exp.workloads[op["workload"]]["selectivity_target"]
        gt = exp.ground_truth(op["checkpoint"])
        for q, cond in enumerate(exp.conditions(op["workload"])):
            mask = cond.matches(all_ids, exp.predicates, exp.attributes)
            assert abs(mask.mean() - target) <= 0.05
            assert np.array_equal(gt[q], brute_force(base, queries[q], mask, exp.top_k))


def break_labels(root: Path) -> None:
    labels = np.load(root / "topic.labels.npy")
    offsets = np.load(root / "topic.offsets.npy")
    i = int(np.flatnonzero(np.diff(offsets) >= 2)[0])
    labels[offsets[i]], labels[offsets[i] + 1] = labels[offsets[i] + 1], labels[offsets[i]]
    np.save(root / "topic.labels.npy", labels)


@pytest.mark.parametrize("change,message", [
    (lambda root: (root / "year.npy").write_bytes((root / "year.npy").read_bytes()[:-4] + b"\0\0\0\0"),
     "does not match its SHA-256"),
    (lambda root: np.save(root / "year.npy", np.zeros(1999, dtype=np.int32)) or write_attribute_index(root, 2000),
     "expected 2000 int32 or float32 values"),
    (lambda root: write_attribute_index(root, 1999), "has 1999 IDs"),
    (lambda root: break_labels(root) or write_attribute_index(root, 2000), "ascending and unique"),
    (lambda root: np.save(root / "year.npy", np.zeros(2000, dtype=np.int64)) or write_attribute_index(root, 2000),
     "int32 or float32"),
])
def test_attribute_files_are_checked(tmp_path, ground_truth_tool, change, message):
    attrs_dir = write_attribute_dir(tmp_path / "attrs")
    change(attrs_dir)
    base_path, query_path = make_dataset(tmp_path / "data")
    with pytest.raises(ValueError, match=message):
        generate(write_config(tmp_path / "c.yaml", CONFIG_FILE), base_path, query_path, tmp_path / "exp",
                 ground_truth_tool, sha_cache=None, log=lambda _: None, attributes_dir=attrs_dir)
    assert not (tmp_path / "exp").exists()


def test_file_attributes_need_a_directory_and_no_dynamic_block(tmp_path, ground_truth_tool):
    base_path, query_path = make_dataset(tmp_path / "data")
    with pytest.raises(ConfigError, match="give --attributes-dir"):
        generate(write_config(tmp_path / "c.yaml", CONFIG_FILE), base_path, query_path, tmp_path / "exp",
                 ground_truth_tool, sha_cache=None, log=lambda _: None)
    cfg = {**CONFIG_FILE, "dynamic": {"operation": "delete", "steps": 2, "final_ratio": 0.5}}
    with pytest.raises(ConfigError, match="cannot be used with a dynamic block"):
        load_config(write_config(tmp_path / "d.yaml", cfg))
    cfg = json.loads(json.dumps(CONFIG_FILE))
    cfg["attributes"][1]["min"] = 0
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(write_config(tmp_path / "e.yaml", cfg))


# ---------------------------------------------------------------------------
# label_any predicates (match: any)

# Ten labels of frequency 0.1, drawn independently, so they overlap.
CONFIG_ANY = {
    "name": "gen_any", "seed": 5, "dataset": {"name": "synthetic", "metric": "l2"}, "top_k": 5,
    "attributes": [
        {"name": "tag", "kind": "label", "cardinality": 10, "distribution": "frequency_groups",
         "frequencies": [0.1]},
        {"name": "price", "kind": "numeric", "dtype": "int32", "distribution": "uniform", "min": 0, "max": 999},
    ],
    "predicates": [{"id": "A", "attribute": "tag", "match": "any"}],
    "selectivities": [0.5, 0.1],
}


def check_against_brute_force(exp: Problem, base_path: Path, query_path: Path) -> dict[str, list[int]]:
    """Check every condition's acceptance and ground truth; return the label counts per workload."""

    base = np.asarray(load_vectors(base_path, "fvecs"))
    queries = np.asarray(load_vectors(query_path, "fvecs"))
    all_ids = np.arange(base.shape[0])
    sizes = {}
    for op in exp.ops[1:]:
        target = exp.workloads[op["workload"]]["selectivity_target"]
        gt = exp.ground_truth(op["checkpoint"])
        matches = exp.matches(op["checkpoint"])
        sizes[op["workload"]] = []
        for q, cond in enumerate(exp.conditions(op["workload"])):
            mask = cond.matches(all_ids, exp.predicates, exp.attributes)
            assert abs(mask.mean() - target) <= 0.05 and abs(mask.mean() - target) / target <= 0.5
            assert matches[q] == mask.sum()
            assert np.array_equal(gt[q], brute_force(base, queries[q], mask, exp.top_k))
            sizes[op["workload"]].append(len(cond.values["A"]["labels"]))
    return sizes


def test_label_any_draws_label_sets_only_where_no_single_label_fits(tmp_path, ground_truth_tool):
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, CONFIG_ANY)
    exp = Problem(out)
    exp.verify_files()
    assert exp.manifest["predicates"]["A"]["kind"] == "label_any"
    sizes = check_against_brute_force(exp, base_path, query_path)
    assert min(sizes["label_any_sel_0p5"]) >= 2
    assert set(sizes["label_any_sel_0p1"]) == {1}
    # Where a single label fits, the conditions are those of a label predicate.
    label_cfg = {**CONFIG_ANY, "name": "gen_label", "predicates": [{"id": "A", "attribute": "tag"}],
                 "selectivities": [0.1]}
    label_out, _, _ = gen(tmp_path, ground_truth_tool, label_cfg, name="label")
    any_cfg = {**CONFIG_ANY, "selectivities": [0.1]}
    any_out, _, _ = gen(tmp_path, ground_truth_tool, any_cfg, name="any")
    assert ((label_out / "workloads/label_sel_0p1/filters.jsonl").read_text()
            == (any_out / "workloads/label_any_sel_0p1/filters.jsonl").read_text())


def test_label_any_with_a_range(tmp_path, ground_truth_tool):
    cfg = {**CONFIG_ANY, "predicates": [{"id": "A", "attribute": "tag", "match": "any"},
                                        {"id": "B", "attribute": "price"}], "selectivities": [0.5]}
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, cfg)
    sizes = check_against_brute_force(Problem(out), base_path, query_path)
    assert min(sizes["composite_sel_0p5"]) >= 5  # the union reaches 0.5 before the range cuts it


def test_label_any_on_disjoint_labels_from_files(tmp_path, ground_truth_tool):
    # One label per ID (as a topic): unions are sums of counts.
    n = 2000
    root = tmp_path / "attrs"
    root.mkdir()
    rng = np.random.default_rng(1)
    np.save(root / "topic.offsets.npy", np.arange(n + 1, dtype=np.int64))
    np.save(root / "topic.labels.npy", rng.integers(0, 20, size=n).astype(np.int32))
    np.save(root / "year.npy", rng.integers(0, 10, size=n).astype(np.int32))
    write_attribute_index(root, n)
    cfg = {**CONFIG_FILE, "predicates": [{"id": "A", "attribute": "topic", "match": "any"}],
           "selectivities": [0.5, 0.05]}
    base_path, query_path = make_dataset(tmp_path / "data")
    out = generate(write_config(tmp_path / "c.yaml", cfg), base_path, query_path, tmp_path / "exp",
                   ground_truth_tool, threads=2, sha_cache=None, log=lambda _: None, attributes_dir=root)
    sizes = check_against_brute_force(Problem(out), base_path, query_path)
    assert min(sizes["label_any_sel_0p5"]) >= 5 and set(sizes["label_any_sel_0p05"]) == {1}


def test_label_any_alone_accepts_labels_covering_less_than_the_target_within_tolerance(tmp_path, ground_truth_tool):
    # One label of frequency about 0.48: within the tolerances of 0.5, as for a label predicate.
    cfg = {**CONFIG_ANY, "attributes": [{"name": "tag", "kind": "label", "cardinality": 1,
                                         "distribution": "frequency_groups", "frequencies": [0.48]}],
           "selectivities": [0.5]}
    out, base_path, query_path = gen(tmp_path, ground_truth_tool, cfg)
    sizes = check_against_brute_force(Problem(out), base_path, query_path)
    assert set(sizes["label_any_sel_0p5"]) == {1}
    # Below the tolerances, generation still fails before drawing.
    cfg["attributes"][0]["frequencies"] = [0.3]
    with pytest.raises(ValueError, match="cover less than the target together"):
        gen(tmp_path, ground_truth_tool, cfg, name="short")


def test_match_needs_a_label_attribute(tmp_path):
    cfg = json.loads(json.dumps(CONFIG_ANY))
    cfg["predicates"] = [{"id": "A", "attribute": "price", "match": "any"}]
    with pytest.raises(ConfigError, match="match must be all or any, on a label attribute"):
        load_config(write_config(tmp_path / "c.yaml", cfg))
