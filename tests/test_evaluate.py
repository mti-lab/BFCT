"""Tests of the evaluator on hand-written runner outputs."""

from __future__ import annotations

import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from bfct_bench.evaluate import (
    compute_recall,
    compute_recall_tie,
    evaluate,
    invalid_counts,
    latency_metrics,
)
from bfct_bench.problem import (
    Condition,
    ConditionTable,
    FormatError,
    Problem,
    parse_expression,
    to_dnf,
)
from synthetic import (
    EXPRESSION,
    condition_mask,
    make_problem,
    put_ties,
    write_run_output,
)


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_dnf_expansion():
    tree = parse_expression(EXPRESSION, {"A", "B", "C"})
    assert to_dnf(tree) == [["A", "B"], ["A", "C"]]
    assert to_dnf(parse_expression("(A or B) and (C or D)", set("ABCD"))) == [
        ["A", "C"], ["A", "D"], ["B", "C"], ["B", "D"]]
    with pytest.raises(FormatError):
        parse_expression("A and A", {"A"})
    with pytest.raises(FormatError):
        parse_expression("A and B", {"A", "B", "C"})


def test_condition_matches_reference(tmp_path):
    syn = make_problem(tmp_path / "e")
    exp = Problem(syn.root)
    ids = np.arange(len(syn.tags))
    for w, conds in syn.conditions.items():
        for line, cond in zip(conds, exp.conditions(w)):
            got = cond.matches(ids, exp.predicates, exp.attributes)
            assert np.array_equal(got, condition_mask(line, syn.price, syn.score, syn.tags))


def test_perfect_results(tmp_path):
    syn = make_problem(tmp_path / "e", permute=True)
    run = write_run_output(syn, tmp_path / "run", syn.gt)
    rows = evaluate(syn.root, [run], tmp_path / "out")
    assert [r["recall"] for r in rows] == [1.0, 1.0, 1.0]
    assert [r["recall_tie"] for r in rows] == [1.0, 1.0, 1.0]
    csv_rows = read_rows(tmp_path / "out/results.csv")
    assert [r["workload_id"] for r in csv_rows] == ["wide", "narrow", "point"]
    assert csv_rows[0]["change_ratio"] == "" and csv_rows[0]["filter_time_mean_ms"] == ""
    assert csv_rows[0]["search_rss_bytes"] == "15"
    assert csv_rows[0]["aux_size_bytes"] == "4" and csv_rows[0]["post_build_rss_bytes"] == "12"
    assert read_rows(tmp_path / "out/update_times.csv") == []


def _distances(syn, q, ids):
    rows = ids if syn.id_to_row is None else syn.id_to_row[ids]
    diff = syn.base[rows].astype(np.int64) - syn.queries[q].astype(np.int64)
    return np.sum(diff * diff, axis=1)


def _swap_last(syn, *, matching: bool):
    """Replace the last GT entry by another ID at the same distance as the farthest GT entry.

    The IDs are found here by brute force, independently of the tie files.

    With ``matching`` the replacement satisfies the condition, otherwise it does not.
    Returns the modified ID arrays and the number of queries changed.
    """

    rows = np.arange(len(syn.tags)) if syn.id_to_row is None else syn.id_to_row
    changed = 0
    out = {}
    for cp, gt in syn.gt.items():
        ids = gt.copy()
        conds = syn.conditions[cp.removeprefix("s00_")]
        for q in range(gt.shape[0]):
            g = gt[q][gt[q] >= 0]
            if g.size < syn.top_k:
                continue
            t = _distances(syn, q, g).max()
            mask = condition_mask(conds[q], syn.price, syn.score, syn.tags)
            all_ids = np.arange(len(rows))
            same = all_ids[(_distances(syn, q, all_ids) == t) & (mask == matching) & ~np.isin(all_ids, g)]
            if same.size:
                ids[q, -1] = same[0]
                changed += 1
        out[cp] = ids
    return out, changed


def test_ties_count_in_recall_tie_only(tmp_path):
    syn = make_problem(tmp_path / "e", permute=True)
    ids, changed = _swap_last(syn, matching=True)
    assert changed > 0, "the synthetic data must contain ties at the boundary"
    run = write_run_output(syn, tmp_path / "run", ids)
    rows = evaluate(syn.root, [run], tmp_path / "out")
    assert sum(r["recall"] < 1.0 for r in rows) > 0
    assert all(r["recall_tie"] == 1.0 for r in rows)


def test_non_matching_ids_make_the_run_invalid(tmp_path):
    syn = make_problem(tmp_path / "e")
    ids, changed = _swap_last(syn, matching=False)
    assert changed > 0
    run = write_run_output(syn, tmp_path / "run", ids)
    rows = evaluate(syn.root, [run], tmp_path / "out")
    assert {r["status"] for r in rows} == {"invalid"}
    assert all(r["error"].startswith(f"{changed} returned IDs") for r in rows)
    assert sum(r["invalid_ids"] for r in rows) == changed
    for r, cp in zip(rows, syn.gt):
        swapped = int(np.count_nonzero(ids[cp] != syn.gt[cp]))
        assert r["invalid_ids"] == swapped
        assert r["invalid_id_rate"] == swapped / np.count_nonzero(ids[cp] >= 0)
        # The metrics are still computed; a non-matching ID is not a hit.
        assert r["recall_tie"] == pytest.approx(r["recall"])
    assert min(r["recall_tie"] for r in rows) < 1.0
    # The run's other rows are marked too, and the CSV has the columns.
    csv_rows = read_rows(tmp_path / "out/results.csv")
    assert [int(r["invalid_ids"]) for r in csv_rows] == [r["invalid_ids"] for r in rows]


def test_valid_results_have_no_invalid_ids(tmp_path):
    syn = make_problem(tmp_path / "e", permute=True, edge=True, label_any=True)
    ids, _ = _swap_last(syn, matching=True)
    pad = {cp: np.where(np.arange(syn.top_k) >= 2, -1, a) for cp, a in ids.items()}
    rows = evaluate(syn.root, [write_run_output(syn, tmp_path / "run", pad)], tmp_path / "out")
    assert all(r["status"] == "ok" and r["invalid_ids"] == 0 and r["invalid_id_rate"] == 0.0 for r in rows)
    empty = {cp: np.full_like(a, -1) for cp, a in ids.items()}
    rows = evaluate(syn.root, [write_run_output(syn, tmp_path / "empty", empty)], tmp_path / "out2")
    assert all(r["status"] == "ok" and r["invalid_id_rate"] == 0.0 for r in rows)


def test_invalid_counts_follow_the_condition_semantics(tmp_path):
    # Every ID of the base set returned for every query: the valid entries are
    # exactly the reference matches (range, label, label_any; DNF).
    for label_any in (False, True):
        syn = make_problem(tmp_path / f"e{label_any}", edge=True, label_any=label_any)
        exp = Problem(syn.root)
        n = len(syn.tags)
        all_ids = np.broadcast_to(np.arange(n), (len(syn.queries), n))
        for (op, live, attrs) in exp.states():
            w = op["workload"]
            conds = exp.conditions(w)
            expected = n * len(conds) - sum(
                int(condition_mask(c, syn.price, syn.score, syn.tags, label_any).sum()) for c in syn.conditions[w])
            got = invalid_counts([all_ids, all_ids[:, :3]], live, exp.condition_table(w),
                                 exp.query_rows(op["checkpoint"]), attrs)
            ref3 = sum(int((~condition_mask(c, syn.price, syn.score, syn.tags, label_any))[:3].sum())
                       for c in syn.conditions[w])
            assert got == [expected, ref3]


def test_condition_table_agrees_with_the_reference():
    # Random conditions with the edge cases of the reference (several or no
    # intervals, repeated, missing or no labels, IDs without labels), on
    # random pairs that repeat rows and IDs.
    rng = np.random.default_rng(7)
    n, q = 300, 60
    held = [sorted(set(rng.integers(0, 12, rng.integers(0, 4)).tolist())) for _ in range(n)]
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(h) for h in held])
    attrs = SimpleNamespace(
        numeric={"x": rng.integers(-50, 50, n).astype(np.int32)},
        label={"t": (offsets, np.array([v for h in held for v in h], dtype=np.int32))})
    for kind in ("label", "label_any"):
        predicates = {"A": {"kind": "range", "attribute": "x"}, "B": {"kind": kind, "attribute": "t"},
                      "C": {"kind": "range", "attribute": "x"}}
        dnf = to_dnf(parse_expression("A and (B or C)", set(predicates)))
        conditions = []
        for _ in range(q):
            def intervals():
                lows = rng.integers(-60, 60, rng.integers(0, 3))
                return [[int(lo), int(lo + rng.integers(0, 40))] for lo in lows]
            labels = rng.integers(0, 14, rng.integers(0, 4)).tolist()  # 12, 13: held by no ID
            conditions.append(Condition({"A": {"intervals": intervals()}, "B": {"labels": labels},
                                         "C": {"intervals": intervals()}}, dnf))
        rows = rng.integers(0, q, 5000)
        ids = rng.integers(0, n, 5000)
        expected = np.array([conditions[r].matches(np.array([i]), predicates, attrs)[0] for r, i in zip(rows, ids)])
        table = ConditionTable(conditions, predicates, dnf)
        assert np.array_equal(table.matches(rows, ids, attrs), expected)
        assert 0 < expected.sum() < expected.size
        # The pairs are evaluated in chunks; the answer does not depend on their size.
        table.CHUNK = 7
        assert np.array_equal(table.matches(rows, ids, attrs), expected)


def test_padding_and_empty_ground_truth():
    gt = np.array([[1, 2, -1], [-1, -1, -1], [-1, -1, -1]])
    pred = np.array([[2, -1, -1], [-1, -1, -1], [5, -1, -1]])
    assert compute_recall(pred, gt).tolist() == [0.5, 1.0, 0.0]


def test_latency_metrics():
    latency = np.array([1.0, 2.0, 3.0, 4.0])
    m = latency_metrics(latency, np.array([0.5, 0.5, 0.5, 0.5]))
    assert m["qps"] == pytest.approx(4 / 0.010)
    assert m["p95_ms"] == pytest.approx(np.percentile(latency, 95))
    assert m["search_only_qps"] == pytest.approx(2000.0)
    assert latency_metrics(latency, None)["search_only_qps"] == m["qps"]
    assert latency_metrics(np.zeros(0), None) == {"qps": 0.0, "p95_ms": 0.0, "search_only_qps": 0.0}


def test_failed_run_gives_one_empty_row(tmp_path):
    syn = make_problem(tmp_path / "e")
    run = write_run_output(syn, tmp_path / "run", {}, status="failed")
    rows = evaluate(syn.root, [run], tmp_path / "out")
    assert len(rows) == 1 and rows[0]["status"] == "failed" and rows[0].get("recall") is None


def test_run_failed_before_manifest_gives_its_row(tmp_path):
    # A run.json error fails the runner before it records the manifest digest.
    syn = make_problem(tmp_path / "e")
    failed = write_run_output(syn, tmp_path / "failed", {}, status="failed")
    summary = json.loads((failed / "summary.json").read_text())
    summary["manifest_sha256"] = None
    (failed / "summary.json").write_text(json.dumps(summary))
    ok = write_run_output(syn, tmp_path / "ok", syn.gt)
    rows = evaluate(syn.root, [failed, ok], tmp_path / "out")
    assert [r["status"] for r in rows] == ["failed", "ok", "ok", "ok"]


def _recall_tie_reference(pred, gt, ties, boundary):
    """The per-row set definition of docs/benchmark.md."""

    k = gt.shape[1]
    out = []
    for j in range(gt.shape[0]):
        p = {x for x in pred[j] if x >= 0}
        g = [x for x in gt[j] if x >= 0]
        if not g:
            out.append(1.0 if not p else 0.0)
            continue
        closer = set(g[:len(g) - boundary[j]])
        edge = set(g[len(g) - boundary[j]:]) | set(ties[j])
        out.append((len(p & closer) + min(k - len(closer), len(p & edge))) / len(g))
    return out


def test_vectorized_recall_matches_the_per_row_definition():
    rng = np.random.default_rng(5)
    q, k, n = 200, 10, 40
    gt = np.stack([rng.permutation(n)[:k] for _ in range(q)])
    short = rng.random(q) < 0.3
    for j in np.flatnonzero(short):
        gt[j, rng.integers(0, k):] = -1  # missing entries are trailing
    gt[:5] = -1  # empty ground truth rows
    full = np.all(gt >= 0, axis=1)
    boundary = np.where(full, rng.integers(1, k + 1, q), 0)
    pred = rng.integers(-1, n, (q, k))  # with duplicates and padding
    pred[:2] = -1
    pred[5:50] = gt[5:50]  # hits on the closer and boundary entries
    pred[5:50, rng.integers(0, k)] = rng.integers(0, n)
    ties = [np.setdiff1d(rng.integers(0, n, rng.integers(0, 4)), gt[j]) if full[j] else np.zeros(0, np.int64)
            for j in range(q)]
    offsets = np.concatenate([[0], np.cumsum([t.size for t in ties])]).astype(np.int64)
    tie_ids = np.concatenate(ties).astype(np.int64)
    recall = []
    for j in range(q):
        p, g = {x for x in pred[j] if x >= 0}, {x for x in gt[j] if x >= 0}
        recall.append((1.0 if not p else 0.0) if not g else len(p & g) / len(g))
    assert compute_recall(pred, gt).tolist() == recall
    assert compute_recall_tie(pred, gt, offsets, tie_ids, boundary).tolist() == \
        pytest.approx(_recall_tie_reference(pred, gt, ties, boundary))


def test_recall_tie_counts_ties_by_id():
    gt = np.array([[1, 2, 3], [4, -1, -1], [-1, -1, -1], [7, 8, 9], [20, 21, 22]])
    offsets = np.array([0, 2, 2, 2, 3, 5])
    ties = np.array([10, 11, 12, 30, 31])  # row 0: {10, 11}; row 3: {12}; row 4: {30, 31}
    boundary = np.array([1, 0, 0, 1, 2])  # row 4: 21 and 22 are at the boundary distance
    pred = np.array([[1, 10, 11], [4, 5, -1], [-1, -1, -1], [12, 12, 13], [20, 30, 31]])
    # Row 0: 1 is closer, and the ties 10 and 11 share the one boundary seat.
    # Row 1: 5 is neither in G nor a tie. Row 3: a duplicated tie counts once.
    # Row 4: two ties fill both boundary seats.
    assert compute_recall_tie(pred, gt, offsets, ties, boundary).tolist() == [2 / 3, 1.0, 1.0, 1 / 3, 1.0]


def test_recall_tie_does_not_let_a_tie_replace_a_closer_entry():
    # k = 10, the farthest entry 9 is tied with 100: returning 100 instead of
    # the nearest entry 0 misses a true neighbor.
    gt = np.arange(10)[None, :]
    offsets, ties, boundary = np.array([0, 1]), np.array([100]), np.array([1])
    nearest_replaced = np.array([[100, *range(1, 10)]])
    farthest_replaced = np.array([[*range(9), 100]])
    assert compute_recall_tie(nearest_replaced, gt, offsets, ties, boundary).tolist() == [0.9]
    assert compute_recall_tie(farthest_replaced, gt, offsets, ties, boundary).tolist() == [1.0]
    assert compute_recall_tie(gt, gt, offsets, ties, boundary).tolist() == [1.0]
    # With the last three entries at the boundary distance, the tie may take
    # the place of any of them, but not of a closer one.
    boundary3 = np.array([3])
    assert compute_recall_tie(np.array([[*range(7), 8, 9, 100]]), gt, offsets, ties, boundary3).tolist() == [1.0]
    assert compute_recall_tie(np.array([[*range(1, 10), 100]]), gt, offsets, ties, boundary3).tolist() == [0.9]
    assert compute_recall_tie(nearest_replaced, gt, offsets, ties, boundary3).tolist() == [0.9]


def test_recall_tie_on_a_short_row_is_recall():
    # Fewer than k matches: no boundary and no ties.
    gt = np.array([[3, 4, -1, -1]])
    offsets, ties, boundary = np.array([0, 0]), np.zeros(0, np.int64), np.array([0])
    for pred, expected in (([3, 4, -1, -1], 1.0), ([4, -1, -1, -1], 0.5), ([5, 6, 4, -1], 0.5)):
        assert compute_recall_tie(np.array([pred]), gt, offsets, ties, boundary).tolist() == [expected]


def test_nearest_entry_replaced_by_a_tie_in_a_problem(tmp_path):
    # End to end: a tie returned in place of the nearest entry, where the
    # nearest entry is strictly closer than the boundary, costs 1 / k.
    syn = make_problem(tmp_path / "e", permute=True)
    ids, expected, changed = {}, {}, 0
    for cp, gt in syn.gt.items():
        ids[cp] = gt.copy()
        expected[cp] = []
        for q in range(gt.shape[0]):
            ties = syn.ties[cp][q]
            if ties.size and syn.boundary[cp][q] < syn.top_k:
                ids[cp][q, 0] = ties[0]
                changed += 1
                expected[cp].append((syn.top_k - 1) / syn.top_k)
            else:
                expected[cp].append(1.0)
    assert changed > 0
    rows = evaluate(syn.root, [write_run_output(syn, tmp_path / "run", ids)], tmp_path / "out")
    for r, cp in zip(rows, syn.gt):
        assert r["status"] == "ok"
        assert r["recall_tie"] == pytest.approx(np.mean(expected[cp]))


def test_evaluator_needs_no_dataset_files(tmp_path):
    syn = make_problem(tmp_path / "e")
    run = write_run_output(syn, tmp_path / "run", syn.gt)
    syn.base_path.unlink()
    syn.query_path.unlink()
    assert [r["recall_tie"] for r in evaluate(syn.root, [run], tmp_path / "out")] == [1.0, 1.0, 1.0]


def test_rejects_an_problem_without_ties(tmp_path):
    # A problem directory written before the tie files were added.
    syn = make_problem(tmp_path / "e")
    manifest = json.loads((syn.root / "manifest.json").read_text())
    for path in syn.root.glob("checkpoints/*/gt_ties.*"):
        path.unlink()
        del manifest["files"][path.relative_to(syn.root).as_posix()]
    (syn.root / "manifest.json").write_text(json.dumps(manifest))
    run = write_run_output(syn, tmp_path / "run", syn.gt)
    with pytest.raises(FormatError, match="tie files are missing"):
        evaluate(syn.root, [run], tmp_path / "out")


def _drop_boundary(syn) -> None:
    manifest = json.loads((syn.root / "manifest.json").read_text())
    for path in syn.root.glob("checkpoints/*/gt_boundary.npy"):
        path.unlink()
        del manifest["files"][path.relative_to(syn.root).as_posix()]
    (syn.root / "manifest.json").write_text(json.dumps(manifest))


def test_problem_without_boundary_counts_is_accepted_only_without_ties(tmp_path):
    # A problem directory written before gt_boundary.npy was added.
    syn = make_problem(tmp_path / "e")
    assert any(t.size for ts in syn.ties.values() for t in ts)
    _drop_boundary(syn)
    run = write_run_output(syn, tmp_path / "run", syn.gt)
    with pytest.raises(FormatError, match="gt_boundary.npy is missing and the checkpoint has ties"):
        evaluate(syn.root, [run], tmp_path / "out")

    # Without ties, recall_tie is recall whatever the counts.
    syn = make_problem(tmp_path / "f")
    manifest = json.loads((syn.root / "manifest.json").read_text())
    for cp, ts in syn.ties.items():
        manifest["ground_truth"][cp] = put_ties(syn.root, cp, [np.zeros(0, np.int64)] * len(ts))
        for name in ("gt_ties.offsets.npy", "gt_ties.ids.npy"):
            rel = f"checkpoints/{cp}/{name}"
            manifest["files"][rel] = hashlib.sha256((syn.root / rel).read_bytes()).hexdigest()
    (syn.root / "manifest.json").write_text(json.dumps(manifest))
    _drop_boundary(syn)
    ids = {cp: np.concatenate([gt[:, 1:], np.full((gt.shape[0], 1), -1)], axis=1) for cp, gt in syn.gt.items()}
    rows = evaluate(syn.root, [write_run_output(syn, tmp_path / "run2", ids)], tmp_path / "out2")
    assert all(r["recall_tie"] == r["recall"] < 1.0 for r in rows)


@pytest.mark.parametrize("value, message", [(0, "outside"), (6, "outside"), (-1, "outside")])
def test_rejects_boundary_counts_that_break_the_format(tmp_path, value, message):
    syn = make_problem(tmp_path / "e")
    cp = next(iter(syn.gt))
    rel = f"checkpoints/{cp}/gt_boundary.npy"
    boundary = syn.boundary[cp].copy()
    full = np.flatnonzero(np.all(syn.gt[cp] >= 0, axis=1))
    boundary[full[0]] = value
    np.save(syn.root / rel, boundary)
    manifest = json.loads((syn.root / "manifest.json").read_text())
    manifest["files"][rel] = hashlib.sha256((syn.root / rel).read_bytes()).hexdigest()
    (syn.root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(FormatError, match=message):
        evaluate(syn.root, [write_run_output(syn, tmp_path / "run", syn.gt)], tmp_path / "out")


def test_rejects_tampered_ties(tmp_path):
    syn = make_problem(tmp_path / "e")
    run = write_run_output(syn, tmp_path / "run", syn.gt)
    path = next(syn.root.glob("checkpoints/*/gt_ties.ids.npy"))
    np.save(path, np.append(np.load(path), 0))
    with pytest.raises(FormatError, match="SHA-256 mismatch"):
        evaluate(syn.root, [run], tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("tamper, message", [
    ("in_gt", "also in the ground truth row"),
    ("descending", "not strictly ascending"),
    ("out_of_range", "tie ID out of range"),
])
def test_rejects_inconsistent_ties_with_matching_digests(tmp_path, tamper, message):
    # The evaluator trusts the ties for recall_tie, so ties that break the
    # format are rejected even when manifest.files was rewritten to match.
    syn = make_problem(tmp_path / "e")
    cp = next(iter(syn.gt))
    gt = syn.gt[cp]
    others = np.setdiff1d(np.arange(len(syn.tags)), gt[0])
    row0 = {"in_gt": gt[0][:1], "descending": others[1::-1], "out_of_range": np.array([len(syn.tags)])}[tamper]
    manifest = json.loads((syn.root / "manifest.json").read_text())
    manifest["ground_truth"][cp] = put_ties(syn.root, cp, [row0] + [np.zeros(0)] * (gt.shape[0] - 1))
    for name in ("gt_ties.offsets.npy", "gt_ties.ids.npy"):
        rel = f"checkpoints/{cp}/{name}"
        manifest["files"][rel] = hashlib.sha256((syn.root / rel).read_bytes()).hexdigest()
    (syn.root / "manifest.json").write_text(json.dumps(manifest))
    run = write_run_output(syn, tmp_path / "run", syn.gt)
    with pytest.raises(FormatError, match=message):
        evaluate(syn.root, [run], tmp_path / "out")


def test_rejects_output_of_another_manifest(tmp_path):
    syn = make_problem(tmp_path / "e")
    run = write_run_output(syn, tmp_path / "run", syn.gt)
    summary = json.loads((run / "summary.json").read_text())
    summary["manifest_sha256"] = "0" * 64
    (run / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(FormatError):
        evaluate(syn.root, [run], tmp_path / "out")
