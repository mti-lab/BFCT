"""Tests of the allocated composite conditions (condition_generation)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bfct_bench.allocation import AllocatedSampler, AtomRanks
from bfct_bench.attributes import LabelColumn, NumericColumn
from bfct_bench.conditions import AllRanks, Predicate, RangeStats, SortedRanks
from bfct_bench.generate import ConfigError, load_config
from bfct_bench.problem import Problem, load_vectors
from synthetic import brute_force
from test_generate import gen, write_config

# Synthetic labels of fixed frequencies (as SIFT10M) and a numeric attribute
# with few values, so that intervals end on ties.
CONFIG_SINGLE = {
    "name": "alloc_single", "seed": 3, "dataset": {"name": "synthetic", "metric": "l2"}, "top_k": 5,
    "attributes": [
        {"name": "tag", "kind": "label", "cardinality": 6, "distribution": "frequency_groups",
         "frequencies": [0.8, 0.4, 0.1]},
        {"name": "price", "kind": "numeric", "dtype": "int32", "distribution": "uniform", "min": 0, "max": 49},
    ],
    "predicates": [{"id": "A", "attribute": "tag"}, {"id": "B", "attribute": "price"}],
    "selectivities": [0.5, 0.1, 0.02, 0.005],
    "condition_generation": {"label_mode": "single"},
}

# Overlapping labels (drawn independently): eight of frequency 0.15, which
# together reach sqrt(0.5) only as a set, two of 0.1, which reach sqrt(0.01)
# alone, and two rarer ones. Named with match: any.
CONFIG_MULTIPLE = {
    "name": "alloc_multiple", "seed": 4, "dataset": {"name": "synthetic", "metric": "l2"}, "top_k": 5,
    "attributes": [
        {"name": "tag", "kind": "label", "cardinality": 12, "distribution": "frequency_groups",
         "frequencies": [0.15] * 8 + [0.1] * 2 + [0.02, 0.01]},
        {"name": "price", "kind": "numeric", "dtype": "int32", "distribution": "uniform", "min": 0, "max": 199},
    ],
    "predicates": [{"id": "A", "attribute": "tag", "match": "any"}, {"id": "B", "attribute": "price"}],
    "selectivities": [0.5, 0.1, 0.01],
    "condition_generation": {"label_mode": "multiple", "label_band": 0.3},
}


def copy(cfg: dict) -> dict:
    return json.loads(json.dumps(cfg))


@pytest.mark.parametrize("change,message", [
    (lambda c: c["condition_generation"].pop("label_mode"), "missing keys"),
    (lambda c: c["condition_generation"].update(label_mode="any"), "label_mode must be one of"),
    (lambda c: c["condition_generation"].update(label_selectivity_power=1.0), r"must be in \(0, 1\)"),
    (lambda c: c["condition_generation"].update(label_band=-0.1), "label_band must be >= 0"),
    (lambda c: c["condition_generation"].update(extra=1), "unknown keys"),
    (lambda c: c["predicates"].pop(0), "exactly one label predicate and one range predicate"),
    (lambda c: c["attributes"].append({"name": "w", "kind": "numeric", "dtype": "int32", "distribution": "uniform",
                                       "min": 0, "max": 9}) or c["predicates"].append({"id": "C", "attribute": "w"}),
     "exactly one label predicate and one range predicate"),
    (lambda c: c["predicates"][0].pop("match"), "multiple needs match: any"),
])
def test_config_errors(tmp_path, change, message):
    cfg = copy(CONFIG_MULTIPLE)
    change(cfg)
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path / "c.yaml", cfg))


def test_single_rejects_label_band(tmp_path):
    cfg = copy(CONFIG_SINGLE)
    cfg["condition_generation"]["label_band"] = 0.5
    with pytest.raises(ConfigError, match="label_band applies to label_mode multiple only"):
        load_config(write_config(tmp_path / "c.yaml", cfg))


def test_defaults_are_filled_only_when_the_block_is_given(tmp_path):
    cfg = load_config(write_config(tmp_path / "a.yaml", CONFIG_SINGLE))
    # single has no label_band, so the block (and the problem's cache key) holds none.
    assert cfg["condition_generation"] == {"label_mode": "single", "label_selectivity_power": 0.5}
    multiple = copy(CONFIG_MULTIPLE)
    del multiple["condition_generation"]["label_band"]
    assert load_config(write_config(tmp_path / "m.yaml", multiple))["condition_generation"] == {
        "label_mode": "multiple", "label_selectivity_power": 0.5, "label_band": 0.25}
    without = copy(CONFIG_SINGLE)
    del without["condition_generation"]
    assert "condition_generation" not in load_config(write_config(tmp_path / "b.yaml", without))


def check_problem(tmp_path, tool, cfg) -> tuple[Problem, dict[str, list[dict]]]:
    """Generate ``cfg`` and check every condition, its statistics and the ground truth by brute force.

    Returns the problem and, per workload, the per-query facts measured here.
    """

    out, base_path, query_path = gen(tmp_path, tool, cfg)
    exp = Problem(out)
    exp.verify_files()
    base = np.asarray(load_vectors(base_path, "fvecs"))
    queries = np.asarray(load_vectors(query_path, "fvecs"))
    n = base.shape[0]
    all_ids = np.arange(n)
    tag_masks = label_masks(exp, n)
    price = np.load(out / "attributes/price.npy")
    facts: dict[str, list[dict]] = {}
    for op in exp.ops[1:]:
        wid = op["workload"]
        workload = exp.workloads[wid]
        target = workload["selectivity_target"]
        gt = exp.ground_truth(op["checkpoint"])
        matches = exp.matches(op["checkpoint"])
        records = [json.loads(line) for line in (out / f"workloads/{wid}/generation.jsonl").read_text().splitlines()]
        assert len(records) == queries.shape[0]
        facts[wid] = []
        for q, cond in enumerate(exp.conditions(wid)):
            labels = cond.values["A"]["labels"]
            (low, high), = cond.values["B"]["intervals"]
            label_mask = np.logical_or.reduce([tag_masks[label] for label in labels])
            range_mask = (price >= low) & (price <= high)
            mask = cond.matches(all_ids, exp.predicates, exp.attributes)
            assert np.array_equal(mask, label_mask & range_mask)
            c = int(np.floor(target * n + 0.5))
            # The count is that of the value boundary closest to c among the
            # label condition's IDs, so the error is within one group of ties.
            ties = np.bincount(price[label_mask]).max()
            assert abs(int(mask.sum()) - c) <= ties
            assert matches[q] == mask.sum()
            assert np.array_equal(gt[q], brute_force(base, queries[q], mask, exp.top_k))
            rec = records[q]
            assert rec["label_count"] == len(labels)
            assert rec["label_frequency"] == pytest.approx(label_mask.mean(), abs=1e-15)
            assert rec["range_frequency"] == pytest.approx(range_mask.mean(), abs=1e-15)
            assert rec["realized"] == pytest.approx(mask.mean(), abs=1e-15)
            assert rec["label_redraws"] == 0
            facts[wid].append({"labels": labels, "label_mask": label_mask})
        evaluated = facts[wid]
        assert workload["label_count_mean"] == pytest.approx(np.mean([len(f["labels"]) for f in evaluated]))
        assert workload["label_frequency_target"] == pytest.approx(target ** 0.5)
        assert workload["label_single_fraction"] == pytest.approx(
            np.mean([len(f["labels"]) == 1 for f in evaluated]))
    return exp, facts


def label_masks(exp: Problem, n: int) -> list[np.ndarray]:
    """Per label of ``tag``, which IDs hold it."""

    offsets = np.load(exp.root / "attributes/tag.offsets.npy")
    labels = np.load(exp.root / "attributes/tag.labels.npy")
    ids = np.repeat(np.arange(n), np.diff(offsets))
    masks = []
    for label in range(int(labels.max()) + 1):
        mask = np.zeros(n, dtype=bool)
        mask[ids[labels == label]] = True
        masks.append(mask)
    return masks


def test_single_label_is_the_nearest_frequency_at_least_the_target(tmp_path, ground_truth_tool):
    exp, facts = check_problem(tmp_path, ground_truth_tool, CONFIG_SINGLE)
    n = 2000
    for wid, rows in facts.items():
        target = exp.workloads[wid]["selectivity_target"]
        # Frequencies 0.8, 0.4 and 0.1: the smallest at least sqrt(target).
        expected = min(f for f in (0.8, 0.4, 0.1) if f >= target ** 0.5)
        assert {len(r["labels"]) for r in rows} == {1}
        assert {int(r["label_mask"].sum()) for r in rows} == {round(expected * n)}
        # Labels of equal frequency are all drawn (not the smallest ID).
        assert len({r["labels"][0] for r in rows}) == 2
        assert exp.workloads[wid]["label_count_mean"] == 1


def test_multiple_label_sets_fall_in_the_band_without_redundant_labels(tmp_path, ground_truth_tool):
    exp, facts = check_problem(tmp_path, ground_truth_tool, CONFIG_MULTIPLE)
    tag_masks = label_masks(exp, 2000)
    for wid, rows in facts.items():
        target = exp.workloads[wid]["selectivity_target"]
        lo = target ** 0.5 * 2000
        for r in rows:
            union = int(r["label_mask"].sum())
            assert lo <= union <= 1.3 * lo
            # Each label holds an ID no other label of the set holds.
            for label in r["labels"]:
                others = np.zeros(2000, dtype=bool)
                for other in r["labels"]:
                    if other != label:
                        others |= tag_masks[other]
                assert (tag_masks[label] & ~others).any()
        sizes = [len(r["labels"]) for r in rows]
        if target == 0.01:
            assert 1 in sizes  # a label of 0.1 reaches the target alone
        if target == 0.5:
            assert min(sizes) >= 6  # overlapping labels of 0.15 reach 0.707
        assert exp.workloads[wid]["label_overshoot_max"] <= 0.3 + 1e-12


@pytest.mark.parametrize("cardinality,frequencies,full_label_count", [
    (7, [0.8, 0.4, 0.1, 1.0], 1),
    (8, [1.0, 0.8, 0.4, 0.1], 2),
], ids=["one-full-label", "two-full-labels"])
def test_full_selectivity_single_names_the_label_every_id_holds(
    tmp_path, ground_truth_tool, cardinality, frequencies, full_label_count,
):
    # The full-frequency group may have one rank, or two as in the SIFT experiments.
    cfg = copy(CONFIG_SINGLE)
    cfg["attributes"][0].update(cardinality=cardinality, frequencies=frequencies)
    cfg["selectivities"] = [0.5, 1.0]
    exp, facts = check_problem(tmp_path, ground_truth_tool, cfg)
    n = 2000
    rows = facts["composite_sel_1"]
    assert all(r["label_mask"].all() and len(r["labels"]) == 1 for r in rows)
    full_labels = {i for i, mask in enumerate(label_masks(exp, n)) if mask.all()}
    assert len(full_labels) == full_label_count
    assert {r["labels"][0] for r in rows} == full_labels
    assert exp.workloads["composite_sel_1"]["selectivity_realized"] == 1.0
    # Below s = 1 the labels of frequency 1 are not the nearest: 0.8 for sqrt(0.5).
    assert {int(r["label_mask"].sum()) for r in facts["composite_sel_0p5"]} == {round(0.8 * n)}
    # The interval covers the whole value range, endpoints at its extremes.
    price = np.load(exp.root / "attributes/price.npy")
    for cond in exp.conditions("composite_sel_1"):
        assert cond.values["B"]["intervals"] == [[float(price.min()), float(price.max())]]


def test_full_selectivity_appended_keeps_the_earlier_workloads(tmp_path, ground_truth_tool):
    cfg = copy(CONFIG_SINGLE)
    cfg["attributes"][0].update(cardinality=7, frequencies=[0.8, 0.4, 0.1, 1.0])
    a, _, _ = gen(tmp_path, ground_truth_tool, cfg, name="a")
    cfg["selectivities"] = cfg["selectivities"] + [1.0]
    b, _, _ = gen(tmp_path, ground_truth_tool, cfg, name="b")
    files_a = json.loads((a / "manifest.json").read_text())["files"]
    files_b = json.loads((b / "manifest.json").read_text())["files"]
    shared = {path: digest for path, digest in files_a.items() if path.startswith(("workloads/", "attributes/"))}
    assert shared and all(files_b[path] == digest for path, digest in shared.items())


def test_full_selectivity_multiple_covers_every_id():
    n = 1000
    preds = [Predicate("A", "tag", "label_any"), Predicate("B", "x", "range")]
    values = np.random.default_rng(3).integers(0, 50, size=n)
    sampler = AllocatedSampler(preds, disjoint_columns(n, 100, values), n, "multiple", 0.5, 0.25, 0.05, 0.5, 5)
    assert sampler.bounds(1.0) == (float(n), float(n))
    sampler.check_feasible(1.0)
    rng = np.random.default_rng(0)
    for _ in range(10):
        res = sampler.sample(1.0, rng)
        assert res.values["A"]["labels"] == list(range(10)) and res.label_draws == 1
        assert res.values["B"]["intervals"] == [[float(values.min()), float(values.max())]]
        assert res.realized == res.label_frequency == res.range_frequency == 1.0


def test_full_selectivity_fails_when_some_id_holds_no_label():
    n = 1000
    preds = [Predicate("A", "tag", "label_any"), Predicate("B", "x", "range")]
    columns = disjoint_columns(n, 100, np.arange(n))
    columns["tag"] = LabelColumn(columns["tag"].postings[:-1], n)  # IDs 900.. hold no label
    with pytest.raises(ValueError, match="cover 0.9 together, below the label target 1"):
        AllocatedSampler(preds, columns, n, "multiple", 0.5, 0.25, 0.05, 0.5, 5).check_feasible(1.0)
    single = AllocatedSampler([Predicate("A", "tag", "label"), preds[1]], columns, n, "single", 0.5, 0.25,
                              0.05, 0.5, 5)
    with pytest.raises(ValueError, match="no label of attribute 'tag' has a frequency of at least 1"):
        single.check_feasible(1.0)


def test_unreachable_targets_fail_before_writing(tmp_path, ground_truth_tool):
    cfg = copy(CONFIG_SINGLE)
    cfg["attributes"][0]["frequencies"] = [0.4, 0.1]
    cfg["selectivities"] = [0.5]  # sqrt(0.5) = 0.707: no label that frequent
    with pytest.raises(ValueError, match="no label of attribute 'tag'"):
        gen(tmp_path, ground_truth_tool, cfg)
    assert not (tmp_path / "exp").exists()
    cfg = copy(CONFIG_MULTIPLE)
    cfg["attributes"][0]["frequencies"] = [0.02, 0.01]
    cfg["attributes"][0]["cardinality"] = 2
    cfg["selectivities"] = [0.1]
    with pytest.raises(ValueError, match="cover .* together, below the label target"):
        gen(tmp_path, ground_truth_tool, cfg, name="short")


def test_same_seed_same_conditions(tmp_path, ground_truth_tool):
    a, _, _ = gen(tmp_path, ground_truth_tool, CONFIG_MULTIPLE, name="a")
    b, _, _ = gen(tmp_path, ground_truth_tool, CONFIG_MULTIPLE, name="b")
    assert json.loads((a / "manifest.json").read_text())["files"] == json.loads((b / "manifest.json").read_text())["files"]


# ---------------------------------------------------------------------------
# The rank sets and the interval, against brute force


def random_columns(n: int, rng: np.random.Generator) -> tuple[LabelColumn, NumericColumn]:
    postings = [np.flatnonzero(rng.random(n) < p).astype(np.int32) for p in (0.3, 0.2, 0.1, 0.05, 0.05, 0.01)]
    return LabelColumn(postings, n), NumericColumn(rng.integers(0, 30, size=n, dtype=np.int32))


def test_atom_ranks_answer_as_sorted_ranks():
    n = 20000  # several blocks of ranks
    rng = np.random.default_rng(0)
    label_column, numeric = random_columns(n, rng)
    postings = [p.copy() for p in label_column.postings]
    preds = [Predicate("A", "tag", "label_any"), Predicate("B", "x", "range")]
    sampler = AllocatedSampler(preds, {"tag": label_column, "x": numeric}, n, "multiple", 0.5, 0.25, 1.0, 1.0, 10)
    atoms = sampler.atoms
    assert atoms is not None
    rank_of_id = np.empty(n, dtype=np.int64)
    rank_of_id[sampler.stats.order] = np.arange(n)
    for labels in ([0], [1, 3], [2, 4, 5], [0, 1, 2, 3, 4, 5]):
        expected = np.unique(np.concatenate([rank_of_id[postings[label]] for label in labels]))
        selected = np.zeros(atoms.size.size, dtype=bool)
        for label in labels:
            selected[atoms.label_atoms[label]] = True
        sets = [AtomRanks(atoms, selected, int(expected.size)), SortedRanks(expected.astype(np.int32))]
        for k in rng.integers(0, expected.size, size=200).tolist() + [0, expected.size - 1]:
            assert [s.select(k) for s in sets] == [int(expected[k])] * 2
        for rank in rng.integers(0, n + 1, size=200).tolist() + [0, n, 4096, 4095]:
            assert [s.below(rank) for s in sets] == [int(np.searchsorted(expected, rank))] * 2


def test_interval_among_the_label_ids_is_closest_to_the_count():
    n = 5000
    rng = np.random.default_rng(1)
    label_column, numeric = random_columns(n, rng)
    values = numeric.values.copy()
    preds = [Predicate("A", "tag", "label"), Predicate("B", "x", "range")]
    sampler = AllocatedSampler(preds, {"tag": label_column, "x": numeric}, n, "single", 0.5, 0.25, 1.0, 1.0, 10)
    for label in (0, 2, 5):
        assert sampler.label_ranks is not None
        ranks = sampler.label_ranks.get(label).ranks
        ids = sampler.stats.order[ranks]
        in_label = np.zeros(n, dtype=bool)
        in_label[ids] = True
        for c in (1, 7, 50, ranks.size // 2, ranks.size):
            for _ in range(30):
                low, high, matched, in_range = sampler.draw_interval(SortedRanks(ranks), c, rng)
                inside = (values >= low) & (values <= high)
                assert matched == int((inside & in_label).sum()) and in_range == int(inside.sum())
                # No endpoint equals a value, except at the ends of the value range.
                for x in (low, high):
                    assert x not in set(values.tolist()) or x in (values.min(), values.max())
                # The count is the closer of the two value boundaries around c.
                held = np.sort(values[in_label])
                start = held[held >= low][0]
                counts = [int(((held >= start) & (held <= v)).sum()) for v in np.unique(held[held >= start])]
                best = min(counts, key=lambda k: (abs(k - c), k))
                assert matched == best


# ---------------------------------------------------------------------------
# Feasibility of the band, and label conditions whose IDs tie on the range


def disjoint_columns(n: int, size: int, values: np.ndarray) -> dict:
    """``n // size`` disjoint labels of ``size`` IDs each, and the range values ``values``."""

    postings = [np.arange(i, i + size, dtype=np.int32) for i in range(0, n, size)]
    return {"tag": LabelColumn(postings, n), "x": NumericColumn(values.astype(np.int32))}


def test_band_zero_needs_a_whole_number_of_ids():
    n = 10000
    preds = [Predicate("A", "tag", "label_any"), Predicate("B", "x", "range")]
    values = np.arange(n)
    sampler = AllocatedSampler(preds, disjoint_columns(n, 100, values), n, "multiple", 0.5, 0.0, 1.0, 1.0, 20)
    # sqrt(0.1) * N = 3162.28: no union of whole IDs in [lo, lo].
    with pytest.raises(ValueError, match="no whole number of IDs lies between the label target"):
        sampler.check_feasible(0.1)
    # sqrt(0.25) * N = 5000 exactly: 50 labels of 100 reach it.
    sampler.check_feasible(0.25)
    rng = np.random.default_rng(0)
    for _ in range(20):
        res = sampler.sample(0.25, rng)
        assert res.label_frequency == 0.5 and res.label_count == 50


def test_band_zero_bound_is_snapped_to_its_whole_number():
    # sqrt(0.0049) * 1000 is 69.99999999999999 in floats, though 70 exactly.
    n = 1000
    assert 0.0049 ** 0.5 * n != 70
    preds = [Predicate("A", "tag", "label_any"), Predicate("B", "x", "range")]
    sampler = AllocatedSampler(preds, disjoint_columns(n, 10, np.arange(n)), n, "multiple", 0.5, 0.0, 1.0, 1.0, 20)
    assert sampler.bounds(0.0049) == (70.0, 70.0)
    sampler.check_feasible(0.0049)
    rng = np.random.default_rng(0)
    for _ in range(10):
        res = sampler.sample(0.0049, rng)
        assert res.label_frequency == 0.07 and res.label_count == 7
    # single: a label of exactly 70 IDs is at least the target.
    postings = [np.arange(0, 70, dtype=np.int32), np.arange(70, 170, dtype=np.int32)]
    columns = {"tag": LabelColumn(postings, n), "x": NumericColumn(np.arange(n, dtype=np.int32))}
    single = AllocatedSampler([Predicate("A", "tag", "label"), preds[1]], columns, n, "single", 0.5, 0.25,
                              1.0, 1.0, 20)
    assert single.candidates(0.0049).tolist() == [0]


def test_label_condition_is_redrawn_when_its_ids_tie_on_the_range():
    n = 1000
    # Labels 0 and 1 (500 IDs each, the nearest frequency for sqrt(0.1)): the
    # IDs of label 0 all hold one value, so no interval over them reaches 0.1.
    values = np.concatenate([np.zeros(500), np.arange(1, 501)])
    preds = [Predicate("A", "tag", "label"), Predicate("B", "x", "range")]
    sampler = AllocatedSampler(preds, disjoint_columns(n, 500, values), n, "single", 0.5, 0.25, 0.05, 0.5, 5)
    sampler.check_feasible(0.1)
    rng = np.random.default_rng(0)
    results = [sampler.sample(0.1, rng) for _ in range(100)]
    assert all(r.values["A"]["labels"] == [1] and r.realized == 0.1 for r in results)
    redrawn = [r for r in results if r.label_redraws > 0]
    assert redrawn and len(redrawn) < len(results)
    for r in results:
        # Each given-up label condition spent max_retries intervals.
        assert r.retries == 5 * r.label_redraws + 1 and r.label_draws == r.label_redraws + 1
        assert r.record()["label_redraws"] == r.label_redraws
    stats, _ = sampler.workload_statistics([r.record() for r in results], 0.1)
    assert stats["label_redraws_max"] >= 1
    # The only candidate ties: redrawing it cannot help, so one label condition fails.
    postings = [np.arange(0, 500, dtype=np.int32), np.arange(500, 1000, dtype=np.int32)[:300]]  # below sqrt(0.1)
    columns = {"tag": LabelColumn(postings, n), "x": NumericColumn(values.astype(np.int32))}
    sampler = AllocatedSampler(preds, columns, n, "single", 0.5, 0.25, 0.05, 0.5, 5)
    with pytest.raises(ValueError, match="each of 1 label conditions .* may tie on few values of attribute 'x'"):
        sampler.sample(0.1, np.random.default_rng(0))


def test_range_draw_over_every_id_is_the_default_interval():
    values = np.random.default_rng(2).integers(0, 40, size=3000).astype(np.int32)
    stats = RangeStats(NumericColumn(values))
    for target in (0.5, 0.1, 0.003):
        a, b = np.random.default_rng(5), np.random.default_rng(5)
        c = int(np.floor(target * values.size + 0.5))
        for _ in range(50):
            low, high, first, last = stats.sample(target, a)
            iv = stats.draw(AllRanks(values.size), c, b)
            assert (low, high, first, last) == (iv.low, iv.high, iv.first, iv.last)
            assert last - first == int(((values >= low) & (values <= high)).sum())
