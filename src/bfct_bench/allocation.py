"""Composite conditions with an allocated label frequency (``condition_generation``).

With ``condition_generation`` in the config, a condition of one label (or
``label_any``) predicate and one range predicate is drawn label first:

1. **Label.** The label condition targets the frequency
   ``f_target = s ** label_selectivity_power``, so that the label and the range
   both cut the IDs (on a log scale, equally for the power 0.5).
   - ``label_mode: single``: one label, drawn uniformly from the labels of the
     smallest count at least ``f_target``.
   - ``label_mode: multiple``: a set of labels. The labels of count at most
     ``min((1 + label_band) * f_target * N, N)`` are added in a random order,
     each only if it covers new IDs and keeps the union within that bound,
     until the union reaches ``f_target``. A first label already in the band gives a
     single label. Labels that end up fully covered by the others are removed.
     The draw is repeated (at most ``max_retries`` times) if the union stays
     below ``f_target``.
   At ``s = 1`` the label condition must match every ID (``f_target = 1``):
   a label every ID holds (single), or labels that together cover every ID
   (multiple).
2. **Range.** The interval is drawn among the IDs ``L`` that match the label
   condition, sorted by the attribute value: it holds about
   ``c = round_half_up(s * N)`` of them, so that the condition matches about
   ``s`` of the IDs whatever the correlation of the two attributes.
3. **Acceptance.** The whole condition must pass the acceptance test; the
   interval is redrawn (the label condition is kept) at most ``max_retries``
   times. If none passes (the label condition's IDs tie on few values of the
   range attribute, say), the label condition is redrawn, at most
   ``max_retries`` times. A query that passes with its first label condition
   draws the same random numbers as without this rule.

Speed: every ID is identified by its position in the range attribute's sorted
order (its *rank*). The interval only needs two operations on the ranks of
``L``: how many lie below a rank, and the ``k``-th one.

- ``single``: each label's sorted ranks replace its posting list the first
  time the label is used, and both operations are binary searches in them
  (``SortedRanks``).
- ``multiple``: the IDs are grouped into *atoms*, the IDs holding exactly the
  same labels (a few thousand on real label attributes). A label set is drawn
  on the atoms, so the draw itself does not depend on ``N``. The two
  operations use the count of the set's IDs per block of ranks, then look at
  one block (``AtomRanks``); the counts per block are summed over the
  (atom, block) pairs of the chosen atoms only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .attributes import LabelColumn, NumericColumn, round_half_up
from .conditions import (
    LabelRanks,
    LabelStats,
    Predicate,
    RangeStats,
    RankSet,
    SortedRanks,
    accepted,
    summarize,
)

LABEL_MODES = ("single", "multiple")
DEFAULT_POWER = 0.5
DEFAULT_BAND = 0.25

# Ranks per block of AtomRanks (a power of two).
BLOCK_BITS = 12

# Relative distance within which an ID-count bound is taken to be the whole
# number next to it (snap_count).
COUNT_SNAP_TOL = 1e-9


def snap_count(x: float) -> float:
    """``x``, or the whole number next to it when within ``COUNT_SNAP_TOL`` (relative).

    The ID-count bounds ``s ** power * N`` are products of floats: a bound
    that is a whole number exactly can come out just off it
    (``0.0049 ** 0.5 * 1000 = 69.99999999999999``), which would reject the
    union or the label count equal to it.
    """

    r = round(x)
    return float(r) if abs(x - r) <= COUNT_SNAP_TOL * max(1.0, abs(x)) else x


class Atoms:
    """The IDs of a label attribute grouped by their exact set of labels, by rank.

    ``of_rank[r]`` is the atom of the ID of rank ``r``, ``size[a]`` the IDs of
    atom ``a`` and ``label_atoms[l]`` the atoms whose IDs hold label ``l``.
    ``entry_*`` is the number of IDs of each atom per block of ranks, for the
    pairs (atom, block) that have any, sorted by atom then block; the pairs of
    atom ``a`` are ``entry_offsets[a] .. entry_offsets[a + 1] - 1``.
    """

    def __init__(self, postings: list[np.ndarray], count: int, rank_of_id: np.ndarray) -> None:
        # Each ID's label set is keyed by two 64-bit sums of a random number per
        # label (wrapping), then the grouping is checked exactly below, so the
        # result does not depend on these numbers.
        keys = np.zeros((count, 2), dtype=np.uint64)
        salt = np.random.default_rng(0).integers(0, 2**63, size=(len(postings), 2), dtype=np.uint64) * 2 + 1
        for label, ids in enumerate(postings):
            keys[ids] += salt[label]
        _, atom_of_id, size = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        del keys
        atom_of_id = atom_of_id.reshape(-1).astype(np.int32)
        self.size = size.astype(np.int64)
        natoms = int(self.size.size)
        self.label_atoms: list[np.ndarray] = []
        for label, ids in enumerate(postings):
            held = np.bincount(atom_of_id[ids], minlength=natoms)
            atoms = np.flatnonzero(held)
            # Every ID of an atom holds the label, or none does.
            if not np.array_equal(held[atoms], self.size[atoms]):
                raise RuntimeError(f"label {label}: two label sets share a key; the atoms are not exact")
            self.label_atoms.append(atoms.astype(np.int32))
        self.of_rank = np.empty(count, dtype=np.int32)
        self.of_rank[rank_of_id] = atom_of_id
        del atom_of_id
        self.nblocks = (count >> BLOCK_BITS) + 1
        pair = self.of_rank.astype(np.int64) * self.nblocks + (np.arange(count, dtype=np.int64) >> BLOCK_BITS)
        pair, entry_count = np.unique(pair, return_counts=True)
        self.entry_atom = (pair // self.nblocks).astype(np.int32)
        self.entry_block = (pair % self.nblocks).astype(np.int32)
        self.entry_count = entry_count.astype(np.float64)  # bincount weights; exact below 2 ** 53
        # np.unique sorts the pairs, so by atom then block.
        self.entry_offsets = np.searchsorted(self.entry_atom, np.arange(natoms + 1, dtype=np.int32))


class AtomRanks:
    """The ranks of the IDs of a set of atoms (``selected``), with their count per block of ranks."""

    def __init__(self, atoms: Atoms, selected: np.ndarray, size: int) -> None:
        self.atoms, self.selected, self.size = atoms, selected, size
        # The (atom, block) pairs of the selected atoms: each atom's run of
        # entry_offsets, concatenated without a Python loop.
        chosen = np.flatnonzero(selected)
        starts = atoms.entry_offsets[chosen]
        lengths = atoms.entry_offsets[chosen + 1] - starts
        run_starts = np.cumsum(lengths) - lengths  # where each atom's run begins in the concatenation
        entries = np.arange(int(lengths.sum()), dtype=np.int64) + np.repeat(starts - run_starts, lengths)
        per_block = np.bincount(atoms.entry_block[entries], weights=atoms.entry_count[entries],
                                minlength=atoms.nblocks)
        self.cum = np.zeros(atoms.nblocks + 1, dtype=np.int64)
        np.cumsum(np.rint(per_block).astype(np.int64), out=self.cum[1:])
        assert int(self.cum[-1]) == size

    def below(self, rank: int) -> int:
        b = rank >> BLOCK_BITS
        start = b << BLOCK_BITS
        return int(self.cum[b]) + int(np.count_nonzero(self.selected[self.atoms.of_rank[start:rank]]))

    def select(self, k: int) -> int:
        b = int(np.searchsorted(self.cum, np.int64(k), side="right")) - 1  # cum[b] <= k < cum[b + 1]
        start = b << BLOCK_BITS
        inside = np.flatnonzero(self.selected[self.atoms.of_rank[start:start + (1 << BLOCK_BITS)]])
        return start + int(inside[k - int(self.cum[b])])


@dataclass
class AllocatedResult:
    values: dict[str, dict]  # predicate ID -> filters.jsonl value
    realized: float  # fraction of the IDs that match the whole condition
    retries: int  # interval draws, over every label condition drawn
    label_count: int  # labels named by the label condition
    label_frequency: float  # f: fraction of the IDs that match the label condition
    range_frequency: float  # g: fraction of the IDs that match the interval alone
    label_draws: int  # label (set) draws, over every label condition drawn (1 for a single label)
    label_redraws: int  # label conditions given up after max_retries intervals failed

    def record(self) -> dict:
        """The per-query line of ``generation.jsonl``."""

        return {"label_count": self.label_count, "label_frequency": self.label_frequency,
                "range_frequency": self.range_frequency, "realized": self.realized,
                "label_draws": self.label_draws, "label_redraws": self.label_redraws,
                "range_draws": self.retries}


class AllocatedSampler:
    """Draws the conditions of one label and one range predicate, label first (see the module docstring)."""

    def __init__(self, predicates: list[Predicate], columns: dict, count: int, mode: str, power: float,
                 band: float, abs_tol: float, rel_tol: float, max_retries: int) -> None:
        labels = [p for p in predicates if p.kind in ("label", "label_any")]
        ranges = [p for p in predicates if p.kind == "range"]
        assert len(labels) == 1 and len(ranges) == 1 and len(predicates) == 2, "validated by the config"
        assert mode in LABEL_MODES
        self.label, self.range = labels[0], ranges[0]
        self.count, self.mode, self.power, self.band = count, mode, power, band
        self.abs_tol, self.rel_tol, self.max_retries = abs_tol, rel_tol, max_retries
        label_column: LabelColumn = columns[self.label.attribute]
        range_column: NumericColumn = columns[self.range.attribute]
        self.stats = RangeStats(range_column)
        self.labels = LabelStats(label_column, keep_postings=True, need_disjoint=False)
        self.counts = self.labels.counts
        # single: per label, its sorted ranks, made on first use (they replace the posting list).
        self.label_ranks: LabelRanks | None = None
        # multiple: the atoms, which replace the posting lists.
        self.atoms: Atoms | None = None
        if mode == "single":
            self.label_ranks = LabelRanks(self.labels, self.stats)
        else:
            assert self.labels.postings is not None
            self.atoms = Atoms(self.labels.postings, count, self.stats.rank_of_id())
            self.labels.postings = None
        # Per target, the labels a query may name (single: the nearest group; multiple: the pool).
        self.candidate_cache: dict[float, np.ndarray] = {}

    # -- label condition ---------------------------------------------------

    def label_target(self, target: float) -> float:
        return target ** self.power

    def bounds(self, target: float) -> tuple[float, float]:
        """``(lo, hi)``: the ID counts a label condition must reach and (multiple) may not exceed.

        Both are snapped to a whole number when within float error of it (``snap_count``).
        """

        lo = snap_count(self.label_target(target) * self.count)
        # hi is at most N, so that s = 1 (lo = N) is reachable. The cap only
        # binds when (1 + band) * lo reaches N: with the default band of 0.25,
        # for s >= 0.64 only.
        return lo, min(snap_count((1.0 + self.band) * lo), float(self.count))

    def candidates(self, target: float) -> np.ndarray:
        if target not in self.candidate_cache:
            counts = self.counts
            if self.mode == "single":
                lo, _ = self.bounds(target)
                ok = np.flatnonzero(counts >= lo)
                # The labels of the smallest count among them (several when counts tie).
                group = ok[counts[ok] == counts[ok].min()] if ok.size else ok
            else:
                _, hi = self.bounds(target)
                group = np.flatnonzero((counts > 0) & (counts <= hi))
            self.candidate_cache[target] = group
        return self.candidate_cache[target]

    def check_feasible(self, target: float) -> None:
        """Fail before drawing anything if no label condition can be drawn at ``target``.

        For ``multiple`` the checks are necessary only: whether some label set
        falls in ``[lo, hi]`` is known only by drawing (``draw_set`` fails then).
        """

        where = f"selectivity {target}"
        f_target = self.label_target(target)
        group = self.candidates(target)
        if self.mode == "single":
            if group.size == 0:
                freqs = sorted({round(float(f), 6) for f in self.labels.frequencies if f > 0})
                raise ValueError(f"{where}: no label of attribute {self.label.attribute!r} has a frequency of at "
                                 f"least {f_target:.6g} (label frequencies: {freqs})")
            return
        lo, hi = self.bounds(target)
        # The union is a whole number of IDs in [lo, hi] (draw_set). A band of
        # 0 leaves room only when lo is a whole number.
        if math.ceil(lo) > math.floor(hi):
            raise ValueError(f"{where}: no whole number of IDs lies between the label target {f_target:.6g} "
                             f"({lo:.6g} IDs) and the band's upper bound {hi / self.count:.6g} ({hi:.6g} IDs); "
                             f"widen label_band")
        # The pool's union: the most any label set of the pool can cover.
        assert self.atoms is not None
        seen = np.zeros(self.atoms.size.size, dtype=bool)
        for label in group.tolist():
            seen[self.atoms.label_atoms[label]] = True
        covered = int(self.atoms.size[seen].sum())
        if covered < lo:
            raise ValueError(f"{where}: the labels of attribute {self.label.attribute!r} of frequency at most "
                             f"{hi / self.count:.6g} cover {covered / self.count:.6g} together, below the label "
                             f"target {f_target:.6g}")

    def draw_single(self, target: float, rng: np.random.Generator) -> tuple[list[int], SortedRanks, int]:
        assert self.label_ranks is not None
        group = self.candidates(target)
        label = int(group[rng.integers(group.size)])
        return [label], self.label_ranks.get(label), 1

    def draw_set(self, target: float, rng: np.random.Generator) -> tuple[list[int], AtomRanks, int]:
        """A label set within the band, its IDs (as ranks), and the number of draws."""

        atoms = self.atoms
        assert atoms is not None
        lo, hi = self.bounds(target)
        pool = self.candidates(target)
        best = 0
        for attempt in range(1, self.max_retries + 1):
            held_by = np.zeros(atoms.size.size, dtype=np.int32)  # per atom, the chosen labels its IDs hold
            chosen: list[int] = []
            union = 0
            for label in rng.permutation(pool).tolist():
                if union >= lo:
                    break
                a = atoms.label_atoms[label]
                held = held_by[a]
                fresh = int(atoms.size[a[held == 0]].sum())
                if fresh == 0 or union + fresh > hi:
                    continue
                held_by[a] = held + 1
                union += fresh
                chosen.append(label)
            if union >= lo:
                chosen = self.drop_redundant(chosen, held_by)
                return chosen, AtomRanks(atoms, held_by > 0, union), attempt
            best = max(best, union)
        raise ValueError(f"selectivity {target}: no label set of attribute {self.label.attribute!r} reached the "
                         f"label target {lo / self.count:.6g} within {hi / self.count:.6g} in {self.max_retries} "
                         f"tries (best {best / self.count:.6g})")

    def drop_redundant(self, chosen: list[int], held_by: np.ndarray) -> list[int]:
        """``chosen`` without the labels whose IDs the other labels cover (in drawing order).

        ``held_by`` (per atom, the chosen labels its IDs hold) is updated.
        """

        assert self.atoms is not None
        kept = []
        for label in chosen:
            a = self.atoms.label_atoms[label]
            # Every ID of the label is also held by another remaining label.
            # held_by counts the remaining labels only, so the last one always
            # holds IDs no other does and is kept.
            if np.all(held_by[a] >= 2):
                held_by[a] -= 1
                continue
            kept.append(label)
        assert kept
        return kept

    # -- range condition ---------------------------------------------------

    def draw_interval(self, ids: RankSet, c: int, rng: np.random.Generator) -> tuple[float, float, int, int]:
        """One interval over about ``c`` of the label condition's IDs ``ids`` (``RangeStats.draw``).

        Returns ``(low, high, matched, in_range)``: the endpoints, the IDs of
        ``ids`` inside, and the IDs inside over every ID.
        """

        iv = self.stats.draw(ids, c, rng)
        prefix = self.stats.prefix
        return iv.low, iv.high, iv.last - iv.first, int(prefix[iv.hi_idx + 1] - prefix[iv.lo_idx])

    # -- the condition -----------------------------------------------------

    def sample(self, target: float, rng: np.random.Generator) -> AllocatedResult:
        label_draws = interval_draws = 0
        best: tuple[float, float] | None = None
        best_realized = 0.0
        for redraws in range(self.max_retries):
            ids: SortedRanks | AtomRanks
            if self.mode == "single":
                chosen, ids, draws = self.draw_single(target, rng)
            else:
                chosen, ids, draws = self.draw_set(target, rng)
            label_draws += draws
            values: dict[str, dict] = {self.label.id: {"labels": sorted(chosen)}}
            n_label = ids.size
            c = int(min(max(round_half_up(target * self.count), 1), n_label))
            for _ in range(self.max_retries):
                interval_draws += 1
                low, high, matched, in_range = self.draw_interval(ids, c, rng)
                realized = matched / self.count
                if accepted(realized, target, self.abs_tol, self.rel_tol):
                    values[self.range.id] = {"intervals": [[low, high]]}
                    return AllocatedResult(values, realized, interval_draws, len(chosen), n_label / self.count,
                                           in_range / self.count, label_draws, redraws)
                err = abs(realized - target)
                if best is None or (err, err / target) < best:
                    best, best_realized = (err, err / target), realized
            if self.mode == "single" and self.candidates(target).size == 1:
                break  # the same label again would fail again
        raise ValueError(f"selectivity {target}: no interval passed the acceptance test in {self.max_retries} "
                         f"tries for each of {redraws + 1} label conditions (best realized {best_realized}); the "
                         f"IDs of the label conditions may tie on few values of attribute "
                         f"{self.range.attribute!r}")

    def workload_statistics(self, records: list[dict], target: float) -> tuple[dict[str, float], str]:
        """The ``manifest.workloads`` statistics of a workload and its log text.

        ``records`` are the evaluated queries' ``AllocatedResult.record()``.
        ``range_in_label`` is the fraction of the label condition's IDs that
        the interval keeps, ``label_in_range`` the fraction of the interval's
        IDs that the label condition keeps: one near 1 means that predicate
        hardly cuts. With one label and one range predicate, the condition
        without the range matches ``label_frequency`` and the one without the
        label ``range_frequency``.
        """

        def column(name: str) -> np.ndarray:
            return np.array([r[name] for r in records], dtype=np.float64)

        label_target = self.label_target(target)
        realized, f, g = column("realized"), column("label_frequency"), column("range_frequency")
        labels = column("label_count")
        out: dict[str, float] = {"label_frequency_target": label_target,
                                 "label_single_fraction": float(np.mean(labels == 1))}
        for name, arr in (("label_count", labels), ("label_frequency", f), ("label_overshoot", f / label_target - 1),
                          ("range_frequency", g), ("range_in_label", realized / f), ("label_in_range", realized / g),
                          ("label_draws", column("label_draws")), ("label_redraws", column("label_redraws"))):
            out.update({f"{name}_{k}": v for k, v in summarize(arr).items()})
        message = (f", labels mean {out['label_count_mean']:.3g} (single {out['label_single_fraction']:.3g}), "
                   f"label frequency mean {out['label_frequency_mean']:.4g} (target {label_target:.4g})")
        return out, message
