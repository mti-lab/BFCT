"""Per-query conditions at a target selectivity.

A condition is one AND term: at most one label predicate and any number of
range predicates, each on its own attribute. For a target selectivity ``s``:

- The label predicate names one label, drawn uniformly from the candidates:
  alone, the labels whose frequency passes the acceptance test for ``s``;
  with range predicates, the labels whose frequency ``f`` is at least ``s``.
- Each of the ``m`` range predicates targets ``t = (s / f) ** (1 / m)`` of the
  IDs (``f = 1`` without a label predicate), so that the term matches about
  ``s`` of the IDs if the attributes are independent.
- The range predicates are redrawn until the whole term passes the acceptance
  test, at most ``max_retries`` times. The label is drawn once, before.

A ``label_any`` predicate (an ID matches if it has any of the labels) names one
label as above when there are candidates. When there are none (no single label
is frequent enough), it names a set of labels, added in random order:

- alone, labels are added until the union reaches ``s``, skipping a label
  that would take the union above ``s`` by more than the acceptance
  tolerances; the whole draw is repeated (at most ``max_retries`` times)
  until it passes the acceptance test;
- with range predicates, labels are added until the union is at least ``s``,
  and the union's frequency takes the place of ``f``.

An interval holds about ``t * N`` IDs from a uniformly drawn start position in
the attribute's sorted order. Its endpoints lie halfway between its extreme
values and the nearest values outside it, so that no endpoint equals an
attribute value; at either end of the value range, the endpoint is the extreme
value itself. The acceptance test of a realized selectivity ``r`` is
``|r - s| <= abs_tol`` and ``|r - s| / s <= rel_tol``; if no draw passes, the
generation fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np

from .attributes import LabelColumn, NumericColumn, check_id_count, round_half_up


def summarize(values: np.ndarray) -> dict[str, float]:
    """The mean, 95th percentile and maximum of ``values`` (``manifest.workloads`` statistics)."""

    return {"mean": float(np.mean(values)), "p95": float(np.percentile(values, 95)), "max": float(np.max(values))}


def accepted(realized: float, target: float, abs_tol: float, rel_tol: float) -> bool:
    """The acceptance test: ``|r - s| <= abs_tol`` and ``|r - s| / s <= rel_tol``."""

    err = abs(realized - target)
    return err <= abs_tol and err / target <= rel_tol


class RankSet(Protocol):
    """A set of ranks (positions in a range attribute's sorted order) of ``size`` IDs.

    The two operations ``RangeStats.draw`` needs: how many lie below a rank,
    and the ``k``-th one (0-based, ascending).
    """

    size: int

    def below(self, rank: int) -> int: ...

    def select(self, k: int) -> int: ...


class AllRanks:
    """Every rank ``0 .. size - 1``: the rank set of all IDs (``RangeStats.sample``)."""

    def __init__(self, size: int) -> None:
        self.size = size

    def below(self, rank: int) -> int:
        """How many ranks are below ``rank``."""

        return rank

    def select(self, k: int) -> int:
        """The ``k``-th rank (0-based, ascending)."""

        return k


class SortedRanks:
    """The ranks of a set of IDs as one sorted array."""

    def __init__(self, ranks: np.ndarray) -> None:
        self.ranks = ranks
        self.size = int(ranks.size)
        # Scalars are given in the array's dtype: a Python int would make
        # NumPy convert the whole array to int64 on every call.
        self.pos = ranks.dtype.type

    def below(self, rank: int) -> int:
        """How many ranks are below ``rank``."""

        return int(np.searchsorted(self.ranks, self.pos(rank)))

    def select(self, k: int) -> int:
        """The ``k``-th rank (0-based, ascending)."""

        return int(self.ranks[k])


class LabelRanks:
    """Per label, the sorted ranks of its IDs in one range attribute's order, made on first use.

    A label's ranks replace its posting list in ``labels.postings``, which the
    caller no longer needs, so that both are not held at once (the caller must
    not keep the column).
    """

    def __init__(self, labels: LabelStats, stats: RangeStats) -> None:
        assert labels.postings is not None
        self.labels = labels
        self.rank_of_id = stats.rank_of_id()
        self.cache: dict[int, SortedRanks] = {}

    def get(self, label: int) -> SortedRanks:
        ranks = self.cache.get(label)
        if ranks is None:
            postings = self.labels.postings
            assert postings is not None and postings[label] is not None
            ranks = SortedRanks(np.sort(self.rank_of_id[postings[label]]))
            self.cache[label] = ranks
            postings[label] = None
        return ranks


class Interval(NamedTuple):
    """One drawn interval (``RangeStats.draw``)."""

    low: float  # endpoints
    high: float
    first: int  # the matching IDs of the rank set are its positions [first, last)
    last: int
    lo_idx: int  # the interval covers the unique values lo_idx .. hi_idx
    hi_idx: int


class RangeStats:
    """Sorted view of one numeric attribute, shared by every query.

    Values stay in the column's dtype (int32 or float32; both widen to float64
    exactly), and IDs and positions are int32. The value at a sorted position
    is found through ``unique`` and ``prefix``, so no sorted copy of the values
    is kept.
    """

    def __init__(self, column: NumericColumn) -> None:
        values = column.values
        check_id_count(values.size)
        self.count = int(values.size)
        self.values = values  # by ID, the column's dtype
        self.order = np.argsort(values, kind="stable").astype(np.int32)  # IDs by value, ties by ID
        ordered = values[self.order]
        starts = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1  # positions where a new value begins
        self.unique = ordered[np.concatenate(([0], starts))] if self.count else ordered
        # prefix[i] = number of IDs whose value is below unique[i].
        self.prefix = np.concatenate(([0], starts, [self.count])).astype(np.int32)

    def rank_of_id(self) -> np.ndarray:
        """``rank_of_id[i]``: the position (*rank*) of ID ``i`` in ``order``, a new int32 array.

        Not kept on the object, so that a caller that no longer needs it can
        drop it (``N`` int32 values).
        """

        ranks = np.empty(self.count, dtype=np.int32)
        ranks[self.order] = np.arange(self.count, dtype=np.int32)
        return ranks

    def sample(self, target: float, rng: np.random.Generator) -> tuple[float, float, int, int]:
        """Draw one interval matching about ``target`` of the IDs.

        A start position ``r`` is drawn uniformly over the sorted IDs that
        leave room for ``c = round_half_up(target * N)`` IDs, and the interval
        starts at the value at ``r``. It ends at the value that makes its ID
        count closest to ``c`` (the smaller count on a tie). Each endpoint lies
        halfway between the interval's extreme value and the next value outside
        it, so it never equals an attribute value; at either end of the value
        range the endpoint is the extreme value itself.

        Returns ``(low, high, first, last)``: the endpoints and the positions
        ``[first, last)`` of the matching IDs in ``order``.
        """

        n = self.count
        c = int(min(max(round_half_up(target * n), 1), n))
        iv = self.draw(AllRanks(n), c, rng)
        return iv.low, iv.high, iv.first, iv.last

    def draw(self, ids: RankSet, c: int, rng: np.random.Generator) -> Interval:
        """One interval over about ``c`` of the IDs of the rank set ``ids`` (``1 <= c <= ids.size``).

        ``ids`` is ordered by rank, i.e. by value (ties by ID). A start ``r``
        is drawn uniformly among the positions of ``ids`` that leave room for
        ``c`` of them, the interval starts at the value there (with every ID of
        ``ids`` of that value) and ends at the value that makes its count of
        IDs of ``ids`` closest to ``c`` (the smaller count on a tie). The
        endpoints follow ``endpoints`` (halfway to the next value over every
        ID), so the interval holds no other ID of ``ids``. Over every ID
        (``AllRanks``) this is ``sample``.
        """

        prefix = self.prefix
        r = int(rng.integers(0, ids.size - c + 1))
        lo_idx = self.value_index(ids.select(r))
        first = ids.below(int(prefix[lo_idx]))  # the first of ids with that value
        end_idx = self.value_index(ids.select(first + c - 1))  # the value of the c-th from first
        shorter = ids.below(int(prefix[end_idx]))  # ends before that value
        longer = ids.below(int(prefix[end_idx + 1]))  # ends after it
        if shorter > first and (first + c - shorter) <= (longer - first - c):
            last = shorter
            hi_idx = self.value_index(ids.select(last - 1))
        else:
            last, hi_idx = longer, end_idx
        low, high = self.endpoints(lo_idx, hi_idx)
        return Interval(low, high, first, last, lo_idx, hi_idx)

    def endpoints(self, lo_idx: int, hi_idx: int) -> tuple[float, float]:
        """The endpoints of the interval over the unique values ``lo_idx .. hi_idx``.

        Each endpoint lies halfway between the interval's extreme value and the
        next value of the attribute outside it (over every ID), or is the
        extreme value itself at either end of the value range.
        """

        u = self.unique
        low = float(u[lo_idx]) if lo_idx == 0 else (float(u[lo_idx - 1]) + float(u[lo_idx])) / 2
        high = float(u[hi_idx]) if hi_idx == u.size - 1 else (float(u[hi_idx]) + float(u[hi_idx + 1])) / 2
        return low, high

    def value_index(self, position: int) -> int:
        """The unique-value index of the value at sorted ``position``."""

        return int(np.searchsorted(self.prefix, self.prefix.dtype.type(position), side="right")) - 1


class LabelStats:
    """Per-label counts (and, if kept, ID lists) of one label attribute, shared by every query.

    ``disjoint`` is true when every ID holds at most one label, so the size of
    a union of labels is the sum of their counts. Only a ``label_any``
    predicate uses it, so it is computed only with ``need_disjoint`` (and is
    ``None`` otherwise).

    With ``keep_postings``, ``postings`` is a new list over the column's arrays,
    so that the sampler can drop the posting lists it no longer needs (see
    ``ConditionSampler``). Without it (a label-only condition needs counts
    only), no posting list is referenced, so they are freed with the column.
    """

    def __init__(self, column: LabelColumn, keep_postings: bool, need_disjoint: bool) -> None:
        self.count = column.size
        self.counts = np.array([p.size for p in column.postings], dtype=np.int64)
        self.disjoint: bool | None = self._disjoint(column) if need_disjoint else None
        self.frequencies = self.counts / float(self.count)
        self.postings: list[np.ndarray | None] | None = list(column.postings) if keep_postings else None

    @staticmethod
    def _disjoint(column: LabelColumn) -> bool:
        """Whether no ID is in two posting lists (one byte per ID, no sort)."""

        seen = np.zeros(column.size, dtype=bool)
        for ids in column.postings:  # IDs are unique within a posting list
            if seen[ids].any():
                return False
            seen[ids] = True
        return True

    def candidates(self, target: float, with_ranges: bool, abs_tol: float, rel_tol: float) -> np.ndarray:
        """Labels a query may name at ``target``, ascending (see the module docstring)."""

        if with_ranges:
            ok = (self.counts > 0) & (self.frequencies >= target)
        else:
            # The test of ``accepted``, vectorized. The operations are the same
            # float64 operations, so the result is identical.
            err = np.abs(self.frequencies - target)
            ok = (self.counts > 0) & (err <= abs_tol) & (err / target <= rel_tol)
        return np.flatnonzero(ok)


@dataclass(frozen=True)
class Predicate:
    id: str
    attribute: str
    kind: str  # "range", "label" or "label_any"


@dataclass
class QueryResult:
    values: dict[str, dict]  # predicate ID -> filters.jsonl value
    realized: float
    retries: int

    def record(self) -> dict | None:
        """The per-query line of ``generation.jsonl``; none for these conditions."""

        return None


class ConditionSampler:
    """Draws the conditions of one problem's predicates (one AND term)."""

    def __init__(self, predicates: list[Predicate], columns: dict, count: int,
                 abs_tol: float, rel_tol: float, max_retries: int) -> None:
        self.predicates = predicates
        self.count = count
        self.abs_tol, self.rel_tol, self.max_retries = abs_tol, rel_tol, max_retries
        self.label = next((p for p in predicates if p.kind in ("label", "label_any")), None)
        self.ranges = [p for p in predicates if p.kind == "range"]
        self.any = self.label is not None and self.label.kind == "label_any"
        # A label set needs the posting lists, unless its union is a sum of counts.
        self.label_stats = None
        if self.label is not None:
            column = columns[self.label.attribute]
            self.label_stats = LabelStats(column, keep_postings=bool(self.ranges) or self.any, need_disjoint=self.any)
            if self.any and not self.ranges and self.label_stats.disjoint:
                self.label_stats.postings = None
        # IDs covered by the label set being drawn (label_any on overlapping labels).
        self.covered: np.ndarray | None = None
        # The label candidates depend on the target only; computed once per target.
        self.candidate_cache: dict[float, np.ndarray] = {}
        self.range_stats = {p.id: RangeStats(columns[p.attribute]) for p in self.ranges}
        # With one label and one range predicate (the common composite case),
        # matches are counted by binary search in the label's sorted ranks in
        # the range attribute's order, which replace its posting list.
        self.label_ranks: LabelRanks | None = None
        if self.label is not None and len(self.ranges) == 1 and not self.any:
            assert self.label_stats is not None
            self.label_ranks = LabelRanks(self.label_stats, self.range_stats[self.ranges[0].id])

    def label_candidates(self, target: float) -> np.ndarray:
        assert self.label_stats is not None
        if target not in self.candidate_cache:
            self.candidate_cache[target] = self.label_stats.candidates(target, bool(self.ranges), self.abs_tol,
                                                                       self.rel_tol)
        return self.candidate_cache[target]

    def range_target(self, target: float, frequency: float) -> float:
        return min(1.0, (target / frequency) ** (1.0 / len(self.ranges)))

    def workload_statistics(self, records: list[dict], target: float) -> tuple[dict[str, float], str]:
        """Extra ``manifest.workloads`` statistics of a workload and its log text; none for these conditions.

        ``records`` are the evaluated queries' ``QueryResult.record()``.
        """

        return {}, ""

    def check_feasible(self, target: float) -> None:
        """Fail before drawing anything if no label can be named at ``target``."""

        if self.any:
            # A label set covers at most what its labels cover together (known
            # without drawing only for disjoint labels). With range predicates
            # the set must reach the target; alone, a set within the acceptance
            # tolerances below the target passes too (one label of frequency
            # 0.48 at 0.5, say).
            if self.label_stats.disjoint:
                covered = int(self.label_stats.counts.sum())
                if self.ranges:
                    short = covered < target * self.count - 0.5
                else:
                    frequency = covered / self.count
                    short = frequency < target and not accepted(frequency, target, self.abs_tol, self.rel_tol)
                if short:
                    raise ValueError(f"selectivity {target}: the labels of attribute {self.label.attribute!r} "
                                     f"cover less than the target together")
            return
        if self.label is not None and self.label_candidates(target).size == 0:
            freqs = sorted({float(f) for f in self.label_stats.frequencies if f > 0})
            rule = "frequency >= target" if self.ranges else "a frequency within the acceptance tolerances"
            raise ValueError(f"selectivity {target}: no label of attribute {self.label.attribute!r} has {rule} "
                             f"(label frequencies: {freqs})")

    def sample(self, target: float, rng: np.random.Generator) -> QueryResult:
        values: dict[str, dict] = {}
        frequency = 1.0
        posting = None
        label = None
        if self.label is not None and self.any and self.label_candidates(target).size == 0:
            return self.sample_label_set(target, rng)
        if self.label is not None:
            candidates = self.label_candidates(target)
            label = int(candidates[rng.integers(candidates.size)])
            values[self.label.id] = {"labels": [label]}
            frequency = float(self.label_stats.frequencies[label])
            if not self.ranges:
                return QueryResult(values, frequency, 1)
            if self.label_ranks is not None:
                self.label_ranks.get(label)  # replaces the posting list
            else:
                posting = self.label_stats.postings[label]
        return self.sample_ranges(values, target, frequency, posting, rng, label)

    def sample_ranges(self, values: dict[str, dict], target: float, frequency: float, posting: np.ndarray | None,
                      rng: np.random.Generator, label: int | None = None) -> QueryResult:
        """Draw the range predicates for a label condition of ``frequency`` (``values``) already drawn.

        ``posting`` holds the IDs the label condition matches, or ``label`` its
        single label when its ranks replace the posting list.
        """

        t = self.range_target(target, frequency)
        best: QueryResult | None = None
        best_err: tuple[float, float] | None = None
        for attempt in range(1, self.max_retries + 1):
            draws = {p.id: self.range_stats[p.id].sample(t, rng) for p in self.ranges}
            if self.label_ranks is not None:
                assert label is not None
                _, _, first, last = next(iter(draws.values()))
                ranks = self.label_ranks.get(label)
                matched = ranks.below(last) - ranks.below(first)
            else:
                matched = self.count_matches(posting, draws)
            realized = matched / self.count
            current = QueryResult({**values, **{pid: {"intervals": [[d[0], d[1]]]} for pid, d in draws.items()}},
                                  realized, attempt)
            err = abs(realized - target)
            if best_err is None or (err, err / target) < best_err:
                best, best_err = current, (err, err / target)
            if accepted(realized, target, self.abs_tol, self.rel_tol):
                return current
        assert best is not None
        raise ValueError(f"selectivity {target}: no condition passed the acceptance test in {self.max_retries} "
                         f"tries (best realized {best.realized})")

    def fresh_ids(self, label: int) -> np.ndarray:
        """The IDs of ``label`` not covered yet (overlapping labels only)."""

        posting = self.label_stats.postings[label]
        return posting[~self.covered[posting]]

    def add_label(self, label: int, fresh: np.ndarray | None = None) -> int:
        """Mark the IDs of ``label`` as covered; return how many were not covered yet.

        ``fresh`` is ``fresh_ids(label)`` when the caller has computed it already.
        """

        if self.label_stats.disjoint:
            return int(self.label_stats.counts[label])
        if fresh is None:
            fresh = self.fresh_ids(label)
        self.covered[fresh] = True
        return int(fresh.size)

    def sample_label_set(self, target: float, rng: np.random.Generator) -> QueryResult:
        """Draw a ``label_any`` condition with a set of labels (no single label is a candidate)."""

        stats = self.label_stats
        if not stats.disjoint and self.covered is None:
            self.covered = np.zeros(self.count, dtype=bool)
        tol = min(self.abs_tol, self.rel_tol * target) * self.count
        goal = target * self.count
        labels_with_ids = np.flatnonzero(stats.counts > 0)
        best: QueryResult | None = None
        for attempt in range(1, self.max_retries + 1):
            chosen: list[int] = []
            union = 0
            for label in rng.permutation(labels_with_ids).tolist():
                if union >= goal:
                    break
                fresh = None
                if not self.ranges and union + stats.counts[label] > goal + tol:
                    # The label may still fit when it overlaps the set; it is
                    # added only if the union stays within the tolerance.
                    if stats.disjoint:
                        continue
                    fresh = self.fresh_ids(int(label))
                    if fresh.size + union > goal + tol:
                        continue
                union += self.add_label(int(label), fresh)
                chosen.append(int(label))
            if self.covered is not None:
                for label in chosen:
                    self.covered[stats.postings[label]] = False
            values = {self.label.id: {"labels": sorted(chosen)}}
            frequency = union / self.count
            if self.ranges:
                if union < goal:
                    raise ValueError(f"selectivity {target}: the labels of attribute {self.label.attribute!r} "
                                     f"cover less than the target together")
                return self.sample_ranges(values, target, frequency, self.union_posting(chosen), rng)
            current = QueryResult(values, frequency, attempt)
            if best is None or abs(frequency - target) < abs(best.realized - target):
                best = current
            if accepted(frequency, target, self.abs_tol, self.rel_tol):
                return current
        assert best is not None
        raise ValueError(f"selectivity {target}: no label set passed the acceptance test in {self.max_retries} "
                         f"tries (best realized {best.realized})")

    def union_posting(self, labels: list[int]) -> np.ndarray:
        """The sorted IDs that hold any of ``labels``."""

        ids = np.concatenate([self.label_stats.postings[label] for label in labels])
        return np.sort(ids) if self.label_stats.disjoint else np.unique(ids)

    def count_matches(self, posting: np.ndarray | None, draws: dict[str, tuple]) -> int:
        """Number of IDs matching the label (if any) and every drawn interval.

        The IDs of the smallest predicate are enumerated and the others are
        checked on them.
        """

        sets: list[tuple[int, str | None]] = [(d[3] - d[2], pid) for pid, d in draws.items()]
        if posting is not None:
            sets.append((posting.size, None))
        _, driver = min(sets, key=lambda x: x[0])
        if driver is None:
            ids = posting
        else:
            d = draws[driver]
            ids = self.range_stats[driver].order[d[2]:d[3]]
        if len(sets) == 1:
            return int(ids.size)
        mask = np.ones(ids.size, dtype=bool)
        for pid, d in draws.items():
            if pid == driver:
                continue
            # Widened explicitly: float32 values compared with Python floats
            # would otherwise be compared in float32.
            x = self.range_stats[pid].values[ids].astype(np.float64)
            mask &= (x >= d[0]) & (x <= d[1])
        if driver is not None and posting is not None:
            pos = np.searchsorted(posting, ids)
            mask &= posting[np.minimum(pos, posting.size - 1)] == ids
        return int(np.count_nonzero(mask))
