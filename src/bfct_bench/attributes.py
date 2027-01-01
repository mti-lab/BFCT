"""Attribute columns: synthetic ones, and those read from an attribute directory.

Each attribute is drawn from its own random stream, so changing one attribute
in a config does not change the values of the others.

- Numeric attributes: ``uniform`` or ``normal`` (truncated to ``[min, max]``),
  stored as ``int32`` or ``float32``.
- Label attributes: ``frequency_groups`` or ``zipf``. Every label decides how
  many IDs carry it, and which IDs is drawn at random, so an ID may carry any
  number of labels, including none.
- ``file``: either kind, read from an attribute directory (written from a real
  dataset's annotations) instead of drawn. The directory's ``attributes.json``
  lists the SHA-256 of every file, which is checked on reading.

Label columns are held as one posting list per label (int32 IDs), the form in
which they are drawn and in which the condition sampler uses them. The CSR
arrays of the problem directory are built from them only for writing, so
the generator never holds both forms of every label for long.

Distributions of label attributes: with ``frequency_groups``, the labels are
split by rank into ``len(frequencies)`` groups of equal size (the first ones
get one more), and every label of group ``g`` has frequency
``frequencies[g]``; with ``zipf``, the label of rank ``r`` has frequency
``max_frequency * r ** -exponent``. Which label has which rank is random. A
label of frequency ``f`` is held by exactly ``floor(N * f + 0.5)`` IDs.

Attribute directory (``distribution: file``): ``<name>.npy`` or
``<name>.offsets.npy`` and ``<name>.labels.npy`` by ID (= base row), in the
form of the problem directory, and the index ``attributes.json``::

    {"count": N, "attributes": [{"name": ..., "kind": "numeric" | "label",
                                 "files": {"<file>": "<sha256>", ...}}, ...]}

Other keys of the index are ignored. A numeric attribute's declared dtype and
range are those of its values, and a label attribute's cardinality is its
largest label plus one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .problem import sha256_file

# The index of an attribute directory (module docstring).
ATTRIBUTE_INDEX = "attributes.json"


@dataclass(frozen=True)
class NumericColumn:
    values: np.ndarray  # int32 or float32, by ID


# IDs are stored as int32 to halve the memory of posting lists and sorted views.
MAX_IDS = 2**31 - 1


def check_id_count(size: int) -> None:
    if size > MAX_IDS:
        raise ValueError(f"{size} IDs: at most {MAX_IDS} are supported (IDs are stored as int32)")


@dataclass(frozen=True)
class LabelColumn:
    postings: list[np.ndarray]  # per label: int32 IDs, ascending
    size: int  # number of IDs

    @property
    def cardinality(self) -> int:
        return len(self.postings)

    def csr(self) -> tuple[np.ndarray, np.ndarray]:
        """The ``offsets`` (int64, ``size + 1``) and ``labels`` (int32) arrays of the format.

        Labels are placed in ascending label order, so each ID's labels are
        ascending. Peak memory: the labels array plus two int64 arrays of ``size``.
        """

        offsets = np.zeros(self.size + 1, dtype=np.int64)
        counts = offsets[1:]
        for ids in self.postings:
            counts[ids] += 1  # IDs are unique within a posting list
        np.cumsum(counts, out=counts)
        labels = np.empty(int(offsets[-1]), dtype=np.int32)
        cursor = offsets[:-1].copy()  # next free slot of every ID
        for label, ids in enumerate(self.postings):
            labels[cursor[ids]] = label
            cursor[ids] += 1
        return offsets, labels


def round_half_up(x: np.ndarray | float) -> np.ndarray:
    """``floor(x + 0.5)``: rounds halves up, unlike NumPy's half-to-even ``round``."""

    return np.floor(np.asarray(x, dtype=np.float64) + 0.5)


# ---------------------------------------------------------------------------
# Numeric attributes


def float32_bounds(low: float, high: float) -> tuple[np.float32, np.float32]:
    """The smallest and largest float32 values inside ``[low, high]``.

    Rounding ``low`` or ``high`` to float32 can step outside the range, so a
    bound that rounds outward is moved one float32 step inward. Raises
    ``ValueError`` if no finite float32 value lies in ``[low, high]``.
    """

    lo, hi = np.float32(low), np.float32(high)
    if float(lo) < low:
        lo = np.nextafter(lo, np.float32(np.inf))
    if float(hi) > high:
        hi = np.nextafter(hi, np.float32(-np.inf))
    if not (np.isfinite(lo) and np.isfinite(hi) and lo <= hi):
        raise ValueError(f"no finite float32 value lies in [{low}, {high}]")
    return lo, hi


def numeric_column(spec: dict, size: int, rng: np.random.Generator) -> NumericColumn:
    """Draw one numeric column of ``size`` values from ``spec`` (a validated config entry)."""

    low, high = float(spec["min"]), float(spec["max"])
    integer = spec["dtype"] == "int32"
    if spec["distribution"] == "uniform":
        if integer:
            return NumericColumn(rng.integers(int(low), int(high) + 1, size=size, dtype=np.int32))
        samples = rng.uniform(low, high, size=size)
    elif spec["distribution"] == "normal":
        samples = truncated_normal(float(spec["mean"]), float(spec["stddev"]), low, high, size, rng)
        if integer:
            # min and max are integers, so rounding keeps every sample inside them.
            return NumericColumn(round_half_up(samples).astype(np.int32))
    else:
        raise ValueError(f"unknown numeric distribution {spec['distribution']!r}")
    # Rounding to float32 can step outside [min, max] when min or max is not a
    # float32 value, so the values are clipped to the float32 values inside it.
    lo, hi = float32_bounds(low, high)
    return NumericColumn(np.clip(samples.astype(np.float32), lo, hi))


def truncated_normal(mean: float, stddev: float, low: float, high: float, size: int,
                     rng: np.random.Generator, max_rounds: int = 10_000) -> np.ndarray:
    """Normal samples restricted to ``[low, high]`` by rejection, in float64."""

    out = np.empty(size, dtype=np.float64)
    filled = 0
    for _ in range(max_rounds):
        if filled == size:
            return out
        draw = rng.normal(mean, stddev, size=size - filled)
        kept = draw[(draw >= low) & (draw <= high)]
        out[filled : filled + kept.size] = kept
        filled += kept.size
    if filled == size:
        return out
    raise ValueError("normal distribution: too few samples fall inside [min, max]; check mean, stddev, min and max")


# ---------------------------------------------------------------------------
# Label attributes


def label_rank_frequencies(spec: dict) -> np.ndarray:
    """Frequency of each label rank, most frequent first (float64, one per label).

    - ``frequency_groups``: the ranks are split into as many groups as there
      are frequencies, in order, each of ``cardinality // groups`` ranks; the
      first ``cardinality % groups`` groups get one more rank. Every rank of
      group ``g`` has frequency ``frequencies[g]``.
    - ``zipf``: rank ``r`` (1-based) has ``max_frequency * r ** -exponent``.
    """

    cardinality = int(spec["cardinality"])
    if spec["distribution"] == "frequency_groups":
        freqs = [float(f) for f in spec["frequencies"]]
        base, extra = divmod(cardinality, len(freqs))
        sizes = [base + (1 if g < extra else 0) for g in range(len(freqs))]
        return np.repeat(np.asarray(freqs, dtype=np.float64), sizes)
    if spec["distribution"] == "zipf":
        ranks = np.arange(1, cardinality + 1, dtype=np.float64)
        return float(spec["max_frequency"]) * ranks ** (-float(spec["exponent"]))
    raise ValueError(f"unknown label distribution {spec['distribution']!r}")


def label_column(spec: dict, size: int, rng: np.random.Generator) -> LabelColumn:
    """Draw one label column of ``size`` IDs from ``spec`` (a validated config entry).

    Rank ``r`` carries ``round_half_up(size * frequency_r)`` IDs. Which label
    has which rank is a random permutation, so label 0 is not systematically
    the most frequent one. Then, in ascending label order, each label draws its
    IDs without replacement.
    """

    check_id_count(size)
    cardinality = int(spec["cardinality"])
    rank_counts = np.minimum(round_half_up(size * label_rank_frequencies(spec)).astype(np.int64), size)
    counts = np.zeros(cardinality, dtype=np.int64)
    counts[rng.permutation(cardinality)] = rank_counts

    postings = []
    for label in range(cardinality):
        c = int(counts[label])
        if c == 0:
            postings.append(np.empty(0, dtype=np.int32))
            continue
        ids = rng.choice(size, size=c, replace=False).astype(np.int32)
        ids.sort()
        postings.append(ids)
    return LabelColumn(postings, size)


# ---------------------------------------------------------------------------
# Attributes read from files


def read_attribute_index(directory: Path) -> dict:
    """The ``attributes.json`` of an attribute directory, with its basic checks."""

    path = Path(directory) / ATTRIBUTE_INDEX
    if not path.is_file():
        raise ValueError(f"attribute directory {directory}: {ATTRIBUTE_INDEX} not found")
    index = json.loads(path.read_text(encoding="utf-8"))
    well_formed = (isinstance(index, dict) and isinstance(index.get("count"), int)
                   and isinstance(index.get("attributes"), list))
    if not well_formed:
        raise ValueError(f"{path}: expected a mapping with count and an attributes list")
    return index


def read_column(directory: Path, spec: dict, size: int, index: dict) -> NumericColumn | LabelColumn:
    """Read the column of a ``distribution: file`` attribute from ``directory``.

    ``index`` is the directory's ``attributes.json``. The files must be listed
    in it under the attribute's name and kind, with their SHA-256, and hold
    ``size`` IDs: a numeric attribute ``<name>.npy`` (int32 or float32, finite),
    a label attribute ``<name>.offsets.npy`` (int64, ``size + 1``) and
    ``<name>.labels.npy`` (int32, ascending and unique within an ID).
    """

    directory = Path(directory)
    name, kind = spec["name"], spec["kind"]
    where = f"attribute {name!r} ({directory})"
    if index["count"] != size:
        raise ValueError(f"{where}: {ATTRIBUTE_INDEX} has {index['count']} IDs, the base file {size}")
    entry = next((a for a in index["attributes"] if isinstance(a, dict) and a.get("name") == name), None)
    if entry is None or entry.get("kind") != kind:
        raise ValueError(f"{where}: no {kind} attribute of that name in {ATTRIBUTE_INDEX}")
    stems = [f"{name}.npy"] if kind == "numeric" else [f"{name}.offsets.npy", f"{name}.labels.npy"]
    files = entry.get("files", {})
    for stem in stems:
        if stem not in files:
            raise ValueError(f"{where}: {stem} is not listed in {ATTRIBUTE_INDEX}")
        if sha256_file(directory / stem) != files[stem]:
            raise ValueError(f"{where}: {stem} does not match its SHA-256 in {ATTRIBUTE_INDEX}")

    if kind == "numeric":
        values = np.load(directory / stems[0], allow_pickle=False)
        if values.ndim != 1 or values.shape[0] != size or values.dtype.name not in ("int32", "float32"):
            raise ValueError(f"{where}: expected {size} int32 or float32 values, got {values.dtype} {values.shape}")
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            raise ValueError(f"{where}: values must be finite")
        return NumericColumn(values.astype(values.dtype.newbyteorder("="), copy=False))

    check_id_count(size)
    offsets = np.load(directory / stems[0], allow_pickle=False)
    labels = np.load(directory / stems[1], allow_pickle=False)
    if offsets.shape != (size + 1,) or offsets.dtype.name != "int64":
        raise ValueError(f"{where}: offsets must be {size + 1} int64 values")
    if labels.ndim != 1 or labels.dtype.name != "int32":
        raise ValueError(f"{where}: labels must be one-dimensional int32")
    if offsets[0] != 0 or offsets[-1] != labels.shape[0] or (np.diff(offsets) < 0).any():
        raise ValueError(f"{where}: offsets must start at 0, not decrease and end at the number of labels")
    if labels.size and labels.min() < 0:
        raise ValueError(f"{where}: labels must be non-negative")
    # Within an ID, labels must strictly increase; a step down is allowed only
    # where the next ID starts.
    ok = np.diff(labels.astype(np.int64)) > 0
    starts = offsets[1:-1]
    starts = starts[(starts > 0) & (starts < labels.size)]
    ok[starts - 1] = True
    if not ok.all():
        raise ValueError(f"{where}: the labels of an ID must be ascending and unique")
    cardinality = int(labels.max()) + 1 if labels.size else 0
    if cardinality == 0:
        raise ValueError(f"{where}: no ID carries a label")
    # Posting lists: a stable sort by label keeps each list's IDs ascending.
    ids = np.repeat(np.arange(size, dtype=np.int32), np.diff(offsets))
    order = np.argsort(labels, kind="stable")
    bounds = np.cumsum(np.bincount(labels, minlength=cardinality))[:-1]
    return LabelColumn(np.split(ids[order], bounds), size)


def generate_column(spec: dict, size: int, rng: np.random.Generator) -> NumericColumn | LabelColumn:
    if spec["kind"] == "numeric":
        return numeric_column(spec, size, rng)
    return label_column(spec, size, rng)
