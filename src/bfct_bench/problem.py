"""The problem directory format, and its reference reader.

A problem directory holds everything a runner needs to run one problem except
the dataset vectors. The generator writes it; it is read-only afterwards. This
docstring is the definition of the format. The evaluator and the run script
read it with this module, and the C++ runners with ``runners/common``
(``problem.h``, ``vectors.h``, ``dynamic.h``).

Layout
------
::

    manifest.json
    ops.jsonl                                  the operations, one JSON object per line
    id_to_row.npy                              int64 (N,), optional: the base row of each ID (absent: row = ID)
    attributes/<name>.npy                      int32 or float32 (N,): a numeric attribute
    attributes/<name>.offsets.npy, .labels.npy int64 (N + 1,), int32: a label attribute (CSR, ascending per ID)
    workloads/<workload_id>/filters.jsonl      one condition per query row
    workloads/<workload_id>/generation.jsonl   optional statistics of the condition generation
    checkpoints/<checkpoint_id>/queries.npy    int64 (q,), optional: the evaluated query rows (absent: all)
    checkpoints/<checkpoint_id>/gt.npy         int64 (q, top_k): ground truth, nearest first, padded with -1
    checkpoints/<checkpoint_id>/gt_ties.offsets.npy, gt_ties.ids.npy   int64 (CSR): the ties of each row
    checkpoints/<checkpoint_id>/gt_boundary.npy   int64 (q,): entries of the row at its farthest distance
    checkpoints/<checkpoint_id>/matches.npy    int64 (q,): live IDs that match the query's condition
    updates/<op_id>/ids.npy                    int64 (n,): the targets of a delete or update_attr
    updates/<op_id>/values.npy                 attribute dtype (n,): the new values of an update_attr

Arrays are ``.npy`` version 1.0, little-endian, C order. Digests are SHA-256 in
lowercase hex, and JSON is digested in canonical form (``canonical_json``).
IDs are ``0 .. N-1`` and index every attribute file; a deleted ID is never
reused.

``manifest.json``
-----------------
``dataset`` references the vector files by format, dtype, shape and SHA-256;
their paths are given at run time. ``normalized`` is true when every base and
query vector has unit L2 norm (within ``1e-4``). A numeric attribute's declared
``[min, max]`` holds every value it ever takes, update values included; a label
attribute has labels ``0 .. cardinality-1``. ``selectivity_realized`` of a
workload is measured when the conditions are drawn, over every ID;
``ground_truth`` holds per checkpoint ``live_count`` and ``selectivity`` (the
mean of ``matches / live_count``), which follow the updates, and the counts of
ties. ``stages`` holds ``change_ratio`` and ``live_count`` after each stage.
``files`` is the SHA-256 of every other file. ``subset`` is present in a
problem cut from another (``bfct_bench.subset``).

Vectors
-------
``fvecs`` / ``bvecs`` (float32 / uint8, an int32 dimension before each vector),
``fbin`` / ``u8bin`` (uint32 count and dimension, then the rows) and 2-D
``.npy``. The distance is the squared Euclidean distance (``l2``) or the
negated inner product (``ip``), so smaller is nearer under both. The ground
truth computes it exactly in integers for uint8 vectors. For float32 vectors
each value is widened to float64, the term of element ``j`` is added to partial
sum ``j mod 8`` in element order, and the 8 sums are added in order, without
fused multiply-add. Two vectors are at the same distance if these values are
equal.

Conditions
----------
Line ``i`` of ``filters.jsonl`` is the condition of query row ``i``: per
predicate ID, ``{"intervals": [[low, high], ...]}`` or ``{"labels": [...]}``.

- ``range``: ``low <= x <= high`` for some interval, compared in float64;
  the intervals are ascending and disjoint, and an empty list matches nothing;
- ``label``: the ID holds all of the labels;
- ``label_any``: the ID holds at least one; an empty list matches nothing.

A label outside ``[0, cardinality)`` is an error. ``expression`` combines the
predicate IDs, each used once, with ``and`` (binds tighter), ``or`` and
parentheses.

Operations
----------
Executed in file order; each sees the state left by the earlier ones. Every
operation has ``op``, ``op_id`` (unique) and ``stage`` (0 in static problems).

- ``build``: ``count``, ``input_digest``: the index over IDs ``[0, count)``;
  exactly one, always first;
- ``search``: ``checkpoint``, ``workload``;
- ``insert``: ``first_id``, ``count``: IDs ``[first_id, first_id + count)``,
  which continue the known IDs;
- ``delete``: ``count``; the live IDs of ``ids.npy`` (ascending, unique);
- ``update_attr``: ``attribute``, ``count``; the live IDs of ``ids.npy``
  (unique) take ``values.npy``.

``input_digest`` identifies the input of the build (computed in
``generate.py``): the base file's digest, the metric, ``count``, the raw bytes
of ``id_to_row[:count]`` (or ``"identity"``) and, per attribute, its
declaration and the raw bytes of its values over ``[0, count)``. Problems with
the same digest share cached indexes.

Ground truth
------------
A row of ``gt.npy`` holds the ``top_k`` nearest IDs that are live at that point
and match the condition, ordered by (distance, ID). Its ties are every other
such ID at the distance ``t`` of its last entry, without a limit; a row with
fewer than ``top_k`` entries has none. ``gt_boundary`` counts the entries of a
full row at distance ``t`` (0 for a shorter row): a tie can take the place of
one of these, never of a closer entry (``evaluate.compute_recall_tie``).
Distances are compared only when the ground truth is computed; everything later
compares IDs.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import IO, Any

import numpy as np

FORMAT_VERSION = 1

# Vector file formats and the dtypes they can hold.
FORMAT_DTYPES = {
    "fvecs": {"float32"},
    "bvecs": {"uint8"},
    "fbin": {"float32"},
    "u8bin": {"uint8"},
    "npy": {"float32", "uint8"},
}

# Where dataset digests are remembered by default (dataset_sha256).
DEFAULT_SHA_CACHE = Path.home() / ".cache" / "bfct-bench" / "sha256.json"

# Operations that change the index after the build.
UPDATE_OPS = ("insert", "delete", "update_attr")


class FormatError(Exception):
    """A problem directory or a dataset file does not follow the format."""


def check(cond: bool, message: str) -> None:
    if not cond:
        raise FormatError(message)


def canonical_json(payload: Any) -> str:
    """Canonical JSON: sorted keys, no whitespace, ASCII only."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


@contextmanager
def atomic_open(path: Path, **kwargs: Any) -> Iterator[IO[str]]:
    """Open a temporary text file next to ``path`` for writing; rename it to ``path`` on success.

    Readers never see a partly written file. The temporary file has a unique
    name, so threads and processes writing the same path do not clash.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", **kwargs) as f:
            yield f
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_json(path: Path, payload: Any) -> None:
    """Write ``payload`` as indented JSON (no NaN), atomically."""

    with atomic_open(path) as f:
        f.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    """Write ``rows`` as a CSV with ``columns``, atomically; ``None`` is written as an empty field."""

    with atomic_open(path, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: "" if row.get(c) is None else row[c] for c in columns})


def sha256_file(path: Path, chunk_size: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def dataset_sha256(path: Path, cache_path: Path | None) -> str:
    """SHA-256 of a dataset file, reused while its size and modification time are unchanged.

    ``cache_path`` is a JSON file remembering digests by resolved path; ``None``
    always reads the file.
    """

    path = Path(path).resolve()
    stat = path.stat()
    key = str(path)
    stamp = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    cache: dict[str, Any] = {}
    if cache_path is not None and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        entry = cache.get(key)
        if entry and entry["size"] == stamp["size"] and entry["mtime_ns"] == stamp["mtime_ns"]:
            return entry["sha256"]
    digest = sha256_file(path)
    if cache_path is not None:
        cache[key] = {**stamp, "sha256": digest}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, cache_path)
    return digest


def load_npy(path: Path) -> np.ndarray:
    """Map a ``.npy`` file, requiring format version 1.0, little-endian and C order."""

    with Path(path).open("rb") as f:
        version = np.lib.format.read_magic(f)
        check(version == (1, 0), f"{path}: npy version {version} is not 1.0")
        _, fortran_order, dtype = np.lib.format.read_array_header_1_0(f)
    check(not fortran_order, f"{path}: not C order")
    little = dtype.byteorder in ("<", "|") or (dtype.byteorder == "=" and sys.byteorder == "little")
    check(little, f"{path}: not little-endian")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def load_vectors(path: Path, fmt: str) -> np.ndarray:
    """Map a dataset vector file as a 2-D array in its own dtype (no copy)."""

    path = Path(path)
    if fmt == "npy":
        arr = load_npy(path)
        check(arr.ndim == 2, f"{path}: not a 2-D array")
        return arr
    if fmt in ("fbin", "u8bin"):
        n, d = (int(x) for x in np.fromfile(path, dtype="<u4", count=2))
        dtype = np.dtype("<f4") if fmt == "fbin" else np.dtype(np.uint8)
        check(path.stat().st_size == 8 + n * d * dtype.itemsize, f"{path}: size does not match its header")
        return np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))
    if fmt in ("fvecs", "bvecs"):
        dim = int(np.fromfile(path, dtype="<i4", count=1)[0])
        itemsize = 4 if fmt == "fvecs" else 1
        row_bytes = 4 + dim * itemsize
        size = path.stat().st_size
        check(dim > 0 and size % row_bytes == 0, f"{path}: size is not a multiple of the row size")
        n = size // row_bytes
        raw = np.memmap(path, dtype=np.uint8, mode="r").reshape(n, row_bytes)
        check(bool(np.all(raw[:, :4].view("<i4") == dim)), f"{path}: rows of different dimensions")
        if fmt == "fvecs":
            return np.memmap(path, dtype="<f4", mode="r").reshape(n, dim + 1)[:, 1:]
        return raw[:, 4:]
    raise FormatError(f"unknown vector format {fmt!r}")


# ---------------------------------------------------------------------------
# Conditions


def parse_expression(text: str, predicate_ids: set[str]) -> Any:
    """Parse ``and`` / ``or`` / parentheses into nested tuples; ``and`` binds tighter.

    A leaf is a predicate ID; an inner node is ``("and" | "or", [children])``.
    """

    tokens = re.findall(r"\(|\)|[A-Za-z_][A-Za-z0-9_]*", text)
    check("".join(tokens) == re.sub(r"\s+", "", text), f"expression {text!r}: unexpected characters")
    pos = 0

    def peek() -> str | None:
        return tokens[pos] if pos < len(tokens) else None

    def take() -> str:
        nonlocal pos
        check(pos < len(tokens), f"expression {text!r}: unexpected end")
        pos += 1
        return tokens[pos - 1]

    def parse_or() -> Any:
        terms = [parse_and()]
        while peek() == "or":
            take()
            terms.append(parse_and())
        return terms[0] if len(terms) == 1 else ("or", terms)

    def parse_and() -> Any:
        terms = [parse_primary()]
        while peek() == "and":
            take()
            terms.append(parse_primary())
        return terms[0] if len(terms) == 1 else ("and", terms)

    def parse_primary() -> Any:
        token = take()
        if token == "(":
            node = parse_or()
            check(take() == ")", f"expression {text!r}: missing ')'")
            return node
        check(token in predicate_ids, f"expression {text!r}: unknown predicate {token!r}")
        return token

    tree = parse_or()
    check(pos == len(tokens), f"expression {text!r}: trailing tokens")
    check(sorted(_leaves(tree)) == sorted(predicate_ids), "every predicate must appear exactly once in the expression")
    return tree


def _leaves(tree: Any) -> list[str]:
    if isinstance(tree, str):
        return [tree]
    return [leaf for child in tree[1] for leaf in _leaves(child)]


def to_dnf(tree: Any) -> list[list[str]]:
    """Expand an expression tree into disjunctive normal form (a list of AND terms)."""

    if isinstance(tree, str):
        return [[tree]]
    op, children = tree
    parts = [to_dnf(child) for child in children]
    if op == "or":
        return [term for part in parts for term in part]
    terms: list[list[str]] = [[]]
    for part in parts:
        terms = [left + right for left in terms for right in part]
    return terms


class Attributes:
    """Attribute files of a problem, indexed by ID."""

    def __init__(self, root: Path, declarations: list[dict[str, Any]], count: int) -> None:
        self.decl = {d["name"]: d for d in declarations}
        self.numeric: dict[str, np.ndarray] = {}
        self.label: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for d in declarations:
            name = d["name"]
            if d["kind"] == "numeric":
                values = np.asarray(load_npy(root / f"attributes/{name}.npy"))
                check(values.dtype == np.dtype(d["dtype"]) and values.shape == (count,),
                      f"attribute {name}: {values.dtype} {values.shape}, expected {d['dtype']} ({count},)")
                self.numeric[name] = values
            elif d["kind"] == "label":
                offsets = np.asarray(load_npy(root / f"attributes/{name}.offsets.npy"))
                labels = np.asarray(load_npy(root / f"attributes/{name}.labels.npy"))
                check(offsets.dtype == np.int64 and offsets.shape == (count + 1,), f"attribute {name}: bad offsets")
                check(labels.dtype == np.int32 and labels.shape == (int(offsets[-1]),), f"attribute {name}: bad labels")
                self.label[name] = (offsets, labels)
            else:
                raise FormatError(f"attribute {name}: unknown kind {d['kind']!r}")


@dataclass(frozen=True)
class Condition:
    """One query's condition: the predicate values and the expression in DNF."""

    values: dict[str, dict[str, Any]]
    dnf: list[list[str]]

    def matches(self, ids: np.ndarray, predicates: dict[str, Any], attrs: Attributes) -> np.ndarray:
        """Return, for each ID in ``ids``, whether it satisfies this condition."""

        ids = np.asarray(ids, dtype=np.int64)
        cache: dict[str, np.ndarray] = {}

        def predicate(pid: str) -> np.ndarray:
            if pid not in cache:
                pred = predicates[pid]
                value = self.values[pid]
                if pred["kind"] == "range":
                    x = attrs.numeric[pred["attribute"]][ids].astype(np.float64)
                    mask = np.zeros(ids.shape[0], dtype=bool)
                    for low, high in value["intervals"]:
                        mask |= (x >= float(low)) & (x <= float(high))
                else:
                    offsets, labels = attrs.label[pred["attribute"]]
                    wanted = set(value["labels"])
                    # label: every wanted label; label_any: at least one of them.
                    # An empty set matches every ID (label) or none (label_any).
                    if pred["kind"] == "label_any":
                        def test(held: list[int]) -> bool:
                            return not wanted.isdisjoint(held)
                    else:
                        def test(held: list[int]) -> bool:
                            return wanted.issubset(held)
                    mask = np.array([test(labels[offsets[i]:offsets[i + 1]].tolist()) for i in ids.tolist()],
                                    dtype=bool)
                cache[pid] = mask
            return cache[pid]

        result = np.zeros(ids.shape[0], dtype=bool)
        for term in self.dnf:
            term_mask = np.ones(ids.shape[0], dtype=bool)
            for pid in term:
                term_mask &= predicate(pid)
            result |= term_mask
        return result


def _csr(lists: list[list[Any]], dtype: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(offsets, values)`` of a list of lists: list ``j`` is ``values[offsets[j]:offsets[j+1]]``."""

    offsets = np.zeros(len(lists) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(x) for x in lists])
    return offsets, np.asarray([v for x in lists for v in x], dtype=dtype)


def _label_keys(rows: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Keys ``row * 2^32 + (label + 2^31)`` of int32 labels: sorted when the pairs are."""

    return rows * (1 << 32) + (labels.astype(np.int64) + (1 << 31))


def _expand(offsets: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For CSR ``offsets`` and one row per item: ``(item, position)`` of every value of every item's row."""

    counts = offsets[rows + 1] - offsets[rows]
    item = np.repeat(np.arange(rows.shape[0], dtype=np.int64), counts)
    # Position of each value: its row's start plus its rank within the row.
    first = np.cumsum(counts) - counts
    pos = offsets[rows][item] + np.arange(item.shape[0], dtype=np.int64) - first[item]
    return item, pos


class ConditionTable:
    """The conditions of every query row of a workload, for evaluating many (row, ID) pairs at once.

    ``matches`` gives the same answer as ``Condition.matches`` (the reference,
    one condition at a time) with a few numpy operations per predicate instead
    of Python calls per query. The intervals of a range predicate are kept per
    row in CSR form; the wanted labels of a label predicate as sorted keys
    ``(row, label)``, which each label an ID holds is looked up in. Looking up
    the held labels, not the wanted ones, keeps the work proportional to the
    labels of the returned IDs: a ``label_any`` condition can want hundreds of
    labels.
    """

    # Pairs evaluated at a time, so that the expanded arrays stay small.
    CHUNK = 1 << 20

    def __init__(self, conditions: list[Condition], predicates: dict[str, Any], dnf: list[list[str]]) -> None:
        self.predicates = predicates
        self.dnf = dnf
        # Range: (offsets, intervals (m, 2)). Label: (wanted count per row,
        # sorted keys of the wanted labels).
        self.tables: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for pid in {pid for term in dnf for pid in term}:
            if predicates[pid]["kind"] == "range":
                offsets, intervals = _csr([c.values[pid]["intervals"] for c in conditions], np.float64)
                self.tables[pid] = offsets, intervals.reshape(-1, 2)
            else:
                # The reference compares sets: repeated labels count once.
                offsets, labels = _csr([sorted(set(c.values[pid]["labels"])) for c in conditions], np.int64)
                row = np.repeat(np.arange(len(conditions), dtype=np.int64), np.diff(offsets))
                # A label outside int32 is held by no ID; it still counts as wanted.
                held = (labels >= -(1 << 31)) & (labels < (1 << 31))
                self.tables[pid] = np.diff(offsets), _label_keys(row[held], labels[held])

    def matches(self, rows: np.ndarray, ids: np.ndarray, attrs: Attributes) -> np.ndarray:
        """Whether each ID ``ids[i]`` satisfies the condition of query row ``rows[i]``."""

        rows = np.asarray(rows, dtype=np.int64)
        ids = np.asarray(ids, dtype=np.int64)
        out = np.zeros(ids.shape[0], dtype=bool)
        for start in range(0, ids.shape[0], self.CHUNK):
            part = slice(start, start + self.CHUNK)
            out[part] = self._matches(rows[part], ids[part], attrs)
        return out

    def _matches(self, rows: np.ndarray, ids: np.ndarray, attrs: Attributes) -> np.ndarray:
        n = ids.shape[0]
        masks = {pid: self._predicate(pid, rows, ids, attrs) for pid in self.tables}
        result = np.zeros(n, dtype=bool)
        for term in self.dnf:
            term_mask = np.ones(n, dtype=bool)
            for pid in term:
                term_mask &= masks[pid]
            result |= term_mask
        return result

    def _predicate(self, pid: str, rows: np.ndarray, ids: np.ndarray, attrs: Attributes) -> np.ndarray:
        n = ids.shape[0]
        pred = self.predicates[pid]
        if pred["kind"] == "range":
            # Any interval of the row holds the value.
            offsets, intervals = self.tables[pid]
            item, pos = _expand(offsets, rows)
            x = attrs.numeric[pred["attribute"]][ids].astype(np.float64)[item]
            hit = (x >= intervals[pos, 0]) & (x <= intervals[pos, 1])
            return np.bincount(item[hit], minlength=n) > 0
        # Count, per pair, the distinct labels its ID holds that its row wants.
        wanted_count, wanted_keys = self.tables[pid]
        held_offsets, held_labels = attrs.label[pred["attribute"]]
        item, pos = _expand(held_offsets, ids)
        keys = np.unique(_label_keys(item, held_labels[pos]))  # an ID may list a label twice
        item = keys >> 32
        found = np.zeros(keys.shape, dtype=bool)
        if wanted_keys.size:
            query = _label_keys(rows[item], (keys & 0xFFFFFFFF) - (1 << 31))
            found = wanted_keys[np.minimum(np.searchsorted(wanted_keys, query), wanted_keys.size - 1)] == query
        hits = np.bincount(item[found], minlength=n)
        # label: every wanted label (an empty set matches); label_any: at least one.
        if pred["kind"] == "label_any":
            return hits > 0
        return hits == wanted_count[rows]


# ---------------------------------------------------------------------------
# Problem directory


class Problem:
    """A problem directory, read lazily."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        self.manifest: dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        check(self.manifest.get("format_version") == FORMAT_VERSION,
              f"{self.root}: format_version is not {FORMAT_VERSION}")
        self.name: str = self.manifest["name"]
        self.dataset: dict[str, Any] = self.manifest["dataset"]
        self.top_k = int(self.manifest["top_k"])
        self.predicates: dict[str, Any] = self.manifest["predicates"]
        self.ops: list[dict[str, Any]] = [
            json.loads(line) for line in (self.root / "ops.jsonl").read_text(encoding="utf-8").splitlines() if line
        ]
        check(bool(self.ops) and self.ops[0]["op"] == "build", "the first operation must be build")
        check(all(op["op"] != "build" for op in self.ops[1:]), "build must appear exactly once")
        check(all(op["op"] in ("search", *UPDATE_OPS) for op in self.ops[1:]), "unknown operation")
        # A problem without search operations may declare no predicate;
        # its expression is then empty and its DNF has no term.
        if self.predicates or self.manifest["expression"]:
            self.dnf = to_dnf(parse_expression(self.manifest["expression"], set(self.predicates)))
        else:
            check(not self.search_ops, "a search operation needs at least one predicate")
            self.dnf = []
        self.workloads = {w["workload_id"]: w for w in self.manifest["workloads"]}
        self.stages = {s["stage"]: s for s in self.manifest.get("stages", [])}

    @cached_property
    def manifest_sha256(self) -> str:
        return sha256_file(self.manifest_path)

    @property
    def is_static(self) -> bool:
        return all(op["op"] in ("build", "search") for op in self.ops)

    @property
    def search_ops(self) -> list[dict[str, Any]]:
        return [op for op in self.ops if op["op"] == "search"]

    @property
    def update_ops(self) -> list[dict[str, Any]]:
        return [op for op in self.ops if op["op"] in UPDATE_OPS]

    def update_inputs(self, op: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
        """``ids.npy`` and (for ``update_attr``) ``values.npy`` of a delete or update_attr operation."""

        check(op["op"] in ("delete", "update_attr"), f"operation {op['op_id']}: no input files")
        root = self.root / f"updates/{op['op_id']}"
        ids = np.asarray(load_npy(root / "ids.npy"))
        check(ids.dtype == np.int64 and ids.shape == (int(op["count"]),),
              f"operation {op['op_id']}: ids.npy is {ids.dtype} {ids.shape}")
        if op["op"] == "delete":
            return ids, None
        decl = next((d for d in self.manifest["attributes"] if d["name"] == op["attribute"]), None)
        check(decl is not None and decl["kind"] == "numeric", f"operation {op['op_id']}: not a numeric attribute")
        values = np.asarray(load_npy(root / "values.npy"))
        check(values.dtype == np.dtype(decl["dtype"]) and values.shape == ids.shape,
              f"operation {op['op_id']}: values.npy is {values.dtype} {values.shape}")
        return ids, values

    def matches(self, checkpoint_id: str) -> np.ndarray:
        """``matches.npy`` of a checkpoint: the number of live IDs matching each evaluated query."""

        return np.asarray(load_npy(self.root / f"checkpoints/{checkpoint_id}/matches.npy"))

    @cached_property
    def id_to_row(self) -> np.ndarray | None:
        path = self.root / "id_to_row.npy"
        return np.asarray(load_npy(path)) if path.exists() else None

    @cached_property
    def attributes(self) -> Attributes:
        return Attributes(self.root, self.manifest["attributes"], int(self.dataset["base"]["count"]))

    def conditions(self, workload_id: str) -> list[Condition]:
        """The condition of every query row, in query-row order."""

        path = self.root / f"workloads/{workload_id}/filters.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        check(len(lines) == int(self.dataset["query"]["count"]),
              f"{path}: {len(lines)} lines for {self.dataset['query']['count']} queries")
        return [Condition(json.loads(line), self.dnf) for line in lines]

    def condition_table(self, workload_id: str) -> ConditionTable:
        """The conditions of a workload (``conditions``) for evaluating many (row, ID) pairs at once."""

        return ConditionTable(self.conditions(workload_id), self.predicates, self.dnf)

    def query_rows(self, checkpoint_id: str) -> np.ndarray:
        path = self.root / f"checkpoints/{checkpoint_id}/queries.npy"
        if path.exists():
            return np.asarray(load_npy(path))
        return np.arange(int(self.dataset["query"]["count"]), dtype=np.int64)

    def ground_truth(self, checkpoint_id: str) -> np.ndarray:
        gt = np.asarray(load_npy(self.root / f"checkpoints/{checkpoint_id}/gt.npy"))
        check(gt.dtype == np.int64 and gt.ndim == 2 and gt.shape[1] == self.top_k,
              f"checkpoint {checkpoint_id}: gt is {gt.dtype} {gt.shape}")
        return gt

    def ground_truth_ties(self, checkpoint_id: str, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The ties of the ground truth ``gt`` in CSR form: row ``j`` has ``ids[offsets[j]:offsets[j+1]]``.

        The evaluator decides a tie-aware hit by ID alone, so the IDs are checked
        here against the format: in range, strictly ascending
        within a row, disjoint from the row of ``gt``, and only in rows with
        ``top_k`` entries. That they lie at the distance of the ``top_k``-th
        entry needs the vectors and is left to the generator.
        """

        cp_dir = self.root / f"checkpoints/{checkpoint_id}"
        where = f"checkpoint {checkpoint_id}"
        rows = gt.shape[0]
        check((cp_dir / "gt_ties.offsets.npy").exists() and (cp_dir / "gt_ties.ids.npy").exists(),
              f"{where}: the tie files are missing (regenerate the problem)")
        offsets = np.asarray(load_npy(cp_dir / "gt_ties.offsets.npy"))
        ids = np.asarray(load_npy(cp_dir / "gt_ties.ids.npy"))
        check(offsets.dtype == np.int64 and offsets.shape == (rows + 1,),
              f"{where}: gt_ties.offsets is {offsets.dtype} {offsets.shape}")
        check(int(offsets[0]) == 0 and bool(np.all(np.diff(offsets) >= 0)),
              f"{where}: gt_ties.offsets is not a non-decreasing list from 0")
        check(ids.dtype == np.int64 and ids.shape == (int(offsets[-1]),),
              f"{where}: gt_ties.ids is {ids.dtype} {ids.shape}")
        n_base = int(self.dataset["base"]["count"])
        check(bool(np.all((ids >= 0) & (ids < n_base))), f"{where}: tie ID out of range")
        counts = np.diff(offsets)
        check(not np.any(counts[~np.all(gt >= 0, axis=1)]), f"{where}: a row with fewer than top_k entries has ties")
        # Row of every tie; a key row * n_base + id identifies an ID within a row.
        row_of = np.repeat(np.arange(rows, dtype=np.int64), counts)
        same_row = row_of[1:] == row_of[:-1]
        check(bool(np.all(np.diff(ids)[same_row] > 0)), f"{where}: ties are not strictly ascending within a row")
        gt_rows, gt_cols = np.nonzero(gt >= 0)
        check(not np.any(np.isin(row_of * n_base + ids, gt_rows * n_base + gt[gt_rows, gt_cols])),
              f"{where}: a tie is also in the ground truth row")
        return offsets, ids

    def ground_truth_boundary(self, checkpoint_id: str, gt: np.ndarray, tie_offsets: np.ndarray) -> np.ndarray:
        """Per row of ``gt``, the number of its entries at the distance of its farthest entry (``gt_boundary.npy``).

        These entries are the last ones of the row; the entries before them are
        strictly closer. A row with fewer than ``top_k`` entries has none (``0``).
        Like the ties, the counts are checked here against the rules that need
        no distances.

        A problem written before the file existed is still accepted at a
        checkpoint without ties: there, ``recall_tie`` does not depend on the
        counts, and every entry of a full row is returned as
        a boundary entry.
        """

        cp_dir = self.root / f"checkpoints/{checkpoint_id}"
        where = f"checkpoint {checkpoint_id}"
        rows, k = gt.shape
        valid = gt >= 0
        check(bool(np.all(valid[:, 1:] <= valid[:, :-1])), f"{where}: -1 before an ID in a ground truth row")
        full = valid.all(axis=1) if k else np.zeros(rows, dtype=bool)
        path = cp_dir / "gt_boundary.npy"
        if not path.exists():
            check(int(tie_offsets[-1]) == 0,
                  f"{where}: gt_boundary.npy is missing and the checkpoint has ties (regenerate the problem)")
            return np.where(full, k, 0).astype(np.int64)
        boundary = np.asarray(load_npy(path))
        check(boundary.dtype == np.int64 and boundary.shape == (rows,),
              f"{where}: gt_boundary is {boundary.dtype} {boundary.shape}")
        check(bool(np.all(np.where(full, (boundary >= 1) & (boundary <= k), boundary == 0))),
              f"{where}: a boundary count is outside [1, top_k] for a full row or not 0 for a shorter one")
        return boundary

    def states(self) -> Iterator[tuple[dict[str, Any], np.ndarray, Attributes]]:
        """Replay the operations; yield ``(search op, live, attributes)`` at every search, in order.

        ``live`` is a boolean mask over all ``N`` IDs of the IDs live at that
        point; ``attributes`` holds the attribute values left by the earlier
        ``update_attr`` operations (the base values in a static problem). Both
        are updated in place by later operations, so a caller that keeps them
        past the next step must copy them. A numeric attribute is copied only
        when it is first updated.
        """

        n = int(self.dataset["base"]["count"])
        live = np.zeros(n, dtype=bool)
        live[: int(self.ops[0]["count"])] = True
        attrs = copy.copy(self.attributes)
        attrs.numeric = dict(attrs.numeric)
        copied: set[str] = set()
        for op in self.ops[1:]:
            if op["op"] == "search":
                yield op, live, attrs
            elif op["op"] == "insert":
                live[int(op["first_id"]): int(op["first_id"]) + int(op["count"])] = True
            elif op["op"] == "delete":
                live[self.update_inputs(op)[0]] = False
            else:  # update_attr
                ids, values = self.update_inputs(op)
                name = op["attribute"]
                if name not in copied:
                    attrs.numeric[name] = attrs.numeric[name].copy()
                    copied.add(name)
                attrs.numeric[name][ids] = values

    def verify_files(self) -> None:
        """Check every file listed in ``manifest.files`` against its SHA-256."""

        on_disk = {p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()}
        on_disk.discard("manifest.json")
        listed = set(self.manifest["files"])
        check(on_disk == listed, f"{self.root}: files differ from manifest: {sorted(on_disk ^ listed)}")
        for rel, digest in self.manifest["files"].items():
            check(sha256_file(self.root / rel) == digest, f"{self.root / rel}: SHA-256 mismatch")

    def verify_dataset(self, role: str, path: Path, sha_cache: Path | None) -> str:
        """Check the base or query file against ``manifest.dataset.<role>.sha256``; return the digest."""

        digest = dataset_sha256(path, sha_cache)
        check(digest == self.dataset[role]["sha256"], f"{path}: SHA-256 does not match manifest.dataset.{role}")
        return digest
