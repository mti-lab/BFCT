"""Generator: write a problem directory (``bfct_bench.problem``) from a config.

Usage:

    python -m bfct_bench.generate --config <config.yaml> --base <file> --query <file> \
        --out <problem dir> [--ground-truth runners/build/ground_truth/ground_truth] \
        [--threads <n>] [--attributes-dir <dir>]

The pipeline (``bfct_bench.pipeline``) calls ``generate`` with the ``problem``
block of an experiment and a name derived from its content instead.

The generator draws the attributes, the per-query conditions and, for a
dynamic problem, the updates in Python, writes them with ``ops.jsonl`` and a
provisional ``manifest.json`` into a temporary directory next to ``--out``, and
runs the ground truth tool on it.
It then writes the final ``manifest.json`` with the SHA-256 of every file and
moves the directory into place. An existing ``--out`` is never overwritten.

Config
------
A YAML mapping (docs/benchmark.md shows one; ``validate_config`` checks it).
The attribute distributions are in ``bfct_bench.attributes``, the conditions in
``bfct_bench.conditions`` and, with ``condition_generation``,
``bfct_bench.allocation``.

- The condition is the ``and`` of ``predicates``, in order: a range predicate on
  a numeric attribute, a label predicate on a label attribute (``match: any``
  makes it ``label_any``). At most one predicate is on a label attribute.
- ``queries`` evaluates the first rows of the query file. Conditions are still
  drawn for every row, in row order, so a problem with fewer queries evaluates a
  prefix of one with more.
- Each selectivity is one workload, ``<kind>_sel_<s>`` (``composite`` for
  several predicates; ``0.01`` is written ``0p01``).

Dynamic problems
----------------
``T = floor(N * final_ratio + 0.5)`` IDs are updated over ``steps`` stages, with
``T`` kept in ``[1, N - 1]`` (``[1, N]`` for ``update_attr``).

- ``insert``: a random permutation maps IDs to base rows. The index is built
  from IDs ``[0, N - T)`` and the rest are inserted in consecutive runs.
- ``delete``, ``update_attr``: the targets are the first ``T`` IDs of a random
  permutation, split in that order into ``steps`` parts, each sorted.
- ``update_attr``: new values are drawn from ``values`` (default: the
  attribute's own distribution); a value equal to the current one is drawn
  again, so every target changes.

Every workload is searched after the build (stage 0) and after the update of
each stage. ``query_mode: full`` evaluates every query at every stage;
``chunked`` splits the queries into ``steps + 1`` consecutive parts. The
conditions are drawn as in a static problem, over every ID with the attribute
values drawn first. ``search: false`` gives an update-only problem.

Random streams
--------------
Every attribute, every workload and the updates have a stream of their own
(``STREAM_*`` below), so changing one attribute, appending a selectivity or
changing the ``dynamic`` block leaves the other draws unchanged. The same
config, seed and dataset files give the same directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import __version__
from .allocation import DEFAULT_BAND, DEFAULT_POWER, LABEL_MODES, AllocatedSampler
from .attributes import (
    ATTRIBUTE_INDEX,
    LabelColumn,
    NumericColumn,
    float32_bounds,
    generate_column,
    numeric_column,
    read_attribute_index,
    read_column,
    round_half_up,
)
from .conditions import ConditionSampler, Predicate, summarize
from .metric import check_metric
from .problem import (
    DEFAULT_SHA_CACHE,
    FORMAT_DTYPES,
    FORMAT_VERSION,
    canonical_json,
    dataset_sha256,
    load_vectors,
    sha256_file,
)

GENERATOR_NAME = "bfct-bench"
# The version of the files the generator and the ground truth tool write for
# the same inputs. The pipeline puts it into the key of a cached problem, so a
# problem cached by an older version is generated again instead of reused.
# Increase it when they write different files (2: gt_boundary.npy).
PROBLEM_FILES_VERSION = 2

# Vector file formats by file suffix.
SUFFIX_FORMATS = {".fvecs": "fvecs", ".bvecs": "bvecs", ".fbin": "fbin", ".u8bin": "u8bin", ".npy": "npy"}

# Tolerance of the manifest's "normalized" flag: |norm - 1| <= this, in float64.
NORMALIZED_TOL = 1e-4

# Random streams: SeedSequence(seed, spawn_key=(stream, index)).
STREAM_ATTRIBUTE = 0  # index: position in `attributes`
STREAM_WORKLOAD = 1  # index: position in `selectivities`
STREAM_DYNAMIC = 2  # index: DYNAMIC_TARGETS or DYNAMIC_VALUES
DYNAMIC_TARGETS = 0  # insert: the ID -> row permutation; delete, update_attr: the targets
DYNAMIC_VALUES = 1  # update_attr: the new values

DYNAMIC_OPERATIONS = ("insert", "delete", "update_attr")
QUERY_MODES = ("chunked", "full")
# Redraws of the update values that equal the current value, before giving up.
MAX_VALUE_ROUNDS = 1000

DEFAULT_ACCEPTANCE = {"abs_tol": 0.05, "rel_tol": 0.5, "max_retries": 100}

NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
PREDICATE_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ConfigError(ValueError):
    """The generator config is invalid."""


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def _keys(obj: Any, required: set[str], optional: set[str], where: str) -> None:
    _require(isinstance(obj, dict), f"{where}: expected a mapping")
    missing = required - obj.keys()
    unknown = obj.keys() - required - optional
    _require(not missing, f"{where}: missing keys {sorted(missing)}")
    _require(not unknown, f"{where}: unknown keys {sorted(unknown)}")


def _number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def _integer(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


# ---------------------------------------------------------------------------
# Config


def validate_attribute(a: Any, i: int | str) -> None:
    where = i if isinstance(i, str) else f"attributes[{i}]"
    _require(isinstance(a, dict) and a.get("kind") in ("numeric", "label"), f"{where}: kind must be numeric or label")
    if a.get("distribution") == "file":
        # Read from --attributes-dir; the dtype, value range and cardinality come from the files.
        _keys(a, {"name", "kind", "distribution"}, set(), where)
    elif a["kind"] == "numeric":
        dist = a.get("distribution")
        extra = {"uniform": set(), "normal": {"mean", "stddev"}}
        _require(dist in extra, f"{where}: distribution must be uniform, normal or file")
        _keys(a, {"name", "kind", "dtype", "distribution", "min", "max"} | extra[dist], set(), where)
        _require(a["dtype"] in ("int32", "float32"), f"{where}: dtype must be int32 or float32")
        _require(_number(a["min"]) and _number(a["max"]) and a["min"] <= a["max"], f"{where}: need min <= max")
        if a["dtype"] == "int32":
            _require(_integer(a["min"]) and _integer(a["max"]), f"{where}: int32 min and max must be integers")
            _require(-(2**31) <= a["min"] and a["max"] < 2**31, f"{where}: min and max must fit in int32")
        else:
            f32_max = float(np.finfo(np.float32).max)
            _require(-f32_max <= a["min"] and a["max"] <= f32_max, f"{where}: min and max must fit in float32")
            try:
                float32_bounds(float(a["min"]), float(a["max"]))
            except ValueError as e:
                raise ConfigError(f"{where}: {e}") from None
        if dist == "normal":
            _require(_number(a["mean"]) and _number(a["stddev"]) and a["stddev"] > 0, f"{where}: need stddev > 0")
    else:
        dist = a.get("distribution")
        extra = {"frequency_groups": {"frequencies"}, "zipf": {"max_frequency", "exponent"}}
        _require(dist in extra, f"{where}: distribution must be frequency_groups, zipf or file")
        _keys(a, {"name", "kind", "cardinality", "distribution"} | extra[dist], set(), where)
        _require(_integer(a["cardinality"]) and a["cardinality"] >= 1, f"{where}: cardinality must be >= 1")
        if dist == "frequency_groups":
            freqs = a["frequencies"]
            _require(isinstance(freqs, list) and 1 <= len(freqs) <= a["cardinality"],
                     f"{where}: frequencies must be a list of 1 to cardinality values")
            _require(all(_number(f) and 0 < f <= 1 for f in freqs), f"{where}: frequencies must be in (0, 1]")
        else:
            _require(_number(a["max_frequency"]) and 0 < a["max_frequency"] <= 1,
                     f"{where}: max_frequency must be in (0, 1]")
            _require(_number(a["exponent"]) and a["exponent"] > 0, f"{where}: exponent must be > 0")
    _require(isinstance(a["name"], str) and NAME_RE.match(a["name"]) is not None,
             f"{where}: name must match {NAME_RE.pattern}")


def load_config(path: Path) -> dict[str, Any]:
    """Read and validate a generator config; fill in the defaults."""

    return validate_config(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def validate_config(cfg: Any) -> dict[str, Any]:
    """Validate a generator config (a mapping) and fill in the defaults; the result is a new mapping."""

    _require(isinstance(cfg, dict), "config: expected a mapping")
    cfg = json.loads(json.dumps(cfg))  # a deep copy, so that the caller's mapping is not changed
    # A mutation-only problem (dynamic.search false) has no condition.
    searches = not isinstance(cfg.get("dynamic"), dict) or cfg["dynamic"].get("search", True) is not False
    condition_keys = {"predicates", "selectivities"} if searches else set()
    _keys(cfg, {"name", "seed", "dataset", "top_k", "attributes"} | condition_keys,
          {"dynamic"} | ({"acceptance", "queries", "condition_generation"} if searches else set()), "config")
    _require(isinstance(cfg["name"], str) and NAME_RE.match(cfg["name"]) is not None,
             f"name must match {NAME_RE.pattern}")
    _require(_integer(cfg["seed"]) and cfg["seed"] >= 0, "seed must be a non-negative integer")
    _keys(cfg["dataset"], {"name", "metric"}, set(), "dataset")
    _require(isinstance(cfg["dataset"]["name"], str), "dataset.name must be a string")
    try:
        check_metric(cfg["dataset"]["metric"])
    except ValueError as e:
        raise ConfigError(f"dataset.metric: {e}") from None
    _require(_integer(cfg["top_k"]) and cfg["top_k"] >= 1, "top_k must be a positive integer")
    # The first `queries` rows of the query file are evaluated (default: every row).
    cfg.setdefault("queries", None)
    _require(cfg["queries"] is None or (_integer(cfg["queries"]) and cfg["queries"] >= 1),
             "queries must be a positive integer")

    _require(isinstance(cfg["attributes"], list) and cfg["attributes"], "attributes must be a non-empty list")
    for i, a in enumerate(cfg["attributes"]):
        validate_attribute(a, i)
    names = [a["name"] for a in cfg["attributes"]]
    _require(len(set(names)) == len(names), "attribute names must be unique")
    kinds = {a["name"]: a["kind"] for a in cfg["attributes"]}
    # Real attributes have no distribution to draw inserted or updated values from.
    _require(cfg.get("dynamic") is None or not file_attributes(cfg),
             "attributes with distribution file cannot be used with a dynamic block")
    cfg["dynamic"] = validate_dynamic(cfg.get("dynamic"), cfg["attributes"])
    if not searches:
        cfg["predicates"], cfg["selectivities"] = [], []
        return cfg

    preds = cfg["predicates"]
    _require(isinstance(preds, list) and preds, "predicates must be a non-empty list")
    for i, p in enumerate(preds):
        _keys(p, {"id", "attribute"}, {"match"}, f"predicates[{i}]")
        _require(isinstance(p["id"], str) and PREDICATE_ID_RE.match(p["id"]) is not None
                 and p["id"] not in ("and", "or"), f"predicates[{i}]: invalid id {p['id']!r}")
        _require(p["attribute"] in kinds, f"predicates[{i}]: unknown attribute {p['attribute']!r}")
        if "match" in p:
            _require(kinds[p["attribute"]] == "label" and p["match"] in ("all", "any"),
                     f"predicates[{i}]: match must be all or any, on a label attribute")
    ids = [p["id"] for p in preds]
    attrs = [p["attribute"] for p in preds]
    _require(len(set(ids)) == len(ids), "predicate ids must be unique")
    _require(len(set(attrs)) == len(attrs), "each attribute may appear in at most one predicate")
    _require(sum(kinds[a] == "label" for a in attrs) <= 1, "at most one predicate may be on a label attribute")

    sels = cfg["selectivities"]
    _require(isinstance(sels, list) and sels and all(_number(s) and 0 < s <= 1 for s in sels),
             "selectivities must be a non-empty list of values in (0, 1]")
    keys = [selectivity_key(s) for s in sels]
    _require(len(set(keys)) == len(keys) and "0" not in keys,
             "selectivities must be distinct to 6 decimal places and not round to 0")

    acceptance = {**DEFAULT_ACCEPTANCE, **(cfg.get("acceptance") or {})}
    _keys(acceptance, set(DEFAULT_ACCEPTANCE), set(), "acceptance")
    _require(_number(acceptance["abs_tol"]) and acceptance["abs_tol"] >= 0, "acceptance.abs_tol must be >= 0")
    _require(_number(acceptance["rel_tol"]) and acceptance["rel_tol"] >= 0, "acceptance.rel_tol must be >= 0")
    _require(_integer(acceptance["max_retries"]) and acceptance["max_retries"] >= 1,
             "acceptance.max_retries must be >= 1")
    cfg["acceptance"] = acceptance
    # Only when given: a config without it keeps its content, and so the key
    # of its cached problem (bfct_bench.pipeline).
    if "condition_generation" in cfg:
        cfg["condition_generation"] = validate_condition_generation(cfg["condition_generation"], preds, kinds)
    return cfg


def validate_condition_generation(gen: Any, preds: list[dict[str, Any]], kinds: dict[str, str]) -> dict[str, Any]:
    """Validate the ``condition_generation`` block and fill in its defaults (``bfct_bench.allocation``)."""

    where = "condition_generation"
    _keys(gen, {"label_mode"}, {"label_selectivity_power", "label_band"}, where)
    out = {"label_mode": gen["label_mode"], "label_selectivity_power": gen.get("label_selectivity_power", DEFAULT_POWER)}
    _require(out["label_mode"] in LABEL_MODES, f"{where}.label_mode must be one of {', '.join(LABEL_MODES)}")
    power = out["label_selectivity_power"]
    _require(_number(power) and 0 < power < 1, f"{where}.label_selectivity_power must be in (0, 1)")
    # label_band applies to multiple only. single rejects it, and leaves it out
    # of the normalized block, so that the block (and the key of the cached
    # problem, bfct_bench.pipeline) holds only what changes the conditions.
    if out["label_mode"] == "multiple":
        band = gen.get("label_band", DEFAULT_BAND)
        _require(_number(band) and band >= 0, f"{where}.label_band must be >= 0")
        out["label_band"] = band
    else:
        _require("label_band" not in gen, f"{where}.label_band applies to label_mode multiple only")
    label_preds = [p for p in preds if kinds[p["attribute"]] == "label"]
    _require(len(preds) == 2 and len(label_preds) == 1,
             f"{where} needs exactly one label predicate and one range predicate")
    if out["label_mode"] == "multiple":
        _require(label_preds[0].get("match") == "any", f"{where}.label_mode multiple needs match: any")
    return out


def validate_dynamic(dyn: Any, attributes: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Validate the ``dynamic`` block and fill in its defaults; ``None`` for a static problem."""

    if dyn is None:
        return None
    _require(isinstance(dyn, dict) and dyn.get("operation") in DYNAMIC_OPERATIONS,
             f"dynamic.operation must be one of {', '.join(DYNAMIC_OPERATIONS)}")
    op = dyn["operation"]
    search = dyn.get("search", True)
    _require(isinstance(search, bool), "dynamic.search must be true or false")
    optional = {"search"} | ({"query_mode"} if search else set()) | ({"values"} if op == "update_attr" else set())
    required = {"operation", "steps", "final_ratio"} | ({"attribute"} if op == "update_attr" else set())
    _keys(dyn, required, optional, "dynamic")
    _require(_integer(dyn["steps"]) and dyn["steps"] >= 1, "dynamic.steps must be a positive integer")
    ratio = dyn["final_ratio"]
    if op == "update_attr":
        _require(_number(ratio) and 0 < ratio <= 1, "dynamic.final_ratio must be in (0, 1] for update_attr")
    else:
        _require(_number(ratio) and 0 < ratio < 1, f"dynamic.final_ratio must be in (0, 1) for {op}")
    out = {"operation": op, "steps": int(dyn["steps"]), "final_ratio": float(ratio), "search": search,
           "query_mode": dyn.get("query_mode", "chunked") if search else None}
    if search:
        _require(out["query_mode"] in QUERY_MODES, f"dynamic.query_mode must be one of {', '.join(QUERY_MODES)}")
    if op == "update_attr":
        spec = next((a for a in attributes if a["name"] == dyn["attribute"]), None)
        _require(spec is not None and spec["kind"] == "numeric", "dynamic.attribute must name a numeric attribute")
        values = dyn.get("values")
        if values is None:
            # Default: the attribute's own distribution and value range.
            values = {k: v for k, v in spec.items() if k not in ("name", "kind", "dtype")}
        _require(isinstance(values, dict), "dynamic.values must be a mapping")
        # The new values keep the attribute's identity and dtype; values only
        # gives their distribution and range.
        fixed = sorted({"name", "kind", "dtype"} & values.keys())
        _require(not fixed, f"dynamic.values: keys {fixed} are not allowed (they come from the attribute)")
        validate_attribute({**values, "name": spec["name"], "kind": "numeric", "dtype": spec["dtype"]},
                           "dynamic.values")
        out["attribute"] = spec["name"]
        out["values"] = dict(values)
    return out


def file_attributes(cfg: dict[str, Any]) -> list[str]:
    """The names of the attributes read from files (``distribution: file``)."""

    return [a["name"] for a in cfg["attributes"] if a["distribution"] == "file"]


def update_value_spec(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """The numeric attribute spec the update values are drawn from (``update_attr`` only)."""

    dyn = cfg["dynamic"]
    if dyn is None or dyn["operation"] != "update_attr":
        return None
    spec = next(a for a in cfg["attributes"] if a["name"] == dyn["attribute"])
    return {**dyn["values"], "name": spec["name"], "kind": "numeric", "dtype": spec["dtype"]}


def selectivity_key(s: float) -> str:
    """Filename-safe token of a selectivity: 6 decimal places, ``.`` -> ``p``."""

    return f"{float(s):.6f}".rstrip("0").rstrip(".").replace(".", "p")


def predicate_list(cfg: dict[str, Any]) -> list[Predicate]:
    kinds = {a["name"]: a["kind"] for a in cfg["attributes"]}
    def kind(p: dict[str, Any]) -> str:
        if kinds[p["attribute"]] != "label":
            return "range"
        return "label_any" if p.get("match") == "any" else "label"

    return [Predicate(p["id"], p["attribute"], kind(p)) for p in cfg["predicates"]]


def workload_id(predicates: list[Predicate], s: float) -> str:
    kind = predicates[0].kind if len(predicates) == 1 else "composite"
    return f"{kind}_sel_{selectivity_key(s)}"


def stream(seed: int, kind: int, index: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(kind, index)))


# ---------------------------------------------------------------------------
# Files


def save_npy(path: Path, arr: np.ndarray, dtype: str) -> None:
    """Write a version 1.0, little-endian, C-order ``.npy`` file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.lib.format.write_array(f, np.ascontiguousarray(arr, dtype=np.dtype(dtype).newbyteorder("<")),
                                  version=(1, 0), allow_pickle=False)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scan_vectors(role: str, vectors: np.ndarray, chunk_rows: int = 1 << 16) -> bool:
    """Check that every value is finite; return whether every row has unit L2 norm.

    The norm is computed in float64 and must be within ``NORMALIZED_TOL`` of 1.
    Floating-point files are read to the end, since any row may hold a NaN or
    an infinity; integer files stop at the first row that is not normalized.
    """

    floating = np.issubdtype(vectors.dtype, np.floating)
    normalized = True
    for start in range(0, vectors.shape[0], chunk_rows):
        chunk = np.asarray(vectors[start : start + chunk_rows])
        if floating and not np.all(np.isfinite(chunk)):
            bad = start + int(np.flatnonzero(~np.all(np.isfinite(chunk), axis=1))[0])
            raise ValueError(f"{role} file: row {bad} holds a NaN or an infinity")
        if normalized:
            norms = np.linalg.norm(chunk.astype(np.float64), axis=1)
            normalized = bool(np.all(np.abs(norms - 1.0) <= NORMALIZED_TOL))
        if not normalized and not floating:
            break
    return normalized


def dataset_entry(role: str, path: Path, sha_cache: Path | None) -> tuple[dict[str, Any], np.ndarray]:
    fmt = SUFFIX_FORMATS.get(Path(path).suffix.lower())
    if fmt is None:
        raise ValueError(f"{role} file {path}: unknown format (suffixes: {', '.join(SUFFIX_FORMATS)})")
    vectors = load_vectors(path, fmt)
    dtype = vectors.dtype.name
    if dtype not in FORMAT_DTYPES[fmt]:
        raise ValueError(f"{role} file {path}: dtype {dtype} is not allowed for {fmt}")
    entry = {"format": fmt, "dtype": dtype, "count": int(vectors.shape[0]), "dim": int(vectors.shape[1]),
             "sha256": dataset_sha256(path, sha_cache)}
    return entry, vectors


def attribute_declaration(spec: dict[str, Any], update: dict[str, Any] | None = None,
                          column: NumericColumn | LabelColumn | None = None) -> dict[str, Any]:
    """The ``manifest.attributes`` entry of one attribute.

    A numeric attribute's declared range covers every value it ever holds: with
    ``update`` (the spec of its update values), the union of both ranges. An
    attribute read from a file takes its dtype, range or cardinality from its
    ``column``.
    """

    if spec["distribution"] == "file":
        assert column is not None
        if isinstance(column, LabelColumn):
            return {"name": spec["name"], "kind": "label", "cardinality": column.cardinality}
        v = column.values
        cast = int if v.dtype.kind == "i" else float
        return {"name": spec["name"], "kind": "numeric", "dtype": v.dtype.name, "min": cast(v.min()),
                "max": cast(v.max())}
    if spec["kind"] == "label":
        return {"name": spec["name"], "kind": "label", "cardinality": int(spec["cardinality"])}
    cast = int if spec["dtype"] == "int32" else float
    low, high = spec["min"], spec["max"]
    if update is not None:
        low, high = min(low, update["min"]), max(high, update["max"])
    return {"name": spec["name"], "kind": "numeric", "dtype": spec["dtype"], "min": cast(low), "max": cast(high)}


def write_attribute(root: Path, name: str, column: NumericColumn | LabelColumn, count: int) -> str:
    """Write the files of one attribute under ``root`` and return its ``values`` digest.

    The digest is the one of ``input_digest``, over IDs ``[0, count)``. A label
    column's CSR arrays exist only inside this function.
    """

    h = hashlib.sha256()
    if isinstance(column, LabelColumn):
        offsets, labels = column.csr()
        save_npy(root / f"attributes/{name}.offsets.npy", offsets, "int64")
        save_npy(root / f"attributes/{name}.labels.npy", labels, "int32")
        h.update(memoryview(offsets[: count + 1].astype("<i8", copy=False)))
        h.update(memoryview(labels[: int(offsets[count])].astype("<i4", copy=False)))
    else:
        values = column.values.astype(column.values.dtype.newbyteorder("<"), copy=False)
        save_npy(root / f"attributes/{name}.npy", values, values.dtype.name)
        h.update(memoryview(values[:count]))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Dynamic problems


def target_count(n: int, dyn: dict[str, Any]) -> int:
    """``T``: how many IDs are inserted, deleted or updated over all stages.

    ``floor(N * final_ratio + 0.5)``, kept in ``[1, N - 1]`` for insert and
    delete (some IDs must remain on both sides) and in ``[1, N]`` for update_attr.
    """

    t = int(round_half_up(n * dyn["final_ratio"]))
    upper = n if dyn["operation"] == "update_attr" else n - 1
    return min(max(t, 1), upper)


def draw_update_values(spec: dict[str, Any], current: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """New values for IDs whose current values are ``current``, each different from its current value.

    The values are drawn from ``spec`` (a numeric attribute spec) in order, and
    every value equal to the current one is drawn again, in order, until none is.
    """

    values = numeric_column(spec, current.size, rng).values
    for _ in range(MAX_VALUE_ROUNDS):
        same = np.flatnonzero(values == current)
        if same.size == 0:
            return values
        values[same] = numeric_column(spec, same.size, rng).values
    raise ValueError(f"dynamic.values: could not draw values different from the current ones of "
                     f"{spec['name']!r} in {MAX_VALUE_ROUNDS} rounds; widen the value range")


def initial_count(n: int, dyn: dict[str, Any] | None) -> int:
    """The number of IDs the index is built from: ``N - T`` for insert, otherwise ``N``."""

    return n - target_count(n, dyn) if dyn is not None and dyn["operation"] == "insert" else n


def write_updates(root: Path, cfg: dict[str, Any], n: int, updated: NumericColumn | None,
                  log: Any) -> tuple[list[dict[str, Any]], str]:
    """Draw the updates of a dynamic problem and write their files under ``root``.

    Returns the update operations of stages ``1 .. steps`` in order (without
    ``stage``) and the ``id_to_row`` digest of ``input_digest``. ``updated``
    is the column of the updated attribute (update_attr only); it is not
    modified.

    - insert: a permutation of the rows maps IDs to rows (``id_to_row.npy``);
      the index is built from IDs ``[0, N - T)`` and IDs ``[N - T, N)`` are
      inserted in ``steps`` consecutive runs.
    - delete, update_attr: the first ``T`` IDs of a permutation of all IDs are
      the targets, split in that order into ``steps`` parts, each sorted.
    - update_attr: the values of each part are drawn in ID order, from the
      update value spec, different from the current value.
    """

    dyn = cfg["dynamic"]
    op = dyn["operation"]
    seed = int(cfg["seed"])
    t = target_count(n, dyn)
    _require(dyn["steps"] <= t, f"dynamic.steps ({dyn['steps']}) exceeds the number of updated IDs ({t})")
    rng = stream(seed, STREAM_DYNAMIC, DYNAMIC_TARGETS)
    ops: list[dict[str, Any]] = []
    if op == "insert":
        id_to_row = rng.permutation(n).astype("<i8")
        save_npy(root / "id_to_row.npy", id_to_row, "int64")
        initial = n - t
        digest = sha256_bytes(memoryview(id_to_row[:initial]).tobytes())
        del id_to_row
        for s, part in enumerate(np.array_split(np.arange(initial, n, dtype=np.int64), dyn["steps"]), start=1):
            ops.append({"op": "insert", "op_id": f"insert_s{s:02d}", "first_id": int(part[0]), "count": int(part.size)})
        log(f"[generate] insert: {initial} initial IDs, {t} inserted in {dyn['steps']} steps")
        return ops, digest

    targets = rng.permutation(n)[:t].astype(np.int64)
    parts = [np.sort(p) for p in np.array_split(targets, dyn["steps"])]
    del targets
    value_spec = update_value_spec(cfg)
    current = None if updated is None else updated.values.copy()
    value_rng = stream(seed, STREAM_DYNAMIC, DYNAMIC_VALUES)
    for s, ids in enumerate(parts, start=1):
        op_id = f"{op}_s{s:02d}"
        save_npy(root / f"updates/{op_id}/ids.npy", ids, "int64")
        entry: dict[str, Any] = {"op": op, "op_id": op_id, "count": int(ids.size)}
        if op == "update_attr":
            assert current is not None and value_spec is not None
            values = draw_update_values(value_spec, current[ids], value_rng)
            current[ids] = values
            save_npy(root / f"updates/{op_id}/values.npy", values, value_spec["dtype"])
            entry["attribute"] = dyn["attribute"]
        ops.append(entry)
    log(f"[generate] {op}: {t} IDs in {dyn['steps']} steps")
    return ops, "identity"


def live_counts(ops: list[dict[str, Any]]) -> tuple[dict[int, int], dict[str, int]]:
    """The number of live IDs, replayed once over ``ops``.

    Returns two maps: by stage, the count after the stage's last operation
    (stage 0: after the build), and by search checkpoint, the count when the
    search runs. ``manifest.stages`` and ``manifest.ground_truth`` take their
    ``live_count`` from the same replay, so the two cannot disagree.
    """

    live = 0
    by_stage: dict[int, int] = {}
    by_checkpoint: dict[str, int] = {}
    for op in ops:
        if op["op"] in ("build", "insert"):
            live += int(op["count"])
        elif op["op"] == "delete":
            live -= int(op["count"])
        elif op["op"] == "search":
            by_checkpoint[op["checkpoint"]] = live
        by_stage[int(op["stage"])] = live
    return by_stage, by_checkpoint


# ---------------------------------------------------------------------------
# Generation


def write_inputs(root: Path, cfg: dict[str, Any], dataset: dict[str, Any], log: Any,
                 attributes_dir: Path | None = None) -> dict[str, Any]:
    """Write the attributes, updates, workloads, ``ops.jsonl`` and a provisional ``manifest.json`` under ``root``.

    Returns the manifest without ``files``. To bound the memory, every
    attribute is written as soon as it is drawn, only the attributes of
    predicates and of updates are kept, and nothing drawn here outlives this
    function, so the ground truth tool does not run beside it.
    """

    seed = int(cfg["seed"])
    dyn = cfg["dynamic"]
    n, nq = dataset["base"]["count"], dataset["query"]["count"]
    count = initial_count(n, dyn)
    predicates = predicate_list(cfg)
    used = {p.attribute for p in predicates}
    updated_name = dyn["attribute"] if dyn is not None and dyn["operation"] == "update_attr" else None

    log(f"[generate] drawing {len(cfg['attributes'])} attributes for {n} IDs")
    value_spec = update_value_spec(cfg)
    index = None
    params: dict[str, Any] = {"config": cfg}
    if file_attributes(cfg):
        _require(attributes_dir is not None,
                 f"attributes {file_attributes(cfg)} have distribution file: give --attributes-dir")
        index = read_attribute_index(attributes_dir)
        params["attributes_index_sha256"] = sha256_file(Path(attributes_dir) / ATTRIBUTE_INDEX)
    declarations = []
    digests: dict[str, str] = {}
    columns: dict[str, NumericColumn | LabelColumn] = {}
    updated: NumericColumn | None = None
    for i, spec in enumerate(cfg["attributes"]):
        if spec["distribution"] == "file":
            log(f"[generate] reading attribute {spec['name']} from {attributes_dir}")
            column = read_column(attributes_dir, spec, n, index)
        else:
            column = generate_column(spec, n, stream(seed, STREAM_ATTRIBUTE, i))
        declarations.append(attribute_declaration(spec, value_spec if spec["name"] == updated_name else None, column))
        digests[spec["name"]] = write_attribute(root, spec["name"], column, count)
        if spec["name"] in used:
            columns[spec["name"]] = column
        if spec["name"] == updated_name:
            assert isinstance(column, NumericColumn)
            updated = column
        del column

    update_ops: list[dict[str, Any]] = []
    id_to_row_digest = "identity"
    if dyn is not None:
        update_ops, id_to_row_digest = write_updates(root, cfg, n, updated, log)
    del updated

    input_digest = sha256_bytes(canonical_json({
        "base_sha256": dataset["base"]["sha256"],
        "metric": dataset["metric"],
        "count": count,
        "id_to_row": id_to_row_digest,
        "attributes": [{"declaration": d, "values": digests[d["name"]]} for d in declarations],
    }).encode("ascii"))

    # Conditions are drawn for every query row, but only the first `evaluated`
    # rows are searched. The conditions of a row are drawn in row order, so
    # they do not depend on `queries`, and a problem with fewer queries
    # evaluates a prefix of one with more.
    evaluated = nq if cfg.get("queries") is None else cfg["queries"]
    _require(evaluated <= nq, f"queries ({evaluated}) exceeds the {nq} rows of the query file")
    workloads, filters = draw_workloads(root, cfg, predicates, columns, n, nq, evaluated, log)
    del columns

    # build, then per stage: the update (stages 1 ..), then a search of every workload.
    steps = 0 if dyn is None else dyn["steps"]
    chunked = dyn is not None and dyn["query_mode"] == "chunked"
    if dyn is not None and dyn["search"] and chunked:
        _require(evaluated >= steps + 1,
                 f"dynamic.query_mode chunked needs at least steps + 1 ({steps + 1}) queries")
    chunks = np.array_split(np.arange(evaluated, dtype=np.int64), steps + 1)
    ops: list[dict[str, Any]] = [{"op": "build", "op_id": "build", "stage": 0, "count": count,
                                  "input_digest": input_digest}]
    for stage in range(steps + 1):
        if stage > 0:
            ops.append({**update_ops[stage - 1], "stage": stage})
        for wid in filters:
            checkpoint = f"s{stage:02d}_{wid}"
            if chunked:
                save_npy(root / f"checkpoints/{checkpoint}/queries.npy", chunks[stage], "int64")
            elif evaluated < nq:
                save_npy(root / f"checkpoints/{checkpoint}/queries.npy", np.arange(evaluated, dtype=np.int64),
                         "int64")
            ops.append({"op": "search", "op_id": f"search_{checkpoint}", "stage": stage, "checkpoint": checkpoint,
                        "workload": wid})
    write_text(root / "ops.jsonl", "".join(canonical_json(op) + "\n" for op in ops))

    stages = []
    if dyn is not None:
        changed = 0
        live, _ = live_counts(ops)
        for stage in range(steps + 1):
            if stage > 0:
                changed += int(update_ops[stage - 1]["count"])
            stages.append({"stage": stage, "change_ratio": changed / n, "live_count": live[stage]})
    manifest: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "name": cfg["name"],
        "dataset": dataset,
        "top_k": int(cfg["top_k"]),
        "attributes": declarations,
        "predicates": {p.id: {"attribute": p.attribute, "kind": p.kind} for p in predicates},
        "expression": " and ".join(p.id for p in predicates),
        "workloads": workloads,
        "dynamic": None if dyn is None else {**dyn, "initial_count": count, "target_count": target_count(n, dyn)},
        "stages": stages,
        "ground_truth": {},
        "generator": {"name": GENERATOR_NAME, "version": __version__, "seed": seed,
                      "params": params},
        "files": {},
    }
    # The ground truth tool reads the problem through the manifest; the
    # checkpoint statistics and the file digests are added once gt.npy exists.
    write_text(root / "manifest.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def draw_workloads(root: Path, cfg: dict[str, Any], predicates: list[Predicate],
                   columns: dict[str, NumericColumn | LabelColumn], n: int, nq: int, evaluated: int,
                   log: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Draw and write the conditions of every workload; return the manifest entries and the workload IDs.

    Conditions are drawn over every ID with the initial attribute values, also
    in a dynamic problem. The statistics of the manifest entries cover the
    first ``evaluated`` query rows, the ones that are searched.
    """

    if not predicates:
        return [], []
    seed = int(cfg["seed"])
    acc = cfg["acceptance"]
    allocation = cfg.get("condition_generation")
    sampler: ConditionSampler | AllocatedSampler
    if allocation is None:
        sampler = ConditionSampler(predicates, columns, n, float(acc["abs_tol"]), float(acc["rel_tol"]),
                                   int(acc["max_retries"]))
    else:
        # single has no label_band (validate_condition_generation) and does not use it.
        sampler = AllocatedSampler(predicates, columns, n, allocation["label_mode"],
                                   float(allocation["label_selectivity_power"]),
                                   float(allocation.get("label_band", DEFAULT_BAND)),
                                   float(acc["abs_tol"]), float(acc["rel_tol"]), int(acc["max_retries"]))
    columns.clear()  # the sampler holds the only references, and may drop posting lists it no longer needs
    for s in cfg["selectivities"]:
        sampler.check_feasible(float(s))
    workloads, ids = [], []
    for w, s in enumerate(cfg["selectivities"]):
        target = float(s)
        wid = workload_id(predicates, target)
        t0 = time.monotonic()
        rng = stream(seed, STREAM_WORKLOAD, w)
        lines, realized, retries = [], np.empty(nq), np.empty(nq)
        records = []  # the per-query generation statistics, if the sampler has any
        for q in range(nq):
            res = sampler.sample(target, rng)
            lines.append(canonical_json(res.values) + "\n")
            realized[q], retries[q] = res.realized, res.retries
            record = res.record()
            if record is not None:
                records.append(record)
        write_text(root / f"workloads/{wid}/filters.jsonl", "".join(lines))
        realized, retries = realized[:evaluated], retries[:evaluated]
        abs_err = np.abs(realized - target)
        rel_err = abs_err / target
        entry = {"workload_id": wid, "selectivity_target": target, "selectivity_realized": float(np.mean(realized))}
        for name, arr in (("abs_err", abs_err), ("rel_err", rel_err), ("retry", retries)):
            entry.update({f"{name}_{k}": v for k, v in summarize(arr).items()})
        message = ""
        if records:
            assert len(records) == nq
            write_text(root / f"workloads/{wid}/generation.jsonl",
                       "".join(canonical_json(r) + "\n" for r in records))
            extra, message = sampler.workload_statistics(records[:evaluated], target)
            entry.update(extra)
        workloads.append(entry)
        ids.append(wid)
        log(f"[generate]   {wid}: realized {entry['selectivity_realized']:.6g}, "
            f"retries mean {entry['retry_mean']:.2f}{message} ({time.monotonic() - t0:.1f} s)")
    return workloads, ids


def read_ops(root: Path) -> list[dict[str, Any]]:
    """Every operation of ``ops.jsonl``."""

    lines = (root / "ops.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def checkpoint_statistics(root: Path) -> dict[str, dict[str, Any]]:
    """``manifest.ground_truth``: per search checkpoint, the tie counts, the live IDs and the selectivity.

    ``selectivity`` is the mean over the evaluated queries of the matching live
    IDs (``matches.npy``) divided by the live IDs at the checkpoint.
    """

    ops = read_ops(root)
    _, live = live_counts(ops)
    stats = {}
    for op in ops:
        if op["op"] != "search":
            continue
        cp = op["checkpoint"]
        counts = np.diff(np.load(root / f"checkpoints/{cp}/gt_ties.offsets.npy"))
        matches = np.load(root / f"checkpoints/{cp}/matches.npy")
        stats[cp] = {"ties_max": int(counts.max(initial=0)), "ties_total": int(counts.sum()),
                     "live_count": live[cp],
                     "selectivity": float(np.mean(matches / live[cp])) if matches.size and live[cp] else None}
    return stats


def file_digests(root: Path) -> dict[str, str]:
    """``manifest.files``: the SHA-256 of every file under ``root`` except ``manifest.json``."""

    return {p.relative_to(root).as_posix(): sha256_file(p)
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "manifest.json"}


def generate(config: Path | dict[str, Any], base_path: Path, query_path: Path, out_dir: Path, ground_truth: Path, *,
             threads: int | None = None, sha_cache: Path | None = DEFAULT_SHA_CACHE, log: Any = None,
             attributes_dir: Path | None = None) -> Path:
    """Write the problem directory ``out_dir`` and return it. ``out_dir`` must not exist.

    ``config`` is a generator config file or an already read config mapping.
    """

    if log is None:
        def log(message: str) -> None:
            print(message, flush=True)
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise FileExistsError(f"output directory already exists: {out_dir}")
    # Absolute, so that subprocess runs this file even when the path has no
    # directory part ("./ground_truth" becomes "ground_truth" as a Path, which
    # would be searched in PATH).
    ground_truth = Path(ground_truth).resolve()
    if not ground_truth.is_file():
        raise FileNotFoundError(f"ground truth tool not found: {ground_truth} (build the runners first)")
    cfg = validate_config(config) if isinstance(config, dict) else load_config(config)

    log(f"[generate] {cfg['name']}: reading the dataset files")
    base_entry, base = dataset_entry("base", base_path, sha_cache)
    query_entry, query = dataset_entry("query", query_path, sha_cache)
    if base_entry["dim"] != query_entry["dim"] or base_entry["dtype"] != query_entry["dtype"]:
        raise ValueError("base and query files differ in dimension or dtype")
    base_normalized = scan_vectors("base", base)
    query_normalized = scan_vectors("query", query)
    dataset = {"name": cfg["dataset"]["name"], "metric": cfg["dataset"]["metric"], "base": base_entry,
               "query": query_entry, "normalized": base_normalized and query_normalized}
    del base, query

    tmp_dir = out_dir.with_name(f".{out_dir.name}.tmp-{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    try:
        manifest = write_inputs(tmp_dir, cfg, dataset, log, attributes_dir)
        log("[generate] computing the ground truth")
        cmd = [str(ground_truth), "--problem", str(tmp_dir), "--base", str(base_path), "--query",
               str(query_path), "--out", str(tmp_dir / "checkpoints")]
        if threads:
            cmd += ["--threads", str(threads)]
        subprocess.run(cmd, check=True)
        manifest["ground_truth"] = checkpoint_statistics(tmp_dir)
        manifest["files"] = file_digests(tmp_dir)
        write_text(tmp_dir / "manifest.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        os.replace(tmp_dir, out_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    log(f"[generate] wrote {out_dir}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True, help="generator config (YAML)")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="problem directory to create")
    parser.add_argument("--ground-truth", type=Path, default=Path("runners/build/ground_truth/ground_truth"),
                        help="ground truth tool (default: %(default)s)")
    parser.add_argument("--threads", type=int, default=None, help="threads of the ground truth tool")
    parser.add_argument("--sha-cache", type=Path, default=DEFAULT_SHA_CACHE,
                        help="JSON file remembering dataset digests (default: %(default)s)")
    parser.add_argument("--attributes-dir", type=Path, default=None,
                        help="attribute directory of the attributes with distribution file")
    args = parser.parse_args(argv)
    try:
        generate(args.config, args.base, args.query, args.out, args.ground_truth, threads=args.threads,
                 sha_cache=args.sha_cache, attributes_dir=args.attributes_dir)
    except (ConfigError, ValueError, FileExistsError, FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
