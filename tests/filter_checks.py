"""Checks of the search outputs of the runners that filter inline or with a bitmap (faiss, hnswlib, ACORN)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def ids_of(out: Path, cp: str, k: int) -> np.ndarray:
    return np.load(out / f"search/{cp}/{k}/ids.npy")


CONDITION_INDEX_KEYS = ("condition_index_build_sec", "condition_index_update_sec", "condition_index_bytes")


def bitmap_config(config: dict) -> dict:
    """The run.json with the condition evaluated into a bitmap before the search (build parameter filter)."""
    return {**config, "name": f"{config['name']}_bitmap", "build": {**config["build"], "filter": "bitmap"}}


def check_filter_structures(inline_out: Path, bitmap_out: Path) -> tuple[dict, dict]:
    """Each filter mode keeps only its own structures: the attribute store (inline) or the shared evaluator's index (bitmap)."""
    inline, bitmap = (json.loads((out / "summary.json").read_text()) for out in (inline_out, bitmap_out))
    assert inline["attribute_store_bytes"] > 0
    assert all(inline[k] is None for k in CONDITION_INDEX_KEYS)
    assert bitmap["attribute_store_bytes"] is None
    assert bitmap["condition_index_build_sec"] > 0 and bitmap["condition_index_bytes"] > 0
    # aux_size_bytes: the store (inline) or the evaluator's index without the
    # live bitmap (bitmap).
    assert inline["aux_size_bytes"] == inline["attribute_store_bytes"]
    assert 0 < bitmap["aux_size_bytes"] < bitmap["condition_index_bytes"]
    return inline, bitmap


def check_inline_outputs(out: Path, cp: str, k: int, empty: list[int]) -> dict:
    """Outputs of an inline search set: latency only, and -1 for the queries that match nothing."""
    d = out / f"search/{cp}/{k}"
    assert not (d / "filter_ms.npy").exists() and not (d / "search_ms.npy").exists()
    assert np.all(np.load(d / "latency_ms.npy") > 0)
    assert np.all(np.load(d / "ids.npy")[empty] == -1)
    stats = json.loads((d / "stats.json").read_text())
    assert stats["filter"] == "inline" and "filter_evaluations_mean" not in stats
    assert "unsatisfiable_queries" not in stats
    return stats


def check_bitmap_outputs(out: Path, cp: str, k: int, empty: list[int]) -> dict:
    """Outputs of a bitmap search set: the two parts timed apart, and the queries that match nothing not searched."""
    d = out / f"search/{cp}/{k}"
    filter_ms, search_ms, latency = (np.load(d / f"{n}.npy") for n in ("filter_ms", "search_ms", "latency_ms"))
    assert np.all(latency >= filter_ms) and np.all(search_ms >= 0)
    stats = json.loads((d / "stats.json").read_text())
    assert stats["filter"] == "bitmap" and stats["unsatisfiable_queries"] == len(empty)
    assert np.all(search_ms[empty] == 0) and np.all(np.load(d / "ids.npy")[empty] == -1)
    return stats


