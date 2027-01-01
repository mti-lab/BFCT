"""Tests of prepare_arxiv.py on a small synthetic copy of the distributed files."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))

import prepare_arxiv as p

DATES = ["Mon, 2 Apr 2007 19:18:42 GMT", "Sat, 31 Mar 2007 02:26:18 GMT", "Thu, 1 Jan 1970 00:00:10 GMT"]
LABELS = [["cs.LG", "math.CO"], ["math.CO"], ["hep-ph", "math.CO", "math.ST"]]


def write_dataset(root: Path, *, payloads: list[dict] | None = None) -> Path:
    vectors = np.eye(3, 4, dtype=np.float32)
    np.save(root / "vectors.npy", vectors)
    rows = payloads if payloads is not None else [
        {"labels": labels, "versions": [{"version": "v1", "created": date}]}
        for labels, date in zip(LABELS, DATES)
    ]
    (root / "payloads.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # The first two queries are base rows and equal; the last one is not a base row.
    queries = [vectors[0], vectors[0], np.array([0, 0, 0, 1], dtype=np.float32)]
    (root / "tests.jsonl").write_text(
        "".join(json.dumps({"query": q.tolist(), "conditions": {}}) + "\n" for q in queries), encoding="utf-8")
    return root


def test_prepare_writes_the_query_file_and_the_attributes(tmp_path: Path) -> None:
    out = p.prepare(write_dataset(tmp_path), tmp_path / "out")

    queries = np.load(out / "arxiv_query.npy")
    assert queries.dtype == np.float32
    assert queries.shape == (3, 4)

    attributes = out / "attributes"
    # math.CO (3) comes first; the others (1 each) follow by name.
    assert [(x["label"], x["name"], x["count"]) for x in json.loads((attributes / "category_labels.json").read_text())] \
        == [(0, "math.CO", 3), (1, "cs.LG", 1), (2, "hep-ph", 1), (3, "math.ST", 1)]
    assert np.load(attributes / "category.offsets.npy").tolist() == [0, 2, 3, 6]
    assert np.load(attributes / "category.labels.npy").tolist() == [0, 1, 0, 0, 2, 3]

    # math.CO and math.ST of the third paper become one label.
    assert [(x["name"], x["count"]) for x in json.loads((attributes / "archive_labels.json").read_text())] \
        == [("math", 3), ("cs", 1), ("hep-ph", 1)]
    assert np.load(attributes / "archive.offsets.npy").tolist() == [0, 2, 3, 5]
    assert np.load(attributes / "archive.labels.npy").tolist() == [0, 1, 0, 0, 2]
    assert np.load(attributes / "category.offsets.npy").dtype == np.int64
    assert np.load(attributes / "category.labels.npy").dtype == np.int32

    submitted = np.load(attributes / "submitted_at.npy")
    assert submitted.dtype == np.int32
    assert submitted.tolist() == [1175541522, 1175307978, 10]


def test_index_and_manifest_describe_the_files(tmp_path: Path) -> None:
    out = p.prepare(write_dataset(tmp_path), tmp_path / "out")
    index = json.loads((out / "attributes" / "attributes.json").read_text())
    assert index["count"] == 3
    assert [(a["name"], a["kind"]) for a in index["attributes"]] \
        == [("category", "label"), ("archive", "label"), ("submitted_at", "numeric")]
    for attribute in index["attributes"]:
        for name, digest in attribute["files"].items():
            assert hashlib.sha256((out / "attributes" / name).read_bytes()).hexdigest() == digest

    manifest = json.loads((out / "arxiv_manifest.json").read_text())
    assert manifest["base"] == {"file": "vectors.npy", "shape": [3, 4], "dtype": "float32"}
    assert manifest["query"]["distinct"] == 2
    assert manifest["source"]["files"]["vectors.npy"] == hashlib.sha256((tmp_path / "vectors.npy").read_bytes()).hexdigest()


def test_parse_created_ignores_the_time_zone_of_the_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    expected = p.parse_created(DATES[0])
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    try:
        assert p.parse_created(DATES[0]) == expected == 1175541522
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()


@pytest.mark.parametrize("text", ["Mon, 2 Apr 2007 19:18:42", "not a date"])
def test_parse_created_rejects_a_date_without_a_zone(text: str) -> None:
    with pytest.raises(ValueError, match="not a date with a time zone"):
        p.parse_created(text)


@pytest.mark.parametrize("payload, message", [
    ({"labels": [], "versions": [{"version": "v1", "created": DATES[0]}]}, "no labels"),
    ({"labels": ["cs.LG"], "versions": [{"version": "v2", "created": DATES[0]}]}, "first version"),
])
def test_prepare_rejects_a_bad_payload(tmp_path: Path, payload: dict, message: str) -> None:
    good = {"labels": ["cs.LG"], "versions": [{"version": "v1", "created": DATES[0]}]}
    write_dataset(tmp_path, payloads=[good, payload, good])
    with pytest.raises(ValueError, match=message):
        p.prepare(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("count", [2, 4])
def test_prepare_rejects_another_number_of_payloads(tmp_path: Path, count: int) -> None:
    good = {"labels": ["cs.LG"], "versions": [{"version": "v1", "created": DATES[0]}]}
    write_dataset(tmp_path, payloads=[good] * count)
    with pytest.raises(ValueError, match="base vectors"):
        p.prepare(tmp_path, tmp_path / "out")


def test_prepare_does_not_overwrite(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        p.prepare(tmp_path, tmp_path / "out")
