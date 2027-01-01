"""Tests of prepare_sift10m.py on small synthetic u8bin files, with the row counts patched down."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))

import prepare_sift10m as p

SOURCE_ROWS, BASE_ROWS, QUERY_ROWS, DIM = 7, 5, 3, 4


def write_u8bin(path: Path, values: np.ndarray) -> None:
    path.write_bytes(struct.pack("<II", *values.shape) + values.astype(np.uint8).tobytes())


def read_bvecs(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, DIM + 4)
    assert (raw[:, :4].view("<i4") == DIM).all()
    return raw[:, 4:]


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    monkeypatch.setattr(p, "SOURCE_BASE_COUNT", SOURCE_ROWS)
    monkeypatch.setattr(p, "BASE_COUNT", BASE_ROWS)
    monkeypatch.setattr(p, "QUERY_COUNT", QUERY_ROWS)
    monkeypatch.setattr(p, "DIMENSION", DIM)
    monkeypatch.setattr(p, "CHUNK_ROWS", 2)  # several chunks, the last one partial
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (SOURCE_ROWS, DIM), dtype=np.uint8)
    query = rng.integers(0, 256, (QUERY_ROWS, DIM), dtype=np.uint8)
    source = tmp_path / "bigann"
    source.mkdir()
    write_u8bin(source / "base.1B.u8bin", base)
    write_u8bin(source / "query.public.10K.u8bin", query)
    return source, base, query


def test_writes_the_base_prefix_and_all_queries(small, tmp_path: Path) -> None:
    source, base, query = small
    out = tmp_path / "sift10m"
    p.main(["--source-dir", str(source), "--output-dir", str(out)])

    np.testing.assert_array_equal(read_bvecs(out / "sift10m_base.bvecs"), base[:BASE_ROWS])
    np.testing.assert_array_equal(read_bvecs(out / "sift10m_query.bvecs"), query)
    manifest = json.loads((out / "manifest.json").read_text())
    for item in manifest["outputs"]:
        assert item["sha256"] == hashlib.sha256((out / item["output"]).read_bytes()).hexdigest()
    assert manifest["outputs"][0]["source_payload_sha256"] == hashlib.sha256(base[:BASE_ROWS].tobytes()).hexdigest()
    sums = (out / "SHA256SUMS").read_text().splitlines()
    assert sums == [f"{item['sha256']}  {item['output']}" for item in manifest["outputs"]]
    assert [f.name for f in out.iterdir() if f.name.startswith(".")] == []


def test_refuses_to_overwrite(small, tmp_path: Path) -> None:
    source, _, _ = small
    out = tmp_path / "sift10m"
    out.mkdir()
    (out / "SHA256SUMS").write_text("keep\n")
    with pytest.raises(FileExistsError):
        p.main(["--source-dir", str(source), "--output-dir", str(out)])
    assert (out / "SHA256SUMS").read_text() == "keep\n"


def test_rejects_a_source_of_the_wrong_shape(small) -> None:
    source, base, _ = small
    write_u8bin(source / "base.1B.u8bin", base[:-1])
    with pytest.raises(ValueError, match="Unexpected u8bin shape"):
        p.main(["--source-dir", str(source), "--output-dir", str(source / "out")])


def test_accepts_a_prefix_of_the_base(small, tmp_path: Path) -> None:
    source, base, _ = small
    path = source / "base.1B.u8bin"
    path.write_bytes(path.read_bytes()[: 8 + BASE_ROWS * DIM])  # header of the full file, then BASE_ROWS rows
    out = tmp_path / "sift10m"
    p.main(["--source-dir", str(source), "--output-dir", str(out)])
    np.testing.assert_array_equal(read_bvecs(out / "sift10m_base.bvecs"), base[:BASE_ROWS])


def test_rejects_a_base_prefix_shorter_than_the_extract(small) -> None:
    source, _, _ = small
    path = source / "base.1B.u8bin"
    path.write_bytes(path.read_bytes()[: 8 + (BASE_ROWS - 1) * DIM])
    with pytest.raises(ValueError, match="Unexpected u8bin file size"):
        p.main(["--source-dir", str(source), "--output-dir", str(source / "out")])


def test_manifest_names_the_source_by_file_name(small, tmp_path: Path) -> None:
    source, _, _ = small
    out = tmp_path / "sift10m"
    p.main(["--source-dir", str(source), "--output-dir", str(out)])
    manifest = json.loads((out / "manifest.json").read_text())
    assert [item["source"] for item in manifest["outputs"]] == ["base.1B.u8bin", "query.public.10K.u8bin"]


def test_publishes_by_rename_without_hard_links(small, tmp_path: Path, monkeypatch) -> None:
    source, base, _ = small
    out = tmp_path / "sift10m"

    def no_link(*_args):
        raise OSError(errno.EPERM, "hard links not supported")

    monkeypatch.setattr(p.os, "link", no_link)
    p.main(["--source-dir", str(source), "--output-dir", str(out)])
    np.testing.assert_array_equal(read_bvecs(out / "sift10m_base.bvecs"), base[:BASE_ROWS])
    assert sorted(f.name for f in out.iterdir()) == ["SHA256SUMS", "manifest.json", "sift10m_base.bvecs",
                                                     "sift10m_query.bvecs"]


def test_a_failed_publish_leaves_no_output(small, tmp_path: Path, monkeypatch) -> None:
    source, _, _ = small
    out = tmp_path / "sift10m"
    real_link = os.link
    calls = []

    def link_twice(src, dst):
        calls.append(dst)
        if len(calls) > 2:
            raise OSError(errno.EIO, "disk failure")
        real_link(src, dst)

    monkeypatch.setattr(p.os, "link", link_twice)
    with pytest.raises(OSError, match="disk failure"):
        p.main(["--source-dir", str(source), "--output-dir", str(out)])
    assert list(out.iterdir()) == []
