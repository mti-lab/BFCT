"""Tests of datasets/register_dataset.py and datasets/prepare.sh on small fake datasets."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"
sys.path.insert(0, str(DATASETS_DIR))

import register_dataset as r

PATHS_YAML = """\
# A comment.
cache: cache
work: work
runners: build
datasets:
  # The small one.
  sift10k:
    base: /old/base.fvecs
    query: /old/query.fvecs

  # Mine.
  other: {base: a.npy, query: b.npy}

# The end.
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256(data)


@pytest.fixture
def paths(tmp_path: Path) -> Path:
    file = tmp_path / "paths.yaml"
    file.write_text(PATHS_YAML, encoding="utf-8")
    return file


@pytest.fixture
def sift10k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "data"
    files = r.DATASETS["sift10k"].paths
    digests = {path: write(data / path, role.encode()) for role, path in files.items()}
    monkeypatch.setitem(r.DATASETS, "sift10k", r.Dataset(paths=files, sha256=digests))
    return data


def test_the_readme_lists_every_digest() -> None:
    readme = (DATASETS_DIR / "README.md").read_text(encoding="utf-8")
    for name, dataset in r.DATASETS.items():
        for path, digest in {**dataset.sha256, **dataset.paper_only}.items():
            assert digest in readme, (name, path)


def test_the_example_paths_use_the_same_layout() -> None:
    example = yaml.safe_load((DATASETS_DIR.parent / "paths.example.yaml").read_text(encoding="utf-8"))
    assert example["datasets"] == {name: {role: f"data/{path}" for role, path in d.paths.items()}
                                   for name, d in r.DATASETS.items()}


def test_sets_a_verified_dataset_and_keeps_the_rest(paths: Path, sift10k: Path, capsys) -> None:
    args = ["sift10k", "--data-dir", str(sift10k), "--paths", str(paths)]
    assert r.main(args) == 0
    text = paths.read_text(encoding="utf-8")
    assert text == PATHS_YAML.replace("/old/base.fvecs", str(sift10k / "siftsmall/siftsmall_base.fvecs")).replace(
        "/old/query.fvecs", str(sift10k / "siftsmall/siftsmall_query.fvecs"))
    # Again: nothing to change, and the file is not written.
    stamp = paths.stat().st_mtime_ns
    assert r.main(args) == 0
    assert "already set" in capsys.readouterr().out
    assert paths.stat().st_mtime_ns == stamp


def test_refuses_a_wrong_or_missing_file(paths: Path, sift10k: Path, capsys) -> None:
    args = ["sift10k", "--data-dir", str(sift10k), "--paths", str(paths)]
    base = sift10k / "siftsmall/siftsmall_base.fvecs"
    base.write_bytes(b"truncated")
    assert r.main(args) == 1
    assert f"{base}: SHA-256" in capsys.readouterr().err
    base.unlink()
    assert r.main(args) == 1
    assert f"{base}: missing" in capsys.readouterr().err
    assert paths.read_text(encoding="utf-8") == PATHS_YAML


def test_says_what_to_delete_of_a_converted_dataset(tmp_path: Path, paths: Path, monkeypatch, capsys) -> None:
    """prepare.sh converts a directory as a whole, so a wrong file in it means deleting the directory."""

    data = tmp_path / "data"
    files = r.DATASETS["arxiv2m"].paths
    base, query, index = (data / files["base"], data / files["query"], data / files["attributes"] / "attributes.json")
    digests = {files["base"]: write(base, b"base"), files["query"]: write(query, b"query")}
    write(index, b'{"attributes": []}')
    monkeypatch.setitem(r.DATASETS, "arxiv2m", dataclasses.replace(r.DATASETS["arxiv2m"], sha256=digests))
    args = ["arxiv2m", "--data-dir", str(data), "--paths", str(paths)]
    assert r.main(args) == 0
    advice = f"delete the whole directory {data / 'arxiv/2m'} "

    query.write_bytes(b"changed")
    assert r.main(args) == 1
    err = capsys.readouterr().err
    assert f"{query}: SHA-256" in err and advice in err and "download" not in err
    for missing in (query, index):
        missing.unlink()
        assert r.main(args) == 1
        err = capsys.readouterr().err
        assert f"{missing}: missing" in err and advice in err
    # The base is a downloaded file, outside the converted directory.
    write(query, b"query")
    write(index, b'{"attributes": []}')
    base.write_bytes(b"changed")
    assert r.main(args) == 1
    err = capsys.readouterr().err
    assert "download them again" in err and advice not in err


def test_the_converted_directories_are_those_of_prepare_sh() -> None:
    script = (DATASETS_DIR / "prepare.sh").read_text(encoding="utf-8")
    for dataset in r.DATASETS.values():
        if dataset.converted is not None:
            assert f'"${{DATA_DIR}}/{dataset.converted}"' in script


def test_checks_the_manifest_and_the_attributes(tmp_path: Path, paths: Path, monkeypatch, capsys) -> None:
    """A dataset without fixed digests (YouTube-RGB) is checked against its own manifest and attribute index."""

    data = tmp_path / "data"
    base = write(data / "d/base.npy", b"base")
    query = write(data / "d/query.npy", b"query")
    label = write(data / "d/attributes/label.npy", b"label")
    write(data / "d/manifest.json", json.dumps({"files": {"base.npy": base, "query.npy": query}}).encode())
    write(data / "d/attributes/attributes.json",
          json.dumps({"attributes": [{"name": "label", "files": {"label.npy": label}}]}).encode())
    files = {"base": "d/base.npy", "query": "d/query.npy", "attributes": "d/attributes"}
    monkeypatch.setitem(r.DATASETS, "youtube_rgb1m", r.Dataset(
        paths=files, sha256={"d/query.npy": query}, manifest="d/manifest.json", paper_only={"d/base.npy": "0" * 64}))
    args = ["youtube_rgb1m", "--data-dir", str(data), "--paths", str(paths)]
    assert r.main(args) == 0
    assert "not the file of the paper" in capsys.readouterr().out
    entry = yaml.safe_load(paths.read_text(encoding="utf-8"))["datasets"]["youtube_rgb1m"]
    assert entry == {role: str(data / path) for role, path in files.items()}

    for file in ("d/base.npy", "d/attributes/label.npy"):
        good = (data / file).read_bytes()
        (data / file).write_bytes(b"changed")
        assert r.main(args) == 1
        assert file in capsys.readouterr().err
        (data / file).write_bytes(good)


@pytest.mark.parametrize("text", [
    "datasets:\n  a: {base: x, query: y}\nwork: w\n",
    "work: w\ndatasets:\n    a:\n        base: x\n        query: y\n",
    "datasets:\n  a:\n    base: x\n    # note\n    query: y\n  b: {base: p, query: q}\n",
    "datasets:   # none yet\nwork: w\n",
])
def test_set_entry_changes_one_entry_only(text: str) -> None:
    files = {"base": "/d/with space: #1", "query": "/d/q.npy"}
    for name in ("a", "new"):
        before, after = yaml.safe_load(text), yaml.safe_load(r.set_entry(text, name, files))
        assert after.pop("datasets") == {**(before.pop("datasets") or {}), name: files}
        assert after == before


def test_set_entry_refuses_a_flow_style_block() -> None:
    with pytest.raises(ValueError, match="by hand"):
        r.set_entry("datasets: {a: {base: x, query: y}}\n", "a", {"base": "/b", "query": "/q"})


# ---------------------------------------------------------------- prepare.sh


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A copy of prepare.sh whose Python scripts only record their calls (and create their outputs)."""

    root = tmp_path / "bench"
    (root / "datasets").mkdir(parents=True)
    shutil.copy(DATASETS_DIR / "prepare.sh", root / "datasets")
    stub = """import os, sys
from pathlib import Path
name = Path(sys.argv[0]).stem
args = sys.argv[1:]
with open(os.environ["EVENTS"], "a") as f:
    f.write(" ".join([name, args[0] if name == "register_dataset" else ""]).strip() + "\\n")
if name in os.environ.get("FAIL", "").split():
    sys.exit(1)
for flag in ("--out", "--output-dir"):
    if flag in args:
        out = Path(args[args.index(flag) + 1])
        out.mkdir()
        if name == "prepare_sift10m":
            for file in ("sift10m_base.bvecs", "sift10m_query.bvecs"):
                (out / file).touch()
"""
    for name in ("prepare_sift10m", "prepare_youtube_rgb", "prepare_arxiv", "register_dataset"):
        (root / "datasets" / f"{name}.py").write_text(stub, encoding="utf-8")
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    (root / "paths.yaml").touch()
    return root


def prepare(project: Path, data: Path | None, *args: str, fail: str = "") -> tuple[subprocess.CompletedProcess, list[str]]:
    events = project / "events"
    events.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("PATHS", "DATA_DIR")}
    if data is not None:
        env["DATA_DIR"] = str(data)
    result = subprocess.run([project / "datasets/prepare.sh", *args], check=False, capture_output=True, text=True,
                            env={**env, "EVENTS": str(events), "FAIL": fail})
    return result, events.read_text().splitlines() if events.exists() else []


def test_prepare_converts_once_and_skips_what_is_missing(project: Path, tmp_path: Path) -> None:
    data = tmp_path / "data"
    for file in ("siftsmall/siftsmall_base.fvecs", "siftsmall/siftsmall_query.fvecs", "bigann/base.1B.u8bin",
                 "bigann/query.public.10K.u8bin", "arxiv/vectors.npy", "arxiv/payloads.jsonl", "arxiv/tests.jsonl"):
        write(data / file, b"")
    result, events = prepare(project, data)
    assert result.returncode == 0, result.stderr
    assert events == ["register_dataset sift10k", "prepare_sift10m", "register_dataset sift10m",
                      "prepare_arxiv", "register_dataset arxiv2m"]
    assert "Ready: sift10k sift10m arxiv2m" in result.stdout
    assert "sift1m youtube_rgb1m" in result.stdout
    # Again: the converted datasets are only checked.
    result, events = prepare(project, data)
    assert result.returncode == 0
    assert events == [f"register_dataset {name}" for name in ("sift10k", "sift10m", "arxiv2m")]
    # A dataset that is named must be there.
    result, _ = prepare(project, data, "sift1m", "sift10k")
    assert result.returncode == 1


def test_prepare_builds_youtube_rgb_from_the_fetched_files(project: Path, tmp_path: Path) -> None:
    data = tmp_path / "data"
    write(data / "siftsmall/siftsmall_base.fvecs", b"")
    write(data / "siftsmall/siftsmall_query.fvecs", b"")
    # A fetch in progress is not a failure: its caches exist, its marker does not.
    write(data / "youtube_rgb/work/cache/videos.jsonl", b"")
    result, events = prepare(project, data)
    assert result.returncode == 0, result.stderr
    assert events == ["register_dataset sift10k"]
    assert "the fetch step has not finished" in result.stdout
    assert prepare(project, data, "youtube_rgb1m")[0].returncode == 1

    write(data / "youtube_rgb/work/fetched.json", b"{}")
    result, events = prepare(project, data, "youtube_rgb1m")
    assert result.returncode == 0, result.stderr
    assert events == ["prepare_youtube_rgb", "register_dataset youtube_rgb1m"]


def test_prepare_goes_on_after_a_failure(project: Path, tmp_path: Path) -> None:
    data = tmp_path / "data"
    for file in ("bigann/base.1B.u8bin", "bigann/query.public.10K.u8bin", "sift/sift_base.fvecs",
                 "sift/sift_query.fvecs", "arxiv/vectors.npy", "arxiv/2m/arxiv_query.npy"):
        write(data / file, b"")
    result, events = prepare(project, data, fail="prepare_sift10m")
    assert result.returncode == 1
    assert events == ["register_dataset sift1m", "prepare_sift10m", "register_dataset arxiv2m"]
    assert "Failed (see the errors above): sift10m" in result.stderr


def test_prepare_reads_data_of_the_project_by_default(project: Path) -> None:
    for file in ("siftsmall/siftsmall_base.fvecs", "siftsmall/siftsmall_query.fvecs"):
        write(project / "data" / file, b"")
    result, events = prepare(project, None)
    assert result.returncode == 0, result.stderr
    assert events == ["register_dataset sift10k"]


def test_prepare_fails_when_nothing_is_downloaded(project: Path, tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    result, events = prepare(project, tmp_path / "data")
    assert result.returncode == 1 and events == []
