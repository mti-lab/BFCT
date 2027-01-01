"""Write the query file and the attribute directory of the arXiv dataset.

The input is the extracted archive of Qdrant's filtered-search benchmark
(``arxiv.tar.gz``): ``vectors.npy``, ``payloads.jsonl`` and ``tests.jsonl``. The
base is ``vectors.npy`` as it is, so it is not copied. The script writes:

- ``arxiv_query.npy``: the ``query`` of every line of ``tests.jsonl``, in file
  order and with its duplicates. The base is not changed, so a query that is also
  a base row stays in the base (in the distributed files, every query is one; the
  script does not check this). The distributed conditions and ground truth are
  not used.
- ``attributes/``: the attribute directory, by base row (= ID):
  - ``category``: a label attribute, the arXiv categories of the paper
    (``labels`` of the payload, cross-lists included; 176 kinds).
  - ``archive``: a label attribute, the part of each category before the first
    ``.`` (``cs.LG`` is ``cs``; 38 kinds).
  - ``submitted_at``: a numeric attribute (int32), the time of the first version
    (``versions[0].created``) in Unix seconds.
  Labels are numbered by count descending, ties by name; ``<name>_labels.json``
  maps each label to its name and count.
- ``arxiv_manifest.json``: the source, the SHA-256 of the input and output files,
  and the counts of queries.

Usage (from the repository root; see datasets/README.md):

    uv run python datasets/prepare_arxiv.py --dataset data/arxiv --out data/arxiv/2m
"""

from __future__ import annotations

import argparse
import email.utils
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ARCHIVE_URL = "https://storage.googleapis.com/ann-filtered-benchmark/datasets/arxiv.tar.gz"

BASE_VECTORS = "vectors.npy"
PAYLOADS = "payloads.jsonl"
TESTS = "tests.jsonl"
QUERY_OUT = "arxiv_query.npy"
MANIFEST_OUT = "arxiv_manifest.json"
ATTRIBUTES_DIR = "attributes"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_created(text: str) -> int:
    """Unix seconds of an RFC 2822 date, which must state its time zone.

    A date without a zone is rejected: its time would be ambiguous, and the
    ``timestamp()`` of a naive datetime would take the time zone of the machine.
    """

    try:
        parsed = email.utils.parsedate_to_datetime(text)
    except ValueError:
        raise ValueError(f"not a date with a time zone: {text!r}") from None
    if parsed.tzinfo is None:
        raise ValueError(f"not a date with a time zone: {text!r}")
    return int(parsed.timestamp())


def archive_of(category: str) -> str:
    """The archive of a category: ``cs.LG`` is ``cs``, ``hep-ph`` is ``hep-ph``."""

    return category.split(".", 1)[0]


def read_payloads(path: Path, n: int) -> tuple[list[list[str]], np.ndarray]:
    """The categories and the first-version time of every base row."""

    categories: list[list[str]] = []
    submitted = np.zeros(n, dtype=np.int64)
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line_no > n:
                raise ValueError(f"{path} has more lines than the {n} base vectors")
            payload = json.loads(line)
            labels = payload["labels"]
            if not labels:
                raise ValueError(f"{path}:{line_no}: no labels")
            first = payload["versions"][0]
            if first["version"] != "v1":
                raise ValueError(f"{path}:{line_no}: the first version is {first['version']!r}, not 'v1'")
            categories.append(labels)
            submitted[line_no - 1] = parse_created(first["created"])
    if len(categories) != n:
        raise ValueError(f"{path} has {len(categories)} lines, not the {n} base vectors")
    if submitted.min() < 0 or submitted.max() >= 2**31:
        raise ValueError("the first-version time does not fit in int32")
    return categories, submitted


def read_queries(path: Path, dim: int) -> np.ndarray:
    """The ``query`` of every line of ``tests.jsonl``, as ``float32``."""

    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = np.asarray(json.loads(line)["query"], dtype=np.float32)
            if row.shape != (dim,) or not np.isfinite(row).all():
                raise ValueError(f"{path}:{line_no}: the query is not {dim} finite values")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no queries")
    return np.stack(rows)


def write_labels(directory: Path, name: str, rows: list[list[str]]) -> tuple[int, dict[str, str]]:
    """Write one label attribute; return its cardinality and the digests of its files."""

    counts = Counter(label for row in rows for label in set(row))
    names = sorted(counts, key=lambda s: (-counts[s], s))
    number = {s: i for i, s in enumerate(names)}

    # A label attribute holds, by ID, ascending and unique labels
    # (bfct-bench src/bfct_bench/attributes.py).
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    values: list[int] = []
    for i, row in enumerate(rows):
        values.extend(sorted({number[label] for label in row}))
        offsets[i + 1] = len(values)
    files = [f"{name}.offsets.npy", f"{name}.labels.npy", f"{name}_labels.json"]
    np.save(directory / files[0], offsets)
    np.save(directory / files[1], np.asarray(values, dtype=np.int32))
    (directory / files[2]).write_text(json.dumps(
        [{"label": number[s], "name": s, "count": counts[s]} for s in names], indent=1) + "\n", encoding="utf-8")
    return len(names), {f: sha256_file(directory / f) for f in files}


def write_outputs(tmp: Path, dataset: Path, base: np.ndarray, queries: np.ndarray,
                  categories: list[list[str]], submitted: np.ndarray) -> None:
    """Write the query file, the attribute directory and the manifest into ``tmp``."""

    inputs = {f: sha256_file(dataset / f) for f in (BASE_VECTORS, PAYLOADS, TESTS)}
    np.save(tmp / QUERY_OUT, queries)

    attributes = tmp / ATTRIBUTES_DIR
    attributes.mkdir()
    cardinality, category_files = write_labels(attributes, "category", categories)
    archive_rows = [[archive_of(c) for c in row] for row in categories]
    archive_cardinality, archive_files = write_labels(attributes, "archive", archive_rows)
    np.save(attributes / "submitted_at.npy", submitted.astype(np.int32))
    index = {
        "dataset": "arxiv",
        "count": int(base.shape[0]),
        "source": {"url": ARCHIVE_URL, "files": inputs, "script": "datasets/prepare_arxiv.py"},
        "attributes": [
            {"name": "category", "kind": "label", "cardinality": cardinality,
             "rule": "labels of the payload, cross-lists included; numbered by count descending, then name",
             "mapping": "category_labels.json", "files": category_files},
            {"name": "archive", "kind": "label", "cardinality": archive_cardinality,
             "rule": "each category up to its first '.'; numbered by count descending, then name",
             "mapping": "archive_labels.json", "files": archive_files},
            {"name": "submitted_at", "kind": "numeric", "dtype": "int32",
             "rule": "versions[0].created of the payload, Unix seconds",
             "files": {"submitted_at.npy": sha256_file(attributes / "submitted_at.npy")}},
        ],
    }
    (attributes / "attributes.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "dataset": "arxiv",
        "source": {"url": ARCHIVE_URL, "files": inputs},
        "base": {"file": BASE_VECTORS, "shape": list(base.shape), "dtype": str(base.dtype)},
        "query": {
            "file": QUERY_OUT,
            "sha256": sha256_file(tmp / QUERY_OUT),
            "shape": list(queries.shape),
            "rule": f"query of every line of {TESTS}, in file order; the base keeps these rows",
            "distinct": int(np.unique(queries, axis=0).shape[0]),
        },
        "attributes_index_sha256": sha256_file(attributes / "attributes.json"),
    }
    (tmp / MANIFEST_OUT).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def prepare(dataset: Path, out: Path) -> Path:
    if out.exists():
        raise FileExistsError(f"output directory already exists: {out}")
    base = np.load(dataset / BASE_VECTORS, mmap_mode="r")
    if base.ndim != 2 or base.dtype != np.float32:
        raise ValueError(f"{BASE_VECTORS} is not a float32 matrix: {base.dtype}, shape {base.shape}")
    categories, submitted = read_payloads(dataset / PAYLOADS, base.shape[0])
    queries = read_queries(dataset / TESTS, base.shape[1])

    tmp = out.with_name(f".{out.name}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        write_outputs(tmp, dataset, base, queries, categories, submitted)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    tmp.rename(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, required=True, help="directory of the extracted archive")
    parser.add_argument("--out", type=Path, required=True, help="output directory to create")
    args = parser.parse_args(argv)
    print(prepare(args.dataset, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
