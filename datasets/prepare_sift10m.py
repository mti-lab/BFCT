"""Write SIFT10M: the first 10M base vectors of BIGANN (SIFT1B) and its public queries, as bvecs.

The input is the BIGANN files of the Big ANN Benchmarks in u8bin format,
``base.1B.u8bin`` and ``query.public.10K.u8bin`` (an 8-byte header of two
little-endian uint32, the row count and the dimension, then the uint8 values
row by row). The base file may be only its first ``8 + 10**7 * 128`` bytes, as
a ranged download writes them. The base is the first 10,000,000 rows in their original order, as
``xb[:10**7]`` of the upstream ``prepare_bigann.py`` (``UPSTREAM_URL``); the
query is all 10,000 public queries, shared by BIGANN 10M and 1B. Values are
copied unchanged. Every written vector and dimension header is compared with
the input before the files are moved into the output directory, which must not
already hold any of them.

The script writes ``sift10m_base.bvecs``, ``sift10m_query.bvecs``,
``manifest.json`` (input, rows, SHA-256 of the input payload and of each output)
and ``SHA256SUMS``. It writes no ground truth: the BIGANN 1B ground truth is not
valid for the 10M prefix, and the pipeline computes its own.

Usage (from the repository root; see datasets/README.md):

    uv run python datasets/prepare_sift10m.py --source-dir data/bigann --output-dir data/sift10m
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

SOURCE_BASE_COUNT = 1_000_000_000
BASE_COUNT = 10_000_000
QUERY_COUNT = 10_000
DIMENSION = 128
CHUNK_ROWS = 100_000
UPSTREAM_COMMIT = "89a3abaafa63dda46b94b308bdf039e699841b3b"
UPSTREAM_URL = (
    "https://github.com/harsha-simhadri/big-ann-benchmarks/blob/"
    f"{UPSTREAM_COMMIT}/dataset_preparation/prepare_bigann.py"
)


def _validate_source(path: Path, expected_rows: int, needed_rows: int) -> None:
    """Check the u8bin header, and that the file holds at least the first ``needed_rows`` rows.

    The base may be a prefix of ``base.1B.u8bin`` (a ranged download keeps the
    header of the full file), so only the rows that are read must be present.
    """
    with path.open("rb") as stream:
        header = stream.read(8)
    if len(header) != 8:
        raise ValueError(f"Truncated u8bin header: {path}")
    rows, dim = struct.unpack("<II", header)
    if (rows, dim) != (expected_rows, DIMENSION):
        raise ValueError(f"Unexpected u8bin shape {(rows, dim)}: {path}")
    size = path.stat().st_size
    if size > 8 + rows * dim or size < 8 + needed_rows * dim:
        raise ValueError(f"Unexpected u8bin file size {size}: {path}")


def _convert_and_verify(source: Path, output: Path, rows: int) -> dict:
    """Write bounded chunks, then independently compare every output row."""
    header = np.frombuffer(struct.pack("<i", DIMENSION), dtype=np.uint8)
    payload_hash = hashlib.sha256()
    with source.open("rb") as src, output.open("xb") as dst:
        src.seek(8)
        for start in range(0, rows, CHUNK_ROWS):
            count = min(CHUNK_ROWS, rows - start)
            payload = np.fromfile(src, dtype=np.uint8, count=count * DIMENSION)
            if payload.size != count * DIMENSION:
                raise ValueError(f"Truncated u8bin payload: {source}")
            payload_hash.update(payload)
            records = np.empty((count, DIMENSION + 4), dtype=np.uint8)
            records[:, :4] = header
            records[:, 4:] = payload.reshape(count, DIMENSION)
            records.tofile(dst)

    expected_size = rows * (DIMENSION + 4)
    if output.stat().st_size != expected_size:
        raise ValueError(f"Unexpected bvecs file size: {output}")
    output_hash = hashlib.sha256()
    with source.open("rb") as src, output.open("rb") as dst:
        src.seek(8)
        for start in range(0, rows, CHUNK_ROWS):
            count = min(CHUNK_ROWS, rows - start)
            raw = dst.read(count * (DIMENSION + 4))
            payload = np.fromfile(src, dtype=np.uint8, count=count * DIMENSION)
            # The source can change between the two passes (a download still running).
            if len(raw) != count * (DIMENSION + 4) or payload.size != count * DIMENSION:
                raise ValueError(f"Short read while verifying chunk {start}: {source} or {output}")
            records = np.frombuffer(raw, dtype=np.uint8).reshape(count, DIMENSION + 4)
            if not np.all(records[:, :4] == header):
                raise ValueError(f"Invalid bvecs dimension header at chunk {start}")
            if not np.array_equal(records[:, 4:], payload.reshape(count, DIMENSION)):
                raise ValueError(f"Vector mismatch at chunk {start}: {output}")
            output_hash.update(raw)
    print(f"{output.name}: all {rows:,} vectors and dimension headers verified", flush=True)
    return {
        # The file name only: the manifest must not depend on where the input lies.
        "source": source.name,
        "source_size_bytes": source.stat().st_size,
        "source_payload_offset_bytes": 8,
        "source_payload_rows": [0, rows],
        "source_payload_sha256": payload_hash.hexdigest(),
        "output": output.name,
        "rows": rows,
        "dimension": DIMENSION,
        "size_bytes": expected_size,
        "sha256": output_hash.hexdigest(),
        "verification": "Every vector and every dimension header compared with source",
    }


def _publish(work_dir: Path, output_dir: Path, names: list[str]) -> None:
    """Move the verified files into ``output_dir``: all of them or, on a failure, none.

    A hard link refuses to overwrite a file that appeared since the start; a
    file system without hard links takes a rename after the same check. A
    failure removes the files this call already published.
    """
    published: list[Path] = []
    try:
        for name in names:
            target = output_dir / name
            try:
                os.link(work_dir / name, target)
            except OSError as error:
                if error.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV):
                    raise
                if os.path.lexists(target):
                    raise FileExistsError(f"Refusing to overwrite: {target}") from error
                os.rename(work_dir / name, target)
            published.append(target)
    except BaseException:
        for target in published:
            target.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", type=Path, required=True,
                        help="directory with base.1B.u8bin and query.public.10K.u8bin")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="directory to write the bvecs files into (created if missing)")
    args = parser.parse_args(argv)
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    base = source_dir / "base.1B.u8bin"
    query = source_dir / "query.public.10K.u8bin"
    _validate_source(base, SOURCE_BASE_COUNT, BASE_COUNT)
    _validate_source(query, QUERY_COUNT, QUERY_COUNT)
    names = ["sift10m_base.bvecs", "sift10m_query.bvecs", "manifest.json", "SHA256SUMS"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        if os.path.lexists(output_dir / name):
            raise FileExistsError(f"Refusing to overwrite: {output_dir / name}")

    # Publish only after both files pass verification (_publish).
    with tempfile.TemporaryDirectory(prefix=".sift10m-", dir=output_dir) as work:
        work_dir = Path(work)
        print("Converting BIGANN base prefix and unchanged public queries...", flush=True)
        outputs = [
            _convert_and_verify(base, work_dir / names[0], BASE_COUNT),
            _convert_and_verify(query, work_dir / names[1], QUERY_COUNT),
        ]
        manifest = {
            "dataset": "SIFT10M (BIGANN 10M)",
            "metric": "l2",
            "dtype": "uint8",
            "format": "bvecs: little-endian int32 dimension per row, then uint8 values",
            "selection": "First 10,000,000 base vectors in original order; all public queries",
            "upstream_conversion_code": UPSTREAM_URL,
            "generator": "datasets/prepare_sift10m.py",
            "outputs": outputs,
        }
        (work_dir / names[2]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (work_dir / names[3]).write_text(
            "".join(f"{item['sha256']}  {item['output']}\n" for item in outputs),
            encoding="utf-8",
        )
        _publish(work_dir, output_dir, names)
    print(f"SIFT10M saved to {output_dir}")


if __name__ == "__main__":
    main()
