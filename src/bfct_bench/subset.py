"""Subset: write a static problem that evaluates a sample of its queries.

Usage:

    python -m bfct_bench.subset --problem <dir> --out <dir> --queries <n> \
        [--seed <seed>] [--workloads <workload_id> ...]

The subset keeps the search operations of the chosen workloads and, at each of
their checkpoints, at most ``n`` of the evaluated queries: their rows go to
``queries.npy`` and the rows of ``gt.npy``, the ties, ``gt_boundary.npy`` and
``matches.npy`` are cut from the source problem, so no ground truth is
computed again. The attributes and IDs are those of the source, so the ``build`` operation (and its
``input_digest``) is unchanged and the subset shares index cache entries with
the source problem.

The sample of a checkpoint depends only on the seed and the checkpoint ID, so a
subset of one workload evaluates the same queries as a subset of all of them.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .generate import checkpoint_statistics, file_digests, save_npy, write_text
from .problem import FormatError, Problem, canonical_json, check, sha256_file


def sample_positions(seed: int, checkpoint_id: str, count: int, n: int) -> np.ndarray:
    """Ascending positions of at most ``n`` of ``count`` evaluated queries, drawn from the seed and the checkpoint."""

    if count <= n:
        return np.arange(count, dtype=np.int64)
    key = int.from_bytes(hashlib.sha256(checkpoint_id.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(key,)))
    return np.sort(rng.choice(count, size=n, replace=False)).astype(np.int64)


def _link_or_copy(src: Path, dst: Path) -> OSError | None:
    """Hard-link a read-only input file of the source problem, or copy it if that fails.

    Returns the error of the failed link when the file was copied, else None.
    The pipeline expects the cache and the work directory on one file system
    (docs/benchmark.md), where every input is linked; a copy duplicates the
    attribute files once per subset.
    """

    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return None
    except OSError as exc:
        shutil.copy2(src, dst)
        return exc


def _write_checkpoint(source: Problem, root: Path, checkpoint_id: str, positions: np.ndarray) -> None:
    """Write the sampled rows of one checkpoint's query, ground truth, tie, boundary and match files."""

    rows = source.query_rows(checkpoint_id)
    gt = source.ground_truth(checkpoint_id)
    offsets, ids = source.ground_truth_ties(checkpoint_id, gt)
    boundary = source.ground_truth_boundary(checkpoint_id, gt, offsets)
    matches = source.matches(checkpoint_id)
    counts = np.diff(offsets)[positions]
    new_offsets = np.zeros(positions.size + 1, dtype=np.int64)
    np.cumsum(counts, out=new_offsets[1:])
    new_ids = np.concatenate([ids[offsets[j]:offsets[j + 1]] for j in positions.tolist()]) \
        if positions.size else np.zeros(0, dtype=np.int64)
    out = root / f"checkpoints/{checkpoint_id}"
    save_npy(out / "queries.npy", rows[positions], "int64")
    save_npy(out / "gt.npy", gt[positions], "int64")
    save_npy(out / "gt_ties.offsets.npy", new_offsets, "int64")
    save_npy(out / "gt_ties.ids.npy", new_ids, "int64")
    # A source written before gt_boundary.npy existed (accepted only without
    # ties) keeps a subset without it.
    if (source.root / f"checkpoints/{checkpoint_id}/gt_boundary.npy").exists():
        save_npy(out / "gt_boundary.npy", boundary[positions], "int64")
    save_npy(out / "matches.npy", matches[positions], "int64")


def subset_record(source: Problem, n: int, seed: int, workloads: list[str],
                  shard: tuple[int, int] | None = None) -> dict[str, Any]:
    """The ``subset`` entry of the subset's manifest: what it was cut from and how."""

    record = {"source_manifest_sha256": source.manifest_sha256, "queries": n, "seed": seed, "workloads": workloads}
    if shard is not None:
        record["shard"] = list(shard)
    return record


def shard_positions(positions: np.ndarray, shard: tuple[int, int] | None) -> np.ndarray:
    """Block ``i`` of ``k`` contiguous, nearly equal blocks of ``positions`` (all of them without a shard).

    The blocks of ``i = 0, ..., k - 1`` concatenate back to ``positions``, so the
    results of the shards of a subset, in shard order, are those of the subset.
    """

    if shard is None:
        return positions
    i, k = shard
    return np.array_split(positions, k)[i]


def make_subset(problem_dir: Path, out_dir: Path, n: int, seed: int = 0,
                workloads: list[str] | None = None, log: Any = None,
                shard: tuple[int, int] | None = None) -> Path:
    """Write the subset ``out_dir`` of a static problem and return it.

    ``workloads`` are the workload IDs to keep (default: all, in manifest order).
    ``shard`` ``(i, k)`` keeps, at each checkpoint, only block ``i`` of ``k``
    contiguous blocks of the sampled queries (``shard_positions``); every
    checkpoint must then have at least ``k`` sampled queries, so that no block
    is empty.
    An existing ``out_dir`` made with the same source and arguments is reused;
    one made otherwise is an error. ``log`` receives a warning when input files
    had to be copied instead of hard-linked (default: standard error).
    """

    source = Problem(problem_dir)
    check(source.is_static, f"{problem_dir}: subsets are made of static problems only")
    check(n >= 1, "the number of queries must be at least 1")
    if workloads is None:
        workloads = [w["workload_id"] for w in source.manifest["workloads"]]
    unknown = sorted(set(workloads) - set(source.workloads))
    check(not unknown, f"{problem_dir}: unknown workloads {unknown}")
    check(len(set(workloads)) == len(workloads), "a workload is given twice")
    if shard is not None:
        check(0 <= shard[0] < shard[1], f"bad shard {shard}")
    record = subset_record(source, n, seed, workloads, shard)

    out_dir = Path(out_dir)
    if out_dir.exists():
        check((out_dir / "manifest.json").exists(), f"{out_dir}: exists and is not a subset; delete it")
        existing = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")).get("subset")
        check(existing == record, f"{out_dir}: exists and is not this subset; delete it")
        return out_dir

    source.verify_files()
    keep = set(workloads)
    ops = [op for op in source.ops if op["op"] == "build" or op["workload"] in keep]
    tmp = out_dir.with_name(f".{out_dir.name}.tmp-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        # Inputs of the build and the conditions are the source's own files.
        copied: dict[str, OSError] = {}
        for rel in source.manifest["files"]:
            if rel.startswith("attributes/") or rel == "id_to_row.npy" or \
                    (rel.startswith("workloads/") and rel.split("/")[1] in keep):
                error = _link_or_copy(source.root / rel, tmp / rel)
                if error is not None:
                    copied[rel] = error
        if copied:
            size = sum((tmp / rel).stat().st_size for rel in copied)
            # The link fails across file systems (EXDEV), but also for example
            # with EPERM (fs.protected_hardlinks) or EMLINK (the link limit),
            # where moving the directories does not help: name the reasons, and
            # suggest one file system only when that is the cause.
            reasons = "; ".join(sorted({exc.strerror or str(exc) for exc in copied.values()}))
            message = (f"subset: warning: {len(copied)} input files ({size / 2**20:.1f} MiB) of {problem_dir} "
                       f"were copied to {out_dir}, not hard-linked ({reasons})")
            if any(exc.errno == errno.EXDEV for exc in copied.values()):
                message += "; keep the cache and the work directory on one file system"
            if log is None:
                print(message, file=sys.stderr, flush=True)
            else:
                log(message)
        write_text(tmp / "ops.jsonl", "".join(canonical_json(op) + "\n" for op in ops))
        for op in ops[1:]:
            cp = op["checkpoint"]
            count = source.query_rows(cp).shape[0]
            positions = sample_positions(seed, cp, count, n)
            check(shard is None or positions.size >= shard[1],
                  f"checkpoint {cp}: {positions.size} queries cannot be split into {shard and shard[1]} shards")
            _write_checkpoint(source, tmp, cp, shard_positions(positions, shard))

        manifest = dict(source.manifest)
        manifest["workloads"] = [w for w in source.manifest["workloads"] if w["workload_id"] in keep]
        manifest["subset"] = record
        manifest["ground_truth"] = checkpoint_statistics(tmp)
        manifest["files"] = file_digests(tmp)
        write_text(tmp / "manifest.json", json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        os.replace(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--problem", type=Path, required=True, help="source problem (static)")
    parser.add_argument("--out", type=Path, required=True, help="subset problem directory to create")
    parser.add_argument("--queries", type=int, required=True, help="evaluated queries kept per checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workloads", nargs="+", default=None, help="workload IDs to keep (default: all)")
    args = parser.parse_args(argv)
    try:
        out = make_subset(args.problem, args.out, args.queries, args.seed, args.workloads)
    except FormatError as exc:
        print(f"subset: {exc}", file=sys.stderr)
        return 1
    print(f"subset: {out} (manifest {sha256_file(out / 'manifest.json')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
