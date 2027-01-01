"""Check the files of one prepared dataset against their SHA-256 and set them in ``paths.yaml``.

``datasets/prepare.sh`` runs this for each dataset it finds or converts. The
files are those of the layout of datasets/README.md under ``--data-dir``. The
script stops without touching ``paths.yaml`` when a file differs:

- from the SHA-256 of the file the paper's experiments used (``DATASETS``);
- for YouTube-RGB, whose base vectors and attributes depend on when they were
  fetched, from the SHA-256 recorded by its own manifest and attribute index
  (only its query file is the same in every build of the dataset).

The digests of the vector files are kept in the pipeline's SHA-256 cache
(``<cache>/sha256.json``), so an unchanged file is not read again by a second
run or by the first experiment.

Only the entry of the dataset is changed in ``paths.yaml``; the other lines and
their comments stay. An entry that already names the same files is left alone.

Usage (from the repository root):

    uv run python datasets/register_dataset.py sift1m --data-dir data --paths paths.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from bfct_bench.config import load_paths
from bfct_bench.problem import dataset_sha256, sha256_file


@dataclass(frozen=True)
class Dataset:
    """The files of one dataset, relative to the data directory."""

    paths: dict[str, str]  # role in paths.yaml (base, query, attributes) -> path
    sha256: dict[str, str]  # path -> digest of the paper's file
    manifest: str | None = None  # JSON file whose "files" hold the digests of the files next to it
    # The digests of the paper's files that another build of the dataset does not have.
    paper_only: dict[str, str] = field(default_factory=dict)
    # Directory that prepare.sh converts the dataset into, as a whole: it does not replace single files of it.
    converted: str | None = None


# The digests are also listed in datasets/README.md (tests/test_register_dataset.py compares them).
DATASETS = {
    "sift10k": Dataset(
        paths={"base": "siftsmall/siftsmall_base.fvecs", "query": "siftsmall/siftsmall_query.fvecs"},
        sha256={
            "siftsmall/siftsmall_base.fvecs": "1e90414a3254361aba48a0d58e461f7661fb135dabb3da985290e94de8f60fe0",
            "siftsmall/siftsmall_query.fvecs": "095af38bda2741be721447ba97e9286fa918ece946be92a9ae133276eddc1a10",
        },
    ),
    "sift1m": Dataset(
        paths={"base": "sift/sift_base.fvecs", "query": "sift/sift_query.fvecs"},
        sha256={
            "sift/sift_base.fvecs": "21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816",
            "sift/sift_query.fvecs": "f7fc9be140accdfd64116c2fa2365ecdb69b8f084970c6b0532db5ff79ac8fdc",
        },
    ),
    "sift10m": Dataset(
        converted="sift10m",
        paths={"base": "sift10m/sift10m_base.bvecs", "query": "sift10m/sift10m_query.bvecs"},
        sha256={
            "sift10m/sift10m_base.bvecs": "8b2ab2f6a65e5c21c067b7267059cb7a9dfa3212bdc6d0462872d1403497d3ef",
            "sift10m/sift10m_query.bvecs": "d3a86cad074451910b072155330c16fe142425daed2d398d79da4335059f663e",
        },
    ),
    "youtube_rgb1m": Dataset(
        converted="youtube_rgb1m",
        paths={"base": "youtube_rgb1m/youtube_rgb_base.npy", "query": "youtube_rgb1m/youtube_rgb_query.npy",
               "attributes": "youtube_rgb1m/attributes"},
        sha256={
            "youtube_rgb1m/youtube_rgb_query.npy": "6648d171adc1373501af7ad9975e597503e7977900736cadb379c870f65e0259",
        },
        manifest="youtube_rgb1m/youtube_rgb_manifest.json",
        paper_only={
            "youtube_rgb1m/youtube_rgb_base.npy": "daf2b86f60e72dd3943e018ccb5b9b509d86db00d71e05f89bc63964bbaa99b5",
        },
    ),
    "arxiv2m": Dataset(
        converted="arxiv/2m",
        paths={"base": "arxiv/vectors.npy", "query": "arxiv/2m/arxiv_query.npy", "attributes": "arxiv/2m/attributes"},
        sha256={
            "arxiv/vectors.npy": "08810e787851b00aebd2a295c57a1f20af517ebb9ab5bb8f22b1d3166d9b2308",
            "arxiv/2m/arxiv_query.npy": "d694bf323315f60af66951b393746c55507f83c1bac8ba4ce43849d6aa0eebaa",
            "arxiv/2m/attributes/category.offsets.npy":
                "d69f68f8ec3bf6aa1b29dc6b41ea8c120de2d183f785f8ad14e24879192b2fdf",
            "arxiv/2m/attributes/category.labels.npy":
                "b5429c69d79a900a840700365332fcace05b463746c1d97618397cdd77037f85",
            "arxiv/2m/attributes/archive.offsets.npy":
                "1852e22bb16829aeb6347437ff5d97fdab948e39b1fff77f56f1fd3c67baa3c3",
            "arxiv/2m/attributes/archive.labels.npy":
                "1efa8c857797c935bb853ee60b9d41d48054cd56ab18b6bdaf393e86cb6acce9",
            "arxiv/2m/attributes/submitted_at.npy":
                "644bb7dc63dde0939c37d2b3b896c0be1ce11c4f4105eda2ac1f1ac7d6f71cae",
        },
    ),
}


def expected_digests(dataset: Dataset, data_dir: Path) -> dict[Path, str]:
    """The files to check and the SHA-256 of each."""

    expected = {data_dir / path: digest for path, digest in dataset.sha256.items()}
    if dataset.manifest is not None:
        manifest = data_dir / dataset.manifest
        for name, digest in json.loads(manifest.read_text(encoding="utf-8"))["files"].items():
            expected.setdefault(manifest.parent / name, digest)
    if "attributes" in dataset.paths:
        attributes = data_dir / dataset.paths["attributes"]
        index = json.loads((attributes / "attributes.json").read_text(encoding="utf-8"))
        for entry in index["attributes"]:
            for name, digest in entry["files"].items():
                expected.setdefault(attributes / name, digest)
    return expected


def bad_files(dataset: Dataset, data_dir: Path, bad: dict[Path, str]) -> ValueError:
    """The error for the files ``bad`` (path -> what is wrong), with what to delete so that prepare.sh makes them again."""

    lines = [f"{path}: {what}" for path, what in bad.items()]
    converted = None if dataset.converted is None else data_dir / dataset.converted
    if converted is not None and any(path.is_relative_to(converted) for path in bad):
        lines.append(f"delete the whole directory {converted} and run datasets/prepare.sh again to convert it again")
    if any(converted is None or not path.is_relative_to(converted) for path in bad):
        lines.append("delete the wrong files" + ("" if converted is None else f" outside {converted}")
                     + " and download them again (datasets/README.md)")
    return ValueError("wrong or missing files:\n  " + "\n  ".join(lines))


def verify(dataset: Dataset, data_dir: Path, sha_cache: Path | None) -> list[str]:
    """Check every file of the dataset; raise ``ValueError`` naming those that differ. Return notes to print."""

    vectors = {data_dir / dataset.paths[role] for role in ("base", "query")}
    try:
        expected = expected_digests(dataset, data_dir)
    except FileNotFoundError as e:  # the manifest or the attribute index
        raise bad_files(dataset, data_dir, {Path(e.filename): "missing"}) from e
    wrong = {}
    for path, digest in expected.items():
        if not path.exists():
            wrong[path] = "missing"
            continue
        actual = dataset_sha256(path, sha_cache) if path in vectors else sha256_file(path)
        if actual != digest:
            wrong[path] = f"SHA-256 {actual}, expected {digest}"
    if wrong:
        raise bad_files(dataset, data_dir, wrong)
    return [f"{data_dir / path} is not the file of the paper's experiments: the results will differ "
            "(datasets/README.md)"
            for path, digest in dataset.paper_only.items() if dataset_sha256(data_dir / path, sha_cache) != digest]


def set_entry(text: str, name: str, files: dict[str, str]) -> str:
    """``text`` (a paths.yaml) with the entry ``name`` of its ``datasets`` replaced by ``files``, or added.

    Raise ``ValueError`` when the text is laid out so that this cannot be done
    without changing anything else (for example ``datasets`` in flow style).
    """

    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if re.match(r"datasets:\s*(#.*)?$", line)), None)
    result = None
    if start is not None:
        # The block ends at the next key, that is, the next line that starts with neither a space nor "#".
        end = next((i for i in range(start + 1, len(lines)) if re.match(r"[^\s#]", lines[i])), len(lines))
        indents = [len(m[1]) for line in lines[start + 1:end] if (m := re.match(r"( +)[^\s#]", line))]
        indent = " " * (indents[0] if indents else 2)
        entry = [f"{indent}{name}:"]
        for role, path in files.items():
            # A JSON string is a valid YAML string, whatever the path holds.
            value = path if re.fullmatch(r"/[\w./+-]*", path) else json.dumps(path, ensure_ascii=False)
            entry.append(f"{indent}  {role}: {value}")
        first = next((i for i in range(start + 1, end)
                      if re.match(rf"{indent}(['\"]?){re.escape(name)}\1:(\s|$)", lines[i])), None)
        if first is None:
            # After the last entry, before the blank lines and comments that end the block.
            first = last = max((i for i in range(start, end) if re.match(r"\s*[^\s#]", lines[i])), default=start) + 1
        else:
            last = first + 1
            for i in range(first + 1, end):
                if re.match(rf"{indent}\s+[^\s#]", lines[i]):
                    last = i + 1
                elif re.match(rf"{indent}[^\s#]", lines[i]):
                    break
        result = "\n".join([*lines[:first], *entry, *lines[last:]]) + "\n"
    # Compare the parsed files, so that a layout not foreseen above is refused rather than damaged.
    wanted = yaml.safe_load(text)
    wanted["datasets"] = {**(wanted["datasets"] or {}), name: files}
    if result is None or yaml.safe_load(result) != wanted:
        raise ValueError(f"cannot edit the datasets block; set {name} by hand: {json.dumps(files)}")
    return result


def register(name: str, data_dir: Path, paths_file: Path) -> str:
    """Check the dataset ``name`` under ``data_dir`` and set it in ``paths_file``; return what was done."""

    dataset = DATASETS[name]
    data_dir = data_dir.resolve()
    paths = load_paths(paths_file)
    for note in verify(dataset, data_dir, paths.sha_cache):
        print(f"note: {note}")
    files = {role: data_dir / path for role, path in dataset.paths.items()}
    current = paths.datasets.get(name)
    if current == {role: path.resolve() for role, path in files.items()}:
        return "verified; already set in paths.yaml"
    text = set_entry(paths.file.read_text(encoding="utf-8"), name, {role: str(path) for role, path in files.items()})
    tmp = paths.file.with_name(f".{paths.file.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, paths.file)
    was = "" if current is None else f" (was {current['base'].parent})"
    return f"verified; set in {paths_file}{was}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", choices=DATASETS, help="dataset.name of the experiments")
    parser.add_argument("--data-dir", type=Path, required=True, help="directory that holds every dataset")
    parser.add_argument("--paths", type=Path, required=True, help="paths.yaml to set the files in")
    args = parser.parse_args(argv)
    try:
        print(f"{args.dataset}: {register(args.dataset, args.data_dir, args.paths)}")
    except (OSError, KeyError, ValueError, yaml.YAMLError) as e:
        print(f"error: {args.dataset}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
