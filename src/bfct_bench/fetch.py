"""Fetch the upstream sources of a method and apply this project's patches.

Usage:

    python -m bfct_bench.fetch <method> [<method> ...] [--dest <dir>] [--force]
    python -m bfct_bench.fetch --all [--dest <dir>] [--force]
    python -m bfct_bench.fetch --list

This project does not ship the sources of the methods it compares against.
Each method has a directory ``methods/<method>/`` with ``upstream.json`` (the
upstream repository, the pinned commit and the git tree hashes of the sources
before and after patching) and the patches it applies, in order.

The sources are cloned into ``<dest>/<method>``. ``<dest>`` is ``--dest``, else
the ``BFCT_BENCH_THIRD_PARTY`` environment variable, else ``third_party/`` in
this project (ignored by git). The script:

1. clones the pinned commit (shallow, by its SHA) unless the clone exists; an
   existing ``<dest>/<method>`` must be the top of its own git repository;
2. checks that the checkout is that commit and that its tree is ``tree``;
3. applies the patches unless they are already applied;
4. checks that the patched tree is ``patched_tree``.

The tree hashes depend only on the file contents, so step 4 proves that the
sources a runner is built from are exactly the ones the patches describe. A
clone whose files differ from both trees (local edits) is an error; ``--force``
resets it to the pinned commit before patching. Files ignored by the upstream
``.gitignore`` (build directories) are left alone.

A patch is a description followed by either a git diff, applied with ``git
apply``, or line edits. The patches of an upstream without a license are line
edits, which hold no removed or context line of the upstream code::

    edit <path of an existing file>
    @@ -<line>,<count> +<line>,<count> @@
    +<added line>
    ...

The ``@@`` lines are those of a diff without context (``git diff -U0``): the
range of the lines to remove, then the range that the added lines take. Each
patch counts lines in the file as the patches before it leave it. Line edits
cannot create or delete a file, name a file outside the clone or in its
``.git``, or change a last line without a newline. To write one, edit the
patched clone, with the state before the edit staged, and put a description in
front of the output of::

    git diff -U0 | sed -n -e 's|^+++ b/|edit |p;t' -e 's|^\\(@@ [^@]* @@\\).*|\\1|p' -e '/^+/p'
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHODS_DIR = PROJECT_ROOT / "methods"
DEFAULT_DEST = PROJECT_ROOT / "third_party"
DEST_ENV = "BFCT_BENCH_THIRD_PARTY"

# The lines of a line-edit patch (see the module docstring).
EDIT_FILE = re.compile(rb"^edit (\S+)$", re.MULTILINE)
EDIT_HUNK = re.compile(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Upstream:
    """One method's ``upstream.json``."""

    method: str
    url: str
    commit: str
    tree: str
    patched_tree: str
    patches: tuple[Path, ...]
    license: str

    @classmethod
    def load(cls, method: str, methods_dir: Path = METHODS_DIR) -> Upstream:
        path = methods_dir / method / "upstream.json"
        if not path.is_file():
            raise FetchError(f"unknown method {method!r}: {path} does not exist")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise FetchError(f"{path}: not valid JSON ({error})") from None
        if not isinstance(data, dict):
            raise FetchError(f"{path}: must hold a JSON object")
        for key in ("url", "license"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise FetchError(f"{path}: {key} must be a non-empty string")
        for key in ("commit", "tree", "patched_tree"):
            value = data.get(key, "")
            if not isinstance(value, str) or len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
                raise FetchError(f"{path}: {key} must be a full 40-digit SHA-1, got {value!r}")
        names = data.get("patches", [])
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise FetchError(f"{path}: patches must be a list of file names")
        patches = tuple((path.parent / name).resolve() for name in names)
        for patch in patches:
            if not patch.is_file():
                raise FetchError(f"{path}: patch {patch.name} does not exist")
        return cls(
            method=method,
            url=data["url"],
            commit=data["commit"],
            tree=data["tree"],
            patched_tree=data["patched_tree"],
            patches=patches,
            license=data["license"],
        )


def available_methods(methods_dir: Path = METHODS_DIR) -> list[str]:
    return sorted(p.parent.name for p in methods_dir.glob("*/upstream.json"))


def _git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, env=env, check=False)
    if result.returncode != 0:
        raise FetchError(f"git {' '.join(args)} failed in {repo}:\n{result.stderr.strip()}")
    return result.stdout.strip()


def worktree_tree(repo: Path) -> str:
    """The git tree hash of the files in the working tree (tracked or not, but not ignored).

    A temporary index is used so that the clone's own index is not touched. It
    starts from HEAD, so a tracked file that matches the upstream ``.gitignore``
    is still counted.
    """

    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        _git(repo, "read-tree", "HEAD", env=env)
        _git(repo, "add", "--all", ".", env=env)
        return _git(repo, "write-tree", env=env)


def is_line_edits(patch: bytes) -> bool:
    """Whether a patch is line edits rather than a git diff."""

    return EDIT_FILE.search(patch) is not None


def _edit_lines(old: list[bytes], edits: list[bytes]) -> list[bytes]:
    """Apply the hunks of one file, the lines ``edits``, to its lines ``old``.

    A hunk that does not fit (out of range, out of order, or with a wrong number
    of added lines) is a ValueError.
    """

    new: list[bytes] = []
    done = 0  # lines of ``old`` already copied or removed
    at = 0
    while at < len(edits):
        header = edits[at]
        match = EDIT_HUNK.fullmatch(header)
        if not match:
            raise ValueError(f"expected a hunk header, got {header.decode(errors='replace')!r}")
        old_line, new_line = int(match[1]), int(match[3])
        removed, added = (1 if count is None else int(count) for count in (match[2], match[4]))
        # As in a diff, an empty range names the line before it, any other range its first line.
        start = old_line - 1 if removed else old_line
        if not done <= start <= start + removed <= len(old):
            raise ValueError(f"{header.decode()} is out of range or out of order")
        new += old[done:start]
        if len(new) != (new_line - 1 if added else new_line):
            raise ValueError(f"{header.decode()} does not follow from the hunks before it")
        body = edits[at + 1 : at + 1 + added]
        if len(body) != added or not all(line.startswith(b"+") for line in body):
            raise ValueError(f"{header.decode()} is not followed by {added} added line(s)")
        new += [line[1:] for line in body]
        done = start + removed
        at += 1 + added
    return new + old[done:]


def apply_line_edits(repo: Path, patch: bytes) -> None:
    """Apply a line-edit patch to the files of ``repo``; nothing is written if any hunk does not fit."""

    # The split gives the description, then the path and the hunks of each file.
    parts = EDIT_FILE.split(patch)
    root = repo.resolve()
    results: dict[Path, bytes] = {}
    for name, hunks in zip(parts[1::2], parts[2::2], strict=True):
        # Resolved, so that two names of one file (by ".." or a symlink) are the same path.
        path = (root / name.decode()).resolve()
        if path in results:
            raise FetchError(f"line edits name {name.decode()} twice")
        # git apply refuses such paths too. The tree hash would not show a change to them.
        if not path.is_relative_to(root) or path.is_relative_to(root / ".git"):
            raise FetchError(f"line edits name {name.decode()}, which is outside the sources in {repo}")
        if not path.is_file():
            raise FetchError(f"line edits name {name.decode()}, which does not exist in {repo}")
        # Lines end at "\n" only: any other byte, a "\r" included, belongs to the line.
        # The newline after the name and that of the last line are not lines of the hunks.
        edits = hunks.removeprefix(b"\n").removesuffix(b"\n").split(b"\n")
        old = path.read_bytes().split(b"\n")
        # The last element is what follows the last newline: "" for a complete file.
        try:
            new = _edit_lines(old[:-1], edits)
        except ValueError as error:
            raise FetchError(f"line edits of {name.decode()}: {error}") from None
        results[path] = b"\n".join([*new, old[-1]])
    for path, content in results.items():
        path.write_bytes(content)


def _clone(upstream: Upstream, repo: Path) -> None:
    # Clone into a temporary sibling and rename it at the end, so that a failed
    # fetch leaves nothing at ``repo`` and the next run simply clones again.
    repo.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{repo.name}-", dir=repo.parent))
    try:
        _git(tmp, "init", "--quiet")
        _git(tmp, "remote", "add", "origin", upstream.url)
        # Fetching by SHA works for any commit the server still has, including one
        # whose branch was deleted, as long as it is reachable from some ref.
        _git(tmp, "fetch", "--quiet", "--depth", "1", "origin", upstream.commit)
        _git(tmp, "checkout", "--quiet", "--detach", "FETCH_HEAD")
        tmp.rename(repo)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _check_own_repo(repo: Path) -> None:
    """Refuse a directory that is not the top of its own git repository.

    Without its own ``.git``, git would find an enclosing repository (such as
    this project's) and the checkout and clean below would act on that one.
    """

    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=repo, capture_output=True, text=True, check=False
    )
    toplevel = result.stdout.strip()
    if result.returncode != 0 or Path(toplevel).resolve() != repo.resolve():
        raise FetchError(f"{repo} exists but is not a git clone of its own; remove it and fetch again")


def _head(repo: Path) -> str | None:
    """The commit checked out in ``repo``, or None if nothing is (an incomplete clone)."""

    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "HEAD"], cwd=repo, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _reset(repo: Path) -> None:
    _git(repo, "checkout", "--quiet", "--force", "HEAD")
    # -d removes untracked files; ignored files (build output) are kept.
    _git(repo, "clean", "--quiet", "--force", "-d")


def fetch(upstream: Upstream, dest: Path, *, force: bool = False) -> Path:
    """Make ``dest/<method>`` hold the patched sources and return its path."""

    repo = dest / upstream.method
    if not repo.exists():
        print(f"{upstream.method}: cloning {upstream.url} at {upstream.commit[:12]}", file=sys.stderr)
        _clone(upstream, repo)
    _check_own_repo(repo)
    head = _head(repo)
    if head != upstream.commit:
        if not force:
            state = f"is at {head}" if head else "has no commit checked out"
            raise FetchError(f"{repo} {state}, not the pinned commit {upstream.commit}; use --force or remove it")
        _git(repo, "fetch", "--quiet", "--depth", "1", "origin", upstream.commit)
        _git(repo, "checkout", "--quiet", "--force", "--detach", "FETCH_HEAD")
    commit_tree = _git(repo, "rev-parse", "HEAD^{tree}")
    if commit_tree != upstream.tree:
        raise FetchError(f"{upstream.method}: commit {upstream.commit} has tree {commit_tree}, expected {upstream.tree}")

    current = worktree_tree(repo)
    if current == upstream.patched_tree:
        state = "already patched" if upstream.patches else "ready (no patches)"
        print(f"{upstream.method}: {state} ({repo})", file=sys.stderr)
        return repo
    if current != upstream.tree:
        if not force:
            raise FetchError(f"{repo} has local changes (tree {current}); use --force to reset it to the pinned commit")
        _reset(repo)
    for patch in upstream.patches:
        print(f"{upstream.method}: applying {patch.name}", file=sys.stderr)
        content = patch.read_bytes()
        if is_line_edits(content):
            apply_line_edits(repo, content)
        else:
            _git(repo, "apply", "--whitespace=nowarn", str(patch))
    patched = worktree_tree(repo)
    if patched != upstream.patched_tree:
        raise FetchError(f"{upstream.method}: patched tree is {patched}, expected {upstream.patched_tree}")
    print(f"{upstream.method}: ready ({repo})", file=sys.stderr)
    return repo


def default_dest() -> Path:
    env = os.environ.get(DEST_ENV)
    return Path(env) if env else DEFAULT_DEST


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("methods", nargs="*", help="methods to fetch (directory names under methods/)")
    parser.add_argument("--all", action="store_true", help="fetch every method")
    parser.add_argument("--list", action="store_true", help="list the methods and their upstreams")
    parser.add_argument("--dest", type=Path, help=f"clone directory (default: ${DEST_ENV} or third_party/)")
    parser.add_argument("--force", action="store_true", help="reset a clone with local changes")
    args = parser.parse_args(argv)

    # The module attribute is read here, not as a default argument, so tests can point it elsewhere.
    names = available_methods(METHODS_DIR)
    selected = names if args.all else args.methods
    if not args.list and not selected:
        parser.error("name at least one method, or use --all or --list")
    try:
        if args.list:
            for name in names:
                upstream = Upstream.load(name, METHODS_DIR)
                print(f"{name}\t{upstream.url}\t{upstream.commit}\t{len(upstream.patches)} patch(es)\t"
                      f"{upstream.license}")
            return 0
        dest = (args.dest or default_dest()).resolve()
        for name in selected:
            path = fetch(Upstream.load(name, METHODS_DIR), dest, force=args.force)
            print(path)
    except FetchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
