"""Tests of the upstream fetch script (bfct_bench.fetch) against a local git repository."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import bfct_bench.fetch as fetch_module
from bfct_bench.fetch import (
    FetchError,
    Upstream,
    apply_line_edits,
    available_methods,
    fetch,
    is_line_edits,
    worktree_tree,
)

GIT_IDENTITY = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *GIT_IDENTITY, *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture()
def demo(tmp_path: Path) -> tuple[Path, Path]:
    """An upstream repository with one commit, and a methods directory with one patch for it."""

    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "--quiet")
    (upstream / "index.h").write_text("int f() { return 1; }\n")
    (upstream / ".gitignore").write_text("build/\n")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "--quiet", "-m", "upstream")
    # A second commit, so that the pinned commit is not the branch tip.
    (upstream / "later.txt").write_text("later\n")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "--quiet", "-m", "later")
    commit = _git(upstream, "rev-parse", "HEAD~1")
    tree = _git(upstream, "rev-parse", "HEAD~1^{tree}")

    # The patch changes a file and adds one; a description precedes the diff.
    _git(upstream, "checkout", "--quiet", commit)
    (upstream / "index.h").write_text("int f() { return 2; }\n")
    (upstream / "extra.h").write_text("int g();\n")
    _git(upstream, "add", ".")
    diff = _git(upstream, "diff", "--cached")
    patched_tree = _git(upstream, "write-tree")
    _git(upstream, "reset", "--quiet", "--hard")
    _git(upstream, "checkout", "--quiet", "-")

    method = tmp_path / "methods" / "demo"
    (method / "patches").mkdir(parents=True)
    (method / "patches" / "0001-change.patch").write_text("Change f.\n\n" + diff + "\n")
    manifest = {
        "url": str(upstream),
        "commit": commit,
        "tree": tree,
        "patched_tree": patched_tree,
        "license": "MIT",
        "patches": ["patches/0001-change.patch"],
    }
    (method / "upstream.json").write_text(json.dumps(manifest))
    return tmp_path / "methods", tmp_path / "third_party"


def test_fetch_clones_the_pinned_commit_and_patches_it(demo):
    methods, dest = demo
    upstream = Upstream.load("demo", methods)
    repo = fetch(upstream, dest)
    assert repo == dest / "demo"
    assert _git(repo, "rev-parse", "HEAD") == upstream.commit
    assert not (repo / "later.txt").exists()
    assert (repo / "index.h").read_text() == "int f() { return 2; }\n"
    assert worktree_tree(repo) == upstream.patched_tree


def test_fetch_again_keeps_the_patched_clone_and_its_build_output(demo):
    methods, dest = demo
    upstream = Upstream.load("demo", methods)
    repo = fetch(upstream, dest)
    (repo / "build").mkdir()
    (repo / "build" / "out.o").write_text("object")
    assert fetch(upstream, dest) == repo
    assert (repo / "build" / "out.o").exists()


def test_local_changes_are_an_error_unless_forced(demo):
    methods, dest = demo
    upstream = Upstream.load("demo", methods)
    repo = fetch(upstream, dest)
    (repo / "index.h").write_text("edited\n")
    (repo / "new.txt").write_text("new\n")
    with pytest.raises(FetchError, match="local changes"):
        fetch(upstream, dest)
    fetch(upstream, dest, force=True)
    assert worktree_tree(repo) == upstream.patched_tree
    assert not (repo / "new.txt").exists()


def test_patched_tree_mismatch_is_an_error(demo):
    methods, dest = demo
    manifest_path = methods / "demo" / "upstream.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["patched_tree"] = "0" * 40
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(FetchError, match="patched tree"):
        fetch(Upstream.load("demo", methods), dest)


def test_short_commit_is_rejected(demo):
    methods, _ = demo
    manifest_path = methods / "demo" / "upstream.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["commit"] = manifest["commit"][:12]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(FetchError, match="40-digit"):
        Upstream.load("demo", methods)


@pytest.mark.parametrize("key", ["url", "license"])
def test_missing_field_is_rejected(demo, key):
    methods, _ = demo
    manifest_path = methods / "demo" / "upstream.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest[key]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(FetchError, match=key):
        Upstream.load("demo", methods)


def test_list_reports_a_broken_manifest_as_an_error(demo, monkeypatch, capsys):
    methods, _ = demo
    (methods / "demo" / "upstream.json").write_text("{")
    monkeypatch.setattr(fetch_module, "METHODS_DIR", methods)
    assert fetch_module.main(["--list"]) == 1
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize("method", available_methods())
def test_project_manifests_are_consistent(method):
    upstream = Upstream.load(method)
    assert upstream.url.startswith("https://")
    # Without patches the sources are the upstream commit itself.
    assert (upstream.patched_tree == upstream.tree) == (not upstream.patches)
    # The code of an upstream without a license is not copied into a patch.
    if upstream.license.startswith("no LICENSE"):
        assert all(is_line_edits(patch.read_bytes()) for patch in upstream.patches)


def test_fetch_applies_line_edits(demo):
    methods, dest = demo
    manifest_path = methods / "demo" / "upstream.json"
    manifest = json.loads(manifest_path.read_text())
    (methods / "demo" / "patches" / "0001-change.patch").write_text(
        "Change f.\n\nedit index.h\n@@ -1 +1 @@\n+int f() { return 2; }\n"
    )
    # The tree of the patched sources, from the upstream repository.
    source = Path(manifest["url"])
    _git(source, "checkout", "--quiet", manifest["commit"])
    (source / "index.h").write_text("int f() { return 2; }\n")
    _git(source, "add", ".")
    manifest["patched_tree"] = _git(source, "write-tree")
    manifest_path.write_text(json.dumps(manifest))
    upstream = Upstream.load("demo", methods)
    repo = fetch(upstream, dest)
    assert (repo / "index.h").read_text() == "int f() { return 2; }\n"
    assert worktree_tree(repo) == upstream.patched_tree
    assert fetch(upstream, dest) == repo  # already patched: not applied again


def test_line_edits_replace_insert_and_delete(tmp_path):
    (tmp_path / "a.h").write_bytes(b"1\n2\r\n3\n4\n5")
    (tmp_path / "b.h").write_bytes(b"x\n")
    apply_line_edits(
        tmp_path,
        b"About a.\n\n"
        b"edit a.h\n@@ -0,0 +1 @@\n+top\n@@ -1 +2,2 @@\n+one\n++one\n@@ -3,2 +4,0 @@\n"
        b"edit b.h\n@@ -1,0 +2,2 @@\n+\n+edit a.h\n",
    )
    assert (tmp_path / "a.h").read_bytes() == b"top\none\n+one\n2\r\n5"
    assert (tmp_path / "b.h").read_bytes() == b"x\n\nedit a.h\n"


@pytest.mark.parametrize(
    ("edits", "message"),
    [
        ("@@ -4 +4 @@\n+x\n", "out of range"),
        ("@@ -2 +2 @@\n+x\n@@ -1 +1 @@\n+y\n", "out of order"),
        ("@@ -2 +3 @@\n+x\n", "does not follow"),
        ("@@ -2 +2,2 @@\n+x\n", "added line"),
        ("@@ -2 +2 @@\n+x\n+y\n", "hunk header"),
        ("@@ -2 +2 @@\n-2\n+x\n", "added line"),  # an upstream line
        ("@@ -2 +2 @@ int f()\n+x\n", "hunk header"),  # upstream code after the range
        ("", "hunk header"),
    ],
)
def test_line_edits_that_do_not_fit_are_an_error(tmp_path, edits, message):
    (tmp_path / "a.h").write_text("1\n2\n3\n")
    (tmp_path / "b.h").write_text("1\n")
    # The edit of b.h is valid, and must not be written either.
    with pytest.raises(FetchError, match=message):
        apply_line_edits(tmp_path, f"edit b.h\n@@ -1 +1 @@\n+x\nedit a.h\n{edits}".encode())
    assert (tmp_path / "a.h").read_text() == "1\n2\n3\n"
    assert (tmp_path / "b.h").read_text() == "1\n"


def test_line_edits_of_a_missing_or_repeated_file_are_an_error(tmp_path):
    (tmp_path / "a.h").write_text("1\n")
    with pytest.raises(FetchError, match="does not exist"):
        apply_line_edits(tmp_path, b"edit b.h\n@@ -1 +1 @@\n+x\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "link.h").symlink_to("a.h")
    for name in ("a.h", "sub/../a.h", "link.h"):
        with pytest.raises(FetchError, match="twice"):
            apply_line_edits(tmp_path, f"edit a.h\n@@ -1 +1 @@\n+x\nedit {name}\n@@ -1 +1 @@\n+y\n".encode())
    assert (tmp_path / "a.h").read_text() == "1\n"


@pytest.mark.parametrize("kind", ["parent", "absolute", "symlink", "git"])
def test_line_edits_outside_the_clone_are_an_error(tmp_path, kind):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.h").write_text("1\n")
    outside = tmp_path / "outside.h"
    outside.write_text("1\n")
    (repo / "link.h").symlink_to(outside)
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("1\n")
    name = {"parent": "../outside.h", "absolute": str(outside), "symlink": "link.h", "git": ".git/config"}[kind]
    # The edit of a.h is valid, and must not be written either.
    with pytest.raises(FetchError, match="is outside"):
        apply_line_edits(repo, f"edit a.h\n@@ -1 +1 @@\n+x\nedit {name}\n@@ -1 +1 @@\n+x\n".encode())
    assert outside.read_text() == "1\n"
    assert (repo / ".git" / "config").read_text() == "1\n"
    assert (repo / "a.h").read_text() == "1\n"


def test_a_directory_inside_another_repository_is_refused(demo, tmp_path):
    # Without its own .git, git would act on the enclosing repository.
    methods, _ = demo
    parent = tmp_path / "parent"
    parent.mkdir()
    _git(parent, "init", "--quiet")
    (parent / "file.txt").write_text("committed\n")
    _git(parent, "add", ".")
    _git(parent, "commit", "--quiet", "-m", "parent")
    head = _git(parent, "rev-parse", "HEAD")
    (parent / "file.txt").write_text("uncommitted edit\n")
    (parent / "third_party" / "demo").mkdir(parents=True)
    with pytest.raises(FetchError, match="not a git clone of its own"):
        fetch(Upstream.load("demo", methods), parent / "third_party", force=True)
    assert _git(parent, "rev-parse", "HEAD") == head
    assert (parent / "file.txt").read_text() == "uncommitted edit\n"


def test_a_failed_first_fetch_leaves_nothing_behind(demo):
    methods, dest = demo
    manifest_path = methods / "demo" / "upstream.json"
    manifest = json.loads(manifest_path.read_text())
    good_url = manifest["url"]
    manifest["url"] = str(dest.parent / "missing")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(FetchError, match="fetch"):
        fetch(Upstream.load("demo", methods), dest)
    assert list(dest.iterdir()) == []
    manifest["url"] = good_url
    manifest_path.write_text(json.dumps(manifest))
    upstream = Upstream.load("demo", methods)
    assert worktree_tree(fetch(upstream, dest)) == upstream.patched_tree


def test_an_incomplete_clone_is_recovered_with_force(demo):
    # A clone left without a checkout (e.g. by an interrupted older run).
    methods, dest = demo
    upstream = Upstream.load("demo", methods)
    repo = dest / "demo"
    repo.mkdir(parents=True)
    _git(repo, "init", "--quiet")
    _git(repo, "remote", "add", "origin", upstream.url)
    with pytest.raises(FetchError, match="no commit checked out"):
        fetch(upstream, dest)
    fetch(upstream, dest, force=True)
    assert worktree_tree(repo) == upstream.patched_tree
