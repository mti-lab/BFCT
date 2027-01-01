"""index_version does not follow the code: only the revision, the pinned upstream and the build identity."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

RUNNERS = Path(__file__).resolve().parents[1] / "runners"
METHODS = RUNNERS.parent / "methods"
SAVING = ["acorn", "bfct", "curator", "digra", "ema", "faiss", "hnswlib", "irangegraph"]


@pytest.mark.parametrize("runner", SAVING)
def test_runner_takes_its_version_from_the_revision(runner):
    text = (RUNNERS / runner / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "file(SHA256" not in text
    call = re.search(rf'bfct_bench_index_version\(\w+ {runner} "(\w*)" "', text)
    assert call, "the runner must call bfct_bench_index_version"
    # A method fetched from upstream is pinned by its upstream.json.
    assert call.group(1) == (runner if (METHODS / runner / "upstream.json").exists() else "")
    revisions = (RUNNERS / "cmake" / "IndexVersion.cmake").read_text(encoding="utf-8")
    assert re.search(rf"^set\(BFCT_BENCH_INDEX_REVISION_{runner} \d+\)$", revisions, re.MULTILINE)
