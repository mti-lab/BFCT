"""Shared fixtures.

``runner_build`` builds the exact runner and the ground truth tool with CMake
into a temporary directory once per session. Set BFCT_BENCH_RUNNER_BUILD to an
existing build directory to reuse it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def runner_build(tmp_path_factory) -> Path:
    build = os.environ.get("BFCT_BENCH_RUNNER_BUILD")
    if build is None:
        if shutil.which("cmake") is None:
            pytest.skip("cmake is not available")
        build = str(tmp_path_factory.mktemp("runners_build"))
        subprocess.run(["cmake", "-S", str(PROJECT_ROOT / "runners"), "-B", build, "-DCMAKE_BUILD_TYPE=Release"],
                       check=True, capture_output=True)
        subprocess.run(["cmake", "--build", build, "-j", "--target", "exact_runner", "ground_truth"],
                       check=True, capture_output=True)
    # Absolute, so that a relative BFCT_BENCH_RUNNER_BUILD (runners/build, as the
    # README gives it) still holds where a test links to a tool from its tmp_path.
    return Path(build).resolve()


@pytest.fixture(scope="session")
def exact_runner(runner_build) -> Path:
    return runner_build / "exact" / "exact_runner"


@pytest.fixture(scope="session")
def ground_truth_tool(runner_build) -> Path:
    return runner_build / "ground_truth" / "ground_truth"
