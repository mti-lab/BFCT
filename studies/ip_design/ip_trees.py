"""The three BFCT builds of the ip_design study (README.md), and the CMake options run.sh builds them with.

Each build has another tree for the inner product, set by the CMake variable
BFCT_IP_TREE of runners/bfct/CMakeLists.txt:

- ``l2``: the L2 k-means of the raw rows at every depth, as the tree of l2;
- ``spherical``: spherical k-means at every depth, never norm steps;
- ``capped``: BFCT's tree, spherical k-means with norm steps at depth 1 (the
  capped subtrees), which is BFCT's default build, the runner of bfct-bench's
  own paths.yaml.

The runner reports its tree in ``--version`` (``build.ip_tree``).

Usage (run.sh calls it):
  ip_trees.py names                  the trees, in order
  ip_trees.py cmake-args <tree>      the -D options of its build, one per line

The paths.yaml of each build is written by studies/study_paths.py (--runners).
"""

from __future__ import annotations

import argparse
import sys

# The value of BFCT_IP_TREE of each tree, in the order the study adds the
# parts of BFCT's tree; empty is BFCT's own tree.
TREES: dict[str, str] = {
    "l2": "l2",
    "spherical": "spherical",
    "capped": "",
}

# The tree built by bfct-bench itself (no override), as the runner reports it.
DEFAULT_TREE = "capped"


def cmake_args(tree: str) -> list[str]:
    """The -D options of the tree's build. The variable is set, to empty for the default,
    so that a build directory configured earlier matches the tree."""

    return [f"-DBFCT_IP_TREE={TREES[tree]}"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("names")
    p_cmake = sub.add_parser("cmake-args")
    p_cmake.add_argument("tree", choices=list(TREES))
    args = parser.parse_args(argv)

    if args.command == "names":
        print("\n".join(TREES))
    else:
        print("\n".join(cmake_args(args.tree)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
