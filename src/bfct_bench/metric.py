"""The problem's ``metric``.

``l2`` is the squared Euclidean distance and ``ip`` the inner product, larger
being nearer (``bfct_bench.problem``, "Vectors"). Python computes no distances:
the ground truth tool (C++) computes the ground truth and its ties, and the evaluator compares IDs only.
"""

from __future__ import annotations

SUPPORTED_METRICS = ("l2", "ip")


def check_metric(metric: str) -> None:
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"metric {metric!r} is not supported (supported: {', '.join(SUPPORTED_METRICS)})")

