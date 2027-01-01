"""The tuned search parameter of a method, by a possibly dotted name.

A method's ``param`` names one key of its search parameters. A key inside a
nested object is written with dots: BFCT's ``experimental.ef_search`` is
``search["experimental"]["ef_search"]``. Every place that sets
the tuned value or reads it back from ``results.csv`` goes through these two
functions, so a plain name and a dotted one behave alike.
"""

from __future__ import annotations

import copy
from typing import Any


def get_param(params: dict[str, Any], name: str, default: Any = None) -> Any:
    """The value of the parameter ``name`` in ``params``, or ``default`` if it is not there."""

    value: Any = params
    for part in name.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def with_param(params: dict[str, Any], name: str, value: Any) -> dict[str, Any]:
    """A copy of ``params`` with the parameter ``name`` set to ``value`` (nested objects made as needed)."""

    out = copy.deepcopy(params)
    *path, last = name.split(".")
    node = out
    for part in path:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        elif not isinstance(child, dict):
            raise ValueError(f"the parameter {name!r} needs {part!r} to be an object, got {child!r}")
        node = child
    node[last] = value
    return out
