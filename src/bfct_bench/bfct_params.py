"""Flat views of BFCT method parameters, for the study scripts.

The BFCT runner takes the attribute settings as maps
(``attribute_defaults``, ``attributes``) and the research keys under
``experimental`` (``runners/bfct/bfct_runner.cpp``). The study scripts compare and read
parameters by flat names (``default_bins``, ``rotation``, ...), as the runner
writes them to ``summary.json``'s ``resolved_params``, so they flatten the
layout here. Parameters of other runners have none of these keys and come back
unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bfct_bench.search_param import get_param

# Per-attribute settings of build.attributes and the flat map each one becomes.
_ATTRIBUTE_MAPS = {"bins": "attribute_bins", "binning": "attribute_binning",
                   "label_storage": "attribute_label_storage"}


def _lift_experimental(params: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in params.items() if k != "experimental"}
    out.update(params.get("experimental") or {})
    return out


def flat_build(build: dict[str, Any]) -> dict[str, Any]:
    """``build`` with ``experimental`` and the attribute maps spelled as flat keys.

    ``label_prior`` is one flat setting for every label attribute: a per-attribute
    ``label_prior`` comes back as it when all named attributes agree.
    """

    out = _lift_experimental(build)
    defaults = out.pop("attribute_defaults", None) or {}
    if "bins" in defaults:
        out["default_bins"] = defaults["bins"]
    if "binning" in defaults:
        out["default_binning"] = defaults["binning"]
    priors = set()
    for name, settings in (out.pop("attributes", None) or {}).items():
        for key, flat in _ATTRIBUTE_MAPS.items():
            if key in settings:
                out.setdefault(flat, {})[name] = settings[key]
        if "label_prior" in settings:
            priors.add(settings["label_prior"])
    if len(priors) > 1:
        raise ValueError(f"label attributes with different label_prior have no flat view: {sorted(priors)}")
    if priors:
        out["label_prior"] = priors.pop()
    return out


def flat_search(search: dict[str, Any]) -> dict[str, Any]:
    """``search`` with ``experimental`` lifted to the top level."""

    return _lift_experimental(search)


# A key a method leaves out has BFCT's default, and some values are "auto". The
# runner writes the values a run used to summary.json's resolved_params
# (runners/bfct/bfct_runner.cpp); the study scripts lay them over a method's
# parameters, so that they read each run as it ran.


def run_resolved(summary_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The resolved build and search parameters of the production run whose ``summary.json`` is ``summary_path``.

    A production run holds one search-parameter set, so its ``search`` holds one entry.
    """

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    resolved = summary.get("resolved_params")
    if resolved is None:
        raise ValueError(f"{summary_path}: no resolved_params")
    searches = resolved["search"]
    if len(searches) != 1:
        raise ValueError(f"{summary_path}: expected one resolved search-parameter set, got {len(searches)}")
    return resolved["build"], searches[0]


def with_resolved(build: dict[str, Any], search: dict[str, Any],
                  resolved: tuple[dict[str, Any], dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The flat ``build`` and ``search`` of a method with the values its run resolved laid over them.

    ``resolved`` is ``run_resolved`` of one of the method's runs (they differ
    only in the tuned parameter, which the callers do not read from here).
    """

    return {**build, **resolved[0]}, {**search, **resolved[1]}


def method_resolved(directory: Path, rows: list[dict[str, str]],
                    params: dict[str, str]) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    """``run_resolved`` of one ``ok`` run of each method of ``params`` (method -> tuned parameter).

    ``directory`` is the experiment directory and ``rows`` its ``results.csv``;
    the production run of a method at ``param = value`` is
    ``methods/<method>/runs/<param>_<value>``. The runs of a method differ only
    in the tuned parameter, so any one of them gives the other values.
    """

    out: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for m, param in params.items():
        row = next(r for r in rows if r["method_name"] == m and r["status"] == "ok")
        value = get_param(json.loads(row["search_params"]), param)
        if value is None:
            raise ValueError(f"{m}: the search parameters have no {param}")
        out[m] = run_resolved(directory / "methods" / m / "runs" / f"{param}_{value}" / "summary.json")
    return out
