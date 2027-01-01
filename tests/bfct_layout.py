"""The BFCT runner's parameter layout, from the flat parameters the tests write.

Most BFCT tests are about what a parameter does, not where it is written, so
they write the parameters flat (``default_bins``, ``rotation``,
``partial_reject``, ...) and ``bfct_layout`` puts them where the runner takes
them (runners/bfct/bfct_runner.cpp): the bins into ``attribute_defaults`` and
``attributes``, the research keys under ``experimental``. Tests of the layout
itself write it out and skip this conversion.

The tests also leave out the settings they share, so ``bfct_layout`` first
fills them in (``shared_build``, ``shared_search``): a small float32 tree for the
build, and for a compact search (see shared_search) the stopping rule and its
settings.
Tests of the runner's own defaults write their config out themselves and do
not call ``bfct_layout``.
"""

from __future__ import annotations

import copy
from typing import Any

BUILD_EXPERIMENTAL = ("rotation", "rotation_seed", "partial_dims", "split_factor", "ip_sigma_sample_ratio")
SEARCH_EXPERIMENTAL = ("stopping", "ef_search", "patience_row_exp", "exact_leaf_scan", "partial_reject", "partial_z")
UPDATE_EXPERIMENTAL = ("ip_ceiling_rebuild_divisor", "ip_ceiling_rebuild_min_entries", "ip_sq8_range_divisor",
                       "ip_sq8_range_min_entries", "ip_rebuild_capped_subtrees_after_op",
                       "ip_grow_sq8_range_after_op", "ip_refresh_sigma_after_op")
# A flat per-attribute map and the key it becomes under build.attributes.<name>.
ATTRIBUTE_MAPS = {"attribute_bins": "bins", "attribute_binning": "binning",
                  "attribute_label_storage": "label_storage"}
# The label attributes of the synthetic problems: the flat label_prior was one
# setting for all of them, and goes to each.
LABEL_ATTRIBUTES = ("tag",)


# The build settings the tests share: a small float32 tree with 256 uniform bins
# (the runner's own defaults are BFCT's, which are not sized for these small problems).
SHARED_BUILD = {"K": 4, "max_leaf_size": 32, "leaf_codec": "none", "build_threads": 1, "default_bins": 256,
                "default_binning": "uniform", "rotation": "none", "partial_dims": 0}


def shared_build(build: dict[str, Any]) -> dict[str, Any]:
    """Flat ``build`` with the keys it leaves out set to SHARED_BUILD."""

    out = dict(build)
    for key, value in SHARED_BUILD.items():
        out.setdefault(key, value)
    # The tests use Lloyd with 100 iterations; an e-means build keeps the runner's kmeans_niter.
    out.setdefault("kmeans_algo", "lloyd")
    if out["kmeans_algo"] == "lloyd":
        out.setdefault("kmeans_niter", 100)
    return out


def shared_search(search: dict[str, Any], build: dict[str, Any], metric: str) -> dict[str, Any]:
    """Flat ``search`` in the runner's rules, from the compact form the tests write.

    A search that names ``stopping`` or ``experimental`` is already in the
    runner's rules and comes back unchanged (its omitted keys take the runner's
    defaults). Otherwise a patience of 0 (or none) is the ``ef_search``
    stopping rule (a zero ``stop_gamma`` or ``patience_row_ref`` is dropped),
    ``rerank_k`` 0 is the runner's default (2 * top_k), and a search with a
    patience drops ``ef_search`` (the patience rule does not use it) and has
    no stale-leaf weight (``patience_row_ref`` 0) and, with
    ``l2``, no distance cap (``stop_gamma`` 0), and with ``ip`` the
    inner-product coefficient 0.5, unless it names them. Keys the search would
    not use (and the runner rejects) are dropped: rerank_k without the SQ8
    scan of the patience rule, exact_leaf_scan without SQ8, patience_row_exp
    without a stale-leaf weight. ``build`` is the flat build after
    shared_build, ``metric`` the problem's.
    """

    out = dict(search)
    if "stopping" in out or "experimental" in out:
        return out  # written in the runner's rules
    if out.get("rerank_k") == 0 or build.get("leaf_codec") != "sq8" or out.get("exact_leaf_scan"):
        out.pop("rerank_k", None)
    if build.get("leaf_codec") != "sq8":
        out.pop("exact_leaf_scan", None)
    if out.get("patience", 0) == 0:
        out.pop("patience", None)
        out["stopping"] = "ef_search"  # ef_search, if set, goes under experimental with it
        for key in ("rerank_k", "patience_row_exp"):
            out.pop(key, None)
        for key in ("stop_gamma", "patience_row_ref"):
            if out.get(key) == 0:
                out.pop(key)
    else:
        out.pop("ef_search", None)
        out.setdefault("patience_row_ref", 0)
        if out["patience_row_ref"] == 0:
            out.pop("patience_row_exp", None)
        if metric == "ip":
            out.setdefault("ip_score_coef", 0.5)
        else:
            out.setdefault("stop_gamma", 0)
    return out


def _nest(params: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    out = {k: v for k, v in params.items() if k not in keys}
    experimental = {k: params[k] for k in keys if k in params}
    if experimental:
        out["experimental"] = {**out.get("experimental", {}), **experimental}
    return out


def build_layout(build: dict[str, Any]) -> dict[str, Any]:
    out = _nest(build, BUILD_EXPERIMENTAL)
    defaults = {new: out.pop(old) for old, new in (("default_bins", "bins"), ("default_binning", "binning"))
                if old in out}
    if defaults:
        out["attribute_defaults"] = defaults
    attributes: dict[str, dict[str, Any]] = {}
    for flat, key in ATTRIBUTE_MAPS.items():
        value = out.pop(flat, None)
        if isinstance(value, dict):
            for name, v in value.items():
                attributes.setdefault(name, {})[key] = v
        elif value is not None:
            out[flat] = value  # not a map: left for the runner to reject
    if "label_prior" in out:
        prior = out.pop("label_prior")
        for name in LABEL_ATTRIBUTES:
            attributes.setdefault(name, {})["label_prior"] = prior
    if attributes:
        out["attributes"] = attributes
    return out


def bfct_layout(config: dict[str, Any], metric: str = "l2") -> dict[str, Any]:
    """``config`` (a run.json) with its build, search and update parameters in the runner's layout.

    The shared settings are filled in first (shared_build, shared_search) for a
    problem of ``metric``.
    """

    out = copy.deepcopy(config)
    build = out.get("build")
    flat_build = shared_build(build) if isinstance(build, dict) else build
    if isinstance(build, dict):
        out["build"] = build_layout(flat_build)
    if isinstance(out.get("search"), list):
        out["search"] = [_nest(shared_search(s, flat_build if isinstance(flat_build, dict) else {}, metric),
                               SEARCH_EXPERIMENTAL) if isinstance(s, dict) else s
                         for s in out["search"]]
    for key in ("update",):
        value = out.get(key)
        if isinstance(value, dict):
            out[key] = _nest(value, UPDATE_EXPERIMENTAL)
        elif isinstance(value, list):
            out[key] = [_nest(u, UPDATE_EXPERIMENTAL) if isinstance(u, dict) else u for u in value]
    return out
