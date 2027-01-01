"""The flat view of BFCT parameters that the study scripts read (bfct_bench.bfct_params)."""

from __future__ import annotations

import pytest

from bfct_bench.bfct_params import flat_build, flat_search
from bfct_layout import build_layout

FLAT_BUILD = {"K": 16, "leaf_codec": "sq8", "default_bins": 8192, "default_binning": "quantile",
              "attribute_bins": {"price": 100, "tag": 3}, "attribute_binning": {"price": "uniform"},
              "attribute_label_storage": {"tag": "lists"}, "label_prior": "frequency",
              "rotation": "auto", "partial_dims": "auto", "split_factor": 1.25}


def test_flat_build_undoes_the_runner_layout() -> None:
    nested = build_layout(FLAT_BUILD)
    assert nested["attribute_defaults"] == {"bins": 8192, "binning": "quantile"}
    assert nested["attributes"]["tag"] == {"bins": 3, "label_storage": "lists", "label_prior": "frequency"}
    assert nested["experimental"] == {"rotation": "auto", "partial_dims": "auto", "split_factor": 1.25}
    assert flat_build(nested) == FLAT_BUILD


def test_flat_views_leave_flat_parameters_alone() -> None:
    """Flat parameters (resolved_params) and other runners' parameters come back unchanged."""
    assert flat_build(FLAT_BUILD) == FLAT_BUILD
    assert flat_build({"M": 32, "ef_construction": 200}) == {"M": 32, "ef_construction": 200}
    search = {"beam_width": 32, "patience": 80, "partial_z": 2.0}
    assert flat_search(search) == search
    assert flat_search({"beam_width": 32, "experimental": {"partial_z": 2.0}, "patience": 80}) == search


def test_flat_build_refuses_label_priors_that_differ() -> None:
    nested = {"attributes": {"a": {"label_prior": "frequency"}, "b": {"label_prior": "uniform"}}}
    with pytest.raises(ValueError, match="different label_prior"):
        flat_build(nested)


def test_with_resolved_lays_the_run_values_over_the_method(tmp_path) -> None:
    """The values a run resolved replace those the method wrote; a run without them is refused."""
    import json

    from bfct_bench.bfct_params import run_resolved, with_resolved

    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"index_stats": {}}))
    with pytest.raises(ValueError, match="no resolved_params"):
        run_resolved(missing)
    one = tmp_path / "one.json"
    one.write_text(json.dumps({"resolved_params": {"build": {"K": 16, "leaf_codec": "sq8"},
                                                   "search": [{"patience": 8, "stop_gamma": 1.75}]}}))
    resolved = run_resolved(one)
    assert with_resolved({"K": 16}, {"patience": 8, "stop_gamma": "auto"}, resolved) == (
        {"K": 16, "leaf_codec": "sq8"}, {"patience": 8, "stop_gamma": 1.75})
    two = tmp_path / "two.json"
    two.write_text(json.dumps({"resolved_params": {"build": {}, "search": [{}, {}]}}))
    with pytest.raises(ValueError, match="expected one resolved search-parameter set"):
        run_resolved(two)
