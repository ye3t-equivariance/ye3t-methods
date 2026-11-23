"""Structural screening and deferred evaluation for supplied factor sources."""

import pytest
import torch

from ye3t import YE3TRepresentation, couplings
from ye3t.couplings import ordered_role_cauchy
from ye3t.couplings.typed_inventory import _TypedRouteInventory
from ye3t.fixed_content import _MultiplicityLabelRange
from ye3t_methods import Basis
from ye3t_methods import linear

from test_factor_basis import _config as factor_config
from test_ordered_phi_star import _config as phi_config


def _screen_guard(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Strict screening entered label, coefficient, route, or backend work")

    monkeypatch.setattr(couplings, "count", forbidden)
    monkeypatch.setattr(couplings, "compile", forbidden)
    monkeypatch.setattr(linear, "FeatureLabel", forbidden)
    monkeypatch.setattr(ordered_role_cauchy, "ordered_role_cauchy_count", forbidden)
    monkeypatch.setattr(_TypedRouteInventory, "__iter__", forbidden)
    monkeypatch.setattr(_TypedRouteInventory, "__getitem__", forbidden)
    monkeypatch.setattr(_MultiplicityLabelRange, "__getitem__", forbidden)
    monkeypatch.setattr(couplings.construction_policy, "_construction_capability", forbidden)


def test_supplied_factors_screen_and_reuse_one_plan_for_labels_and_gradients(monkeypatch):
    config = factor_config("(2,1)", 1)
    runtime = {**config["runtime"], "construction": {"backend": "python"},
               "resource_limits": {"maximum_fixed_contents": 1}}
    rep = YE3TRepresentation.from_config(config["representation"])
    with monkeypatch.context() as guard:
        _screen_guard(guard)
        basis = Basis.from_config(config["basis"], representation=rep, runtime=runtime)
        plan = basis.catalogue.plan()
        report = basis.catalogue.counts()
        assert report["status"] == "exact"
        assert report["kind"] == "abstract"
        assert report["independence_scope"] == "abstract_ordered_role_fixed_content_orbit_module"
        assert report["physical_multiplet_count"] is None
        assert report["count"] > 1
        assert report["component_count"] == report["count"] * report["tableau_count"] * 3
        assert report["label_allocations"] == 0
        assert "copies=" in str(basis)
        assert basis.catalogue.plan() is plan

    labels = basis.labels
    assert [label.as_dict()["compiler_label"] for label in labels] == list(plan.iter_labels())
    factors = torch.arange(1, 10, dtype=torch.float64).reshape(1, 3, 1, 3).requires_grad_()
    calls = []
    compile_coupling = couplings.compile

    def capture(request, **kwargs):
        calls.append((couplings.construction_policy._current_construction_backend(), kwargs))
        return compile_coupling(request, **kwargs)

    monkeypatch.setattr(couplings, "compile", capture)
    result = basis.create_factors(factors)
    grad, = torch.autograd.grad(result.abs().square().sum(), factors)
    assert result.shape == (1, report["count"], report["tableau_count"], 3)
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad)
    assert torch.equal(result, basis.create_factors(factors))
    assert len(calls) == 1
    assert calls[0][0] == "python"
    assert calls[0][1]["_compiler_report"] is not None
    assert basis.catalogue.plan() is plan


def test_explicit_phi_screens_selected_alpha_without_allocating_routes(monkeypatch):
    rep_config, config, runtime = phi_config()
    rep = YE3TRepresentation.from_config(rep_config)
    original = Basis.from_config(config, representation=rep, runtime=runtime)
    with monkeypatch.context() as guard:
        _screen_guard(guard)
        basis = Basis.from_config(config, representation=rep,
                                 runtime={**runtime, "resource_limits": {"maximum_fixed_contents": 1}})
        assert basis.resolution.sha256 == original.resolution.sha256
        report = basis.catalogue.counts()
        row = report["by_component"]["main"]
        assert (row["full_sector_multiplicity"], row["selected_block_path_count"],
                row["selected_path_count"], row["selected_full_alpha"]) == (18, 6, 1, 12)
        assert report["screening"]["abstract_multiplet_count"] == 1
        assert report["screening"]["physical_multiplet_count"] is None
        assert report["label_allocations"] == 0
        assert basis.catalogue.plan().preflight_counts(kind="abstract")["component_count"] == 70
    component = basis.resolved["components"][0]
    assert component["compiler_plan_hash"] == couplings.plan(**basis.coupling_request()).convention_hash
    label, = basis.labels
    assert label.as_dict()["alpha_binding"]["block_Ls"] == (0, 2)
    assert label.as_dict()["selected_full_alpha"] == 12
