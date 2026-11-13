"""Shared eta selection reaches source previews and evaluated scalar columns."""
from copy import deepcopy

import numpy as np
import pytest
import torch
from ase.build import bulk

from ye3t import YE3TRepresentation
from ye3t_methods import Basis
from ye3t_methods.linear_fitting import _scalar_geometry_row
from test_shell_linear import config as shell_config, atoms_fixture


def density_config():
    cfg = shell_config()
    cfg["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {1: 1, 2: 1, 3: 1, 4: 1},
        "l_max_per_rank": {1: 1, 2: 1, 3: 1, 4: 1},
    }
    cfg["basis"]["tensor_product"] = {"kind": "density"}
    cfg["basis"]["single_factors"]["radial"] = {
        "family": "pace_chebexp_cos", "cutoff_A": 3.6,
        "cutoff_width_A": .01, "lambda": .8,
    }
    cfg["basis"]["catalogue"] = {
        "ranks": [1, 2, 3, 4],
        "nmax_per_rank": {1: 2, 2: 2, 3: 2, 4: 2},
        "lmax_per_rank": {1: 1, 2: 1, 3: 1, 4: 1},
        "source_block_partitions_by_rank": {
            1: [[1]], 2: [[2], [1, 1]], 3: [[3], [2, 1], [1, 1, 1]],
            4: [[4], [3, 1], [2, 2], [2, 1, 1], [1, 1, 1, 1]],
        },
    }
    cfg["runtime"] = {"evaluator": "torch", "neighbors": "ase", "device": "cpu",
                      "dtype": "float64", "cache": {"mode": "off"}}
    return cfg


def test_density_eta_bound_preserves_angular_variety_and_matches_preview():
    cfg = density_config()
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    selected = basis.catalogue.counts()["exact_total_per_center"]
    unconstrained = deepcopy(cfg)
    unconstrained["representation"]["uncoupled_factor_inputs"]["eta_max_per_rank"] = {rank: rank for rank in (1, 2, 3, 4)}
    full = Basis.from_config(unconstrained["basis"], representation=YE3TRepresentation.from_config(unconstrained["representation"]), runtime=unconstrained["runtime"])
    assert selected < full.catalogue.counts()["exact_total_per_center"]
    assert len(basis.labels) == selected
    assert all(len(set(label.as_dict()["radial_indices"])) == 1 for label in basis.labels)
    assert any(len(set(label.as_dict()["input_angular_momenta"])) > 1 for label in basis.labels)
    assert basis.create(atoms_fixture()).shape == (len(atoms_fixture()), selected)


def test_density_force_and_stress_rows_use_explicit_derivatives(monkeypatch):
    from ye3t.runtime import native_execution_plan_capabilities
    if not native_execution_plan_capabilities()["prebuilt_extension"]:
        pytest.skip("requires the prebuilt native angular source extension")
    cfg = density_config()
    cfg["runtime"]["evaluator"] = "auto"
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    basis.labels

    def reject_autograd(*args, **kwargs):
        raise AssertionError("Physical density rows must use explicit product derivatives.")

    monkeypatch.setattr(torch.autograd, "grad", reject_autograd)
    monkeypatch.setattr(torch.autograd.functional, "jacobian", reject_autograd)
    atoms = bulk("Ni", "fcc", a=3.52, cubic=True).repeat((2, 2, 4))
    atoms.rattle(stdev=.02, seed=9)
    assert len(atoms) == 64
    rows = _scalar_geometry_row(basis, atoms, True, True)
    runtime = basis._descriptor.ace_descriptor.calculator.evaluator.site_basis.source_runtime_report()
    assert runtime["requested_backend"] == "auto"
    assert runtime["angular_backend"] == "native" or runtime["angular_table_backend"] == "native"
    assert runtime["radial_family"] == "PACE_ChebExpCos"
    step = 1e-5
    plus, minus = atoms.copy(), atoms.copy()
    plus.positions[0, 0] += step
    minus.positions[0, 0] -= step
    finite = -(_scalar_geometry_row(basis, plus, False, False)["energy"]
               - _scalar_geometry_row(basis, minus, False, False)["energy"]) / (2 * step)
    np.testing.assert_allclose(rows["forces"][0], finite, rtol=2e-5, atol=2e-9)
    assert np.isfinite(rows["stress"]).all()
