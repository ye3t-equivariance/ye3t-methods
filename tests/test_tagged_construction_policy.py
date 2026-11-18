"""Configured tagged construction preserves limits and the selected load checks."""

import numpy as np
import pytest
from ase import Atoms
from pathlib import Path
import runpy

from ye3t import YE3TRepresentation
from ye3t_methods import Basis
import ye3t.couplings.tagged_cauchy_general as general


def _inputs(legacy=False, restricted=False):
    factors = {"l_max_per_rank": {2: 1}}
    factors["eta_count_per_rank" if legacy else "eta_max_per_rank"] = {2: 2}
    if restricted:
        factors.update(eta_max_per_rank={2: 1}, retained_max_per_rank={2: 1})
    representation = YE3TRepresentation.from_config({"group": "O3", "ranks": [2],
        "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
        "factorization": "cauchy", "subspace": "full", "uncoupled_factor_inputs": factors})
    config = {"single_factors": {"species": ["H"],
        "radial": {"family": "shifted_jacobi", "cutoff_A": 3.0},
        "chemical": {"kind": "explicit"}},
        "tensor_product": {"kind": "tagged", "tag_counts_per_rank": {2: [0, 1, 2]}},
        "catalogue": {"ranks": [2], "nmax_per_rank": {2: 2}, "lmax_per_rank": {2: 1},
            "source_block_partitions_by_rank": {2: [[2], [1, 1]]},
            "angular_patterns_by_rank": {2: [[0, 0], [1, 1]]}}}
    runtime = {"evaluator": "reference", "neighbors": "auto", "cache": {"mode": "auto"},
               "dtype": "float64", "device": "cpu"}
    return config, representation, runtime


def _atoms():
    return Atoms("H3", positions=[[0, 0, 0], [.8, .2, .1], [.1, 1.1, .3]], cell=[7, 7, 7], pbc=True)


def test_configured_cold_warm_and_supplied_artifact_skip_full_replay(monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("YE3T_CACHE_VERIFY", "hash")
    def forbidden(*args, **kwargs):
        pytest.fail("Normal configured tagged construction entered independent proof replay")
    monkeypatch.setattr(general, "_replay_general_artifact", forbidden)
    monkeypatch.setattr("ye3t_methods.atomistic.tagged_cauchy_image._validate_forward_adjoint", forbidden)
    config, representation, runtime = _inputs()
    cold = Basis.from_config(config, representation=representation, runtime=runtime)
    expected = cold.create(_atoms())
    compiled = cold._descriptor.metadata["tagged_cauchy_image_compiled"]
    assert cold._descriptor.metadata["tagged_cauchy_image_evaluator"].compiler_validation == "integrity"
    warm = Basis.from_config(config, representation=representation, runtime=runtime)
    np.testing.assert_allclose(warm.create(_atoms()), expected, atol=1e-12, rtol=1e-12)
    supplied = Basis.from_config(config, representation=representation, runtime=runtime,
        compiled_cauchy_artifact=compiled.to_dict())
    np.testing.assert_allclose(supplied.create(_atoms()), expected, atol=1e-12, rtol=1e-12)
    monkeypatch.setenv("YE3T_CACHE_VERIFY", "full")
    with pytest.raises(pytest.fail.Exception, match="independent proof replay"):
        Basis.from_config(config, representation=representation, runtime=runtime,
            compiled_cauchy_artifact=compiled.to_dict()).create(_atoms())


def test_single_rank_limit_route_preserves_source_and_applies_actual_restrictions(monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("YE3T_CACHE_VERIFY", "hash")
    old_config, old_representation, runtime = _inputs(legacy=True)
    legacy = Basis.from_config(old_config, representation=old_representation, runtime=runtime)
    old_values = legacy.create(_atoms())
    config, representation, runtime = _inputs()
    general_basis = Basis.from_config(config, representation=representation, runtime=runtime)
    np.testing.assert_allclose(general_basis.create(_atoms()), old_values, atol=1e-12, rtol=1e-12)
    old = legacy._descriptor.metadata["tagged_cauchy_image_compiled"]
    current = general_basis._descriptor.metadata["tagged_cauchy_image_compiled"]
    assert old.plan.report.request["angular_basis_backend"] == current.plan.report.request["angular_basis_backend"] == "exact_weight_space_v1"
    assert old.payload["source_product_algebra"] == current.payload["source_product_algebra"]
    assert old.payload["image_rows"] == current.payload["image_rows"]
    config, representation, runtime = _inputs(restricted=True)
    limited = Basis.from_config(config, representation=representation, runtime=runtime)
    limited.create(_atoms())
    actual = limited._descriptor.metadata["tagged_cauchy_image_compiled"]
    assert actual.plan.report.request["catalogue"]["eta_max_per_rank"] == {"2": 1}
    assert actual.plan.report.request["catalogue"]["retained_max_per_rank"] == {"2": 1}
    assert all(row["tag_count"] <= 1 for row in actual.payload["raw_labels"])
    assert all(len({(channel["neighbor_species"], channel["radial_channel"])
                    for channel in component["request"]["channels"]}) == 1
               for component in actual.plan.report.resource_report["components"])
    assert len(limited.labels) < len(general_basis.labels)


def test_rank_eight_public_explicit_phi_cluster_uses_trusted_numeric_constructor(monkeypatch):
    import ye3t.global_coupler as global_coupler
    from ye3t.representations import numeric_subduction as reference
    def forbidden(*args, **kwargs):
        pytest.fail("Public typed numeric construction entered a generic solver")
    monkeypatch.setattr(reference, "numeric_subduction_nullspace", forbidden)
    calls = []
    construct = global_coupler._build_cached_young_subgroup_specht_coupling
    def canonical(*args, **kwargs):
        assert not kwargs.get("compare_exact_projector", False)
        result = construct(*args, **kwargs)
        calls.append(result.numeric_validation_report)
        return result
    monkeypatch.setattr(global_coupler, "_build_cached_young_subgroup_specht_coupling", canonical)
    example = Path(__file__).resolve().parents[1] / "examples/advanced/explicit_phi_cluster.py"
    result = runpy.run_path(str(example))
    assert tuple(result["cluster"].shape) == (1, 14, 5)
    assert np.isfinite(np.asarray(result["cluster"])).all()
    assert calls and all(row["backend"] == "canonical_numeric_split" and row["performed"] is False for row in calls)
