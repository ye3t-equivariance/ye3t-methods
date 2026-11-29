"""Canonical stored coefficients export to the existing native YACE runtime."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress

from ye3t import YE3TRepresentation, couplings
from ye3t_methods.linear import Basis, LinearModel
from ye3t_methods.config import preset_config
from ye3t_methods.ace.linear_ace import (
    LinearACEScalarModelBundle, _bundle_to_yace_functions,
)
from ye3t_methods.ace.yace import read_yace


def _frame():
    return Atoms("Ni4", positions=[[.1, .2, .3], [1.7, .4, .6],
        [.3, 2., .7], [.8, .5, 2.1]], cell=[6., 6.2, 6.4], pbc=True)


def _basis(layout="factorized"):
    config = preset_config("density", species=["Ni"], cutoff_A=4.8)
    config["basis"]["single_factors"]["radial"] = dict(family="pace_chebexp_cos",
        cutoff_A=4.8, cutoff_width_A=.8, **{"lambda": 1.})
    config["representation"].update(ranks=[1, 2, 4], uncoupled_factor_inputs={
        "eta_max_per_rank": {1: 1, 2: 1, 4: 1}, "l_max_per_rank": {1: 0, 2: 2, 4: 2}})
    config["basis"]["catalogue"] = dict(nmax_per_rank={1: 1, 2: 1, 4: 1},
        source_block_partitions_by_rank={1: [[1]], 2: [[2]], 4: [[4], [2, 2]]})
    config["runtime"].update(evaluator="torch", device="cpu", cache={"mode": "off"},
        construction={"backend": "python", "coefficient_layout": layout})
    return Basis.from_config(config["basis"], representation=
        YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])


def _model(basis):
    values = basis.create(_frame())
    descriptor = basis._descriptor
    beta = np.linspace(.01, .02, len(basis.labels))/np.maximum(np.abs(values).max(0), 1.)
    model = LinearModel(basis, reference_energies={"Ni": -4.})
    model._fitted = LinearACEScalarModelBundle(settings=descriptor.settings,
        site_basis_config=descriptor.site_basis_config,
        descriptor_specs=descriptor.descriptor_specs, weight=beta, bias=.125,
        basis_mode="exact", fit_method="synthetic_fixture", fit_metadata={
            "reference_energy_targets": dict(enabled=True, reference_energies={"Ni": -4.})})
    return model


def test_frozen_export_matches_expanded_canonical_coefficients(tmp_path, monkeypatch):
    from ye3t.couplings import canonical_ace
    from ye3t.core import couplings as core_couplings

    factorized, expanded = _model(_basis()), _model(_basis("expanded"))
    assert len(factorized.labels) == 11
    np.testing.assert_allclose(factorized._fitted.weight, expanded._fitted.weight,
                               rtol=1e-12, atol=1e-14)
    expected = read_yace(expanded.export_lammps(tmp_path / "expanded.yace"),
                         compatibility="lammps_pace_linear_v1")

    def forbidden(*args, **kwargs):
        raise AssertionError("Stored-map export reconstructed elementary coefficients.")

    monkeypatch.setattr(canonical_ace, "_block_components", forbidden)
    monkeypatch.setattr(canonical_ace, "_block_monomial_components", forbidden)
    monkeypatch.setattr(core_couplings, "_factorized_schedule_from_structured_labels", forbidden)
    actual = read_yace(factorized.export_lammps(tmp_path / "factorized.yace"),
                       compatibility="lammps_pace_linear_v1")
    assert actual["E0"] == expected["E0"] == [-3.875]
    assert len(actual["functions"][0]) == len(expected["functions"][0]) == 11
    for left, right in zip(actual["functions"][0], expected["functions"][0]):
        for key in ("mu0", "rank", "ndensity", "num_ms_combs", "mus", "ns", "ls", "ms_combs"):
            assert getattr(left, key) == getattr(right, key)
        np.testing.assert_allclose(left.ctildes, right.ctildes, rtol=2e-12, atol=2e-13)


def test_frozen_export_rejects_mismatched_repeated_channel():
    model = _model(_basis())
    spec = next(row for row in model._fitted.descriptor_specs if row.rank == 4
                and len(row.coefficient_plan["blocks"]) == 1)
    channels = list(spec.channels)
    original = channels[-1]
    channel = {key: getattr(original, key) for key in
        ("mu0", "mu", "kappa0", "kappa", "n", "l", "m", "l_aux", "m_aux", "eta")}
    channels[-1] = type(original)(**{**channel, "n": original.n + 1})
    changed = type(spec)(spec.key, spec.label, tuple(channels), (), (), spec.L_R, spec.M_R,
                         coefficient_plan=spec.coefficient_plan)
    with pytest.raises(ValueError, match="same complete channel"):
        _bundle_to_yace_functions(SimpleNamespace(weight=[1.], descriptor_specs=[changed],
                                                  site_basis_config=model._fitted.site_basis_config))


def test_public_native_fit_replay_symmetry_and_constructor_isolation(tmp_path, monkeypatch):
    library = os.environ.get("YE3T_TAGGED_C_API_LIBRARY")
    if not library or not os.path.isfile(library):
        pytest.skip("requires the native YACE C API via YE3T_TAGGED_C_API_LIBRARY")
    from ye3t.couplings import canonical_ace
    from ye3t.core import couplings as core_couplings

    truth = _model(_basis())
    frames = []
    for shift in (0., .04, -.06):
        atoms = _frame()
        atoms.positions[1] += [shift, -.3*shift, .2*shift]
        atoms.calc = truth.ase_calculator(evaluator="torch", device="cpu")
        atoms.info["energy"] = atoms.get_potential_energy()
        atoms.new_array("forces", atoms.get_forces())
        atoms.info["stress"] = atoms.get_stress()
        atoms.calc = None
        frames.append(atoms)
    fitted = LinearModel(truth.basis, reference_energies={"Ni": -4.}).fit(frames,
        regularization=1e-12, force_weight=1., stress_weight=1., fit_E0=True)
    weights = np.asarray(fitted._fitted.weight).copy()
    expected_frame = frames[0].copy()
    expected_frame.calc = fitted.ase_calculator(evaluator="torch", device="cpu")
    energy, forces, stress = (expected_frame.get_potential_energy(),
        expected_frame.get_forces(), expected_frame.get_stress())
    np.testing.assert_allclose(energy, frames[0].info["energy"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(forces, frames[0].arrays["forces"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(stress, frames[0].info["stress"], atol=2e-6, rtol=0)
    path = fitted.write(tmp_path / "fitted.pt")
    original_compile = couplings.compile_ace_coordinate
    calls = []

    def stored_only(*args, **kwargs):
        assert kwargs.get("coefficient_plan") is not None
        calls.append(1)
        return original_compile(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("Frozen model replay reconstructed coupling coefficients.")

    monkeypatch.setattr(couplings, "compile_ace_coordinate", stored_only)
    monkeypatch.setattr(canonical_ace, "_block_components", forbidden)
    monkeypatch.setattr(canonical_ace, "_block_monomial_components", forbidden)
    monkeypatch.setattr(core_couplings, "_factorized_schedule_from_structured_labels", forbidden)
    restored = LinearModel.read(path)
    assert not calls
    np.testing.assert_array_equal(restored._fitted.weight, weights)
    restored.export_lammps(tmp_path / "fitted.yace")
    calculator = restored.ase_calculator(evaluator="native_cpu", native_library=library,
                                        neighbors="ase")
    assert calls and calculator.native_runtime.neighbors == "ase"
    monkeypatch.setattr(couplings, "compile_ace_coordinate", forbidden)
    monkeypatch.setattr(canonical_ace, "_stable_hash", forbidden)
    try:
        probe = frames[0].copy()
        probe.calc = calculator
        np.testing.assert_allclose(probe.get_potential_energy(), energy, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(probe.get_forces(), forces, atol=1e-8, rtol=1e-9)
        np.testing.assert_allclose(probe.get_stress(), stress, atol=1e-9, rtol=1e-9)
        order = [2, 0, 3, 1]
        reordered = probe[order]
        reordered.positions += [.3, -.2, .4]
        reordered.calc = calculator
        np.testing.assert_allclose(reordered.get_potential_energy(), energy, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(reordered.get_forces(), forces[order], atol=1e-8, rtol=1e-9)
        angle = .47
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                             [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        rotated = probe.copy()
        rotated.positions = probe.positions@rotation.T
        rotated.set_cell(probe.cell.array@rotation.T)
        rotated.calc = calculator
        np.testing.assert_allclose(rotated.get_potential_energy(), energy, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(rotated.get_forces(), forces@rotation.T, atol=1e-8, rtol=1e-9)
        expected_stress = full_3x3_to_voigt_6_stress(rotation@voigt_6_to_full_3x3_stress(stress)@rotation.T)
        np.testing.assert_allclose(rotated.get_stress(), expected_stress, atol=1e-9, rtol=1e-9)
        inverted = probe.copy()
        inverted.positions *= -1
        inverted.calc = calculator
        np.testing.assert_allclose(inverted.get_potential_energy(), energy, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(inverted.get_forces(), -forces, atol=1e-8, rtol=1e-9)
        isolated = Atoms("Ni", positions=[[0., 0., 0.]], cell=[12., 12., 12.], pbc=True)
        isolated.calc = calculator
        np.testing.assert_allclose(isolated.get_potential_energy(),
            restored._fitted.bias+restored.reference_energies["Ni"], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(isolated.get_forces(), np.zeros((1, 3)))
    finally:
        calculator.close()
