"""Native batched design rows retain species columns and physical derivatives."""
from copy import deepcopy

import numpy as np
import pytest

from test_shell_linear import config, basis_from, atoms_fixture
from ye3t_methods.shell_linear import shell_geometry


def test_shell_calculator_only_requests_needed_derivatives(monkeypatch):
    import importlib
    from types import SimpleNamespace

    module = importlib.import_module(shell_geometry.__module__)
    basis = basis_from(config())
    beta = np.random.default_rng(31).normal(size=len(basis.labels))*.01
    atoms = atoms_fixture()
    expected = shell_geometry(basis, atoms, True, True, coefficients=beta)
    calls = []
    def observed(basis, atoms, forces=False, stress=False, **kwargs):
        calls.append((forces, stress))
        return shell_geometry(basis, atoms, forces, stress, **kwargs)
    monkeypatch.setattr(module, "shell_geometry", observed)
    model = SimpleNamespace(basis=basis, _fitted={"beta": beta}, reference_energies={})
    atoms.calc = module._ShellLinearCalculator(model)
    np.testing.assert_allclose(atoms.get_potential_energy(), expected["energy"][0], atol=1e-12)
    assert calls == [(False, False)] and "forces" not in atoms.calc.results
    np.testing.assert_allclose(atoms.get_forces(), expected["forces"].reshape(-1, 3), atol=1e-12)
    assert calls[-1] == (True, False)
    atoms.get_potential_energy()
    assert len(calls) == 2
    np.testing.assert_allclose(atoms.get_stress(), expected["stress"][:, 0], atol=1e-12)
    assert calls[-1] == (False, True)
    atoms.positions[0, 0] += .01
    expected_energy = shell_geometry(basis, atoms, coefficients=beta)["energy"][0]
    np.testing.assert_allclose(atoms.get_potential_energy(), expected_energy, atol=1e-12)
    assert calls[-1] == (False, False) and len(calls) == 4


@pytest.mark.parametrize("forces,stress", [(True, False), (False, True), (True, True)])
def test_batched_multispecies_rows_match_column_reference(forces, stress):
    cfg = config(ranks=(1, 2))
    cfg["basis"]["single_factors"]["species"] = ["Ni", "Cu"]
    native = basis_from(cfg)
    reference_config = deepcopy(cfg)
    reference_config["runtime"]["evaluator"] = "torch"
    reference = basis_from(reference_config)
    atoms = atoms_fixture()
    atoms[1].symbol = "Cu"
    atoms[3].symbol = "Cu"
    expected = shell_geometry(reference, atoms, forces, stress)
    actual = shell_geometry(native, atoms, forces, stress)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=3e-10, atol=1e-12)
    coefficients = np.random.default_rng(13).normal(size=len(actual["energy"]))
    contracted = shell_geometry(native, atoms, forces, stress, coefficients)
    for key in ("energy", "forces", "stress"):
        if key in actual:
            np.testing.assert_allclose(actual[key] @ coefficients,
                contracted[key].reshape(-1), rtol=3e-10, atol=1e-12)


@pytest.mark.parametrize("periodic", [False, True])
def test_edge_chain_rule_empty_neighbors_and_periodic_self_images(periodic):
    from ase import Atoms

    cfg = config(ranks=(1, 2, 3, 4))
    native = basis_from(cfg)
    reference_cfg = deepcopy(cfg)
    reference_cfg["runtime"]["evaluator"] = "torch"
    reference = basis_from(reference_cfg)
    atoms = Atoms("Ni", positions=[[.13, .21, .37]], cell=[2.7, 2.9, 3.1], pbc=periodic)
    actual = shell_geometry(native, atoms, True, True)
    expected = shell_geometry(reference, atoms, True, True)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=3e-10, atol=1e-12)
    np.testing.assert_allclose(actual["forces"], 0, atol=1e-13)
    if periodic:
        assert np.max(np.abs(actual["stress"])) > 1e-8
        h = 1e-5
        plus, minus = atoms.copy(), atoms.copy()
        strain = np.diag([h, 0, 0])
        plus.set_cell(atoms.cell.array @ (np.eye(3)+strain), scale_atoms=True)
        minus.set_cell(atoms.cell.array @ (np.eye(3)-strain), scale_atoms=True)
        expected_stress = (shell_geometry(native, plus)["energy"]
                           - shell_geometry(native, minus)["energy"])/(2*h*atoms.get_volume())
        np.testing.assert_allclose(actual["stress"][0], expected_stress, rtol=3e-6, atol=2e-8)
    else:
        np.testing.assert_array_equal(actual["stress"], 0)


def test_grouped_chain_preserves_shuffled_edges_and_species(monkeypatch):
    import ye3t_methods.shell_linear as implementation

    cfg = config(ranks=(1, 2, 3, 4))
    cfg['basis']['single_factors']['species'] = ['Ni', 'Cu']
    basis = basis_from(cfg)
    atoms = atoms_fixture()
    atoms[1].symbol = 'Cu'
    baseline = shell_geometry(basis, atoms, True, True)
    original = implementation.neighbor_list

    def shuffled_neighbors(*args, **kwargs):
        rows = original(*args, **kwargs)
        order = np.random.default_rng(832).permutation(len(rows[0]))
        return tuple(row[order] for row in rows)

    monkeypatch.setattr(implementation, 'neighbor_list', shuffled_neighbors)
    actual = shell_geometry(basis, atoms, True, True)
    reference_cfg = deepcopy(cfg)
    reference_cfg['runtime']['evaluator'] = 'torch'
    expected = shell_geometry(basis_from(reference_cfg), atoms, True, True)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=3e-10, atol=1e-12)
        np.testing.assert_allclose(actual[key], baseline[key], rtol=3e-10, atol=1e-12)


def test_gradient_chunks_preserve_species_columns_and_refresh_changed_tables():
    import torch

    cfg = config(ranks=(1, 2))
    cfg["basis"]["single_factors"]["species"] = ["Ni", "Cu"]
    cfg["basis"]["catalogue"].update(nmax_per_rank={1: 1, 2: 1}, lmax_per_rank={1: 0, 2: 0})
    basis = basis_from(cfg)
    atoms = atoms_fixture()
    first = shell_geometry(basis, atoms, True, True)
    program = basis._descriptor.programs["0"]
    cached = program._shell_gradient_chunks
    assert cached is not None
    width = program.schedule["output_dimension"]
    assert any(len(torch.unique(selected % width)) < len(selected)
               for selected, _, _, _ in cached[3])
    # The Cu columns remain present and zero when this structure contains Ni only.
    np.testing.assert_array_equal(first["energy"][width:], 0)
    atoms[1].symbol = "Cu"
    atoms.positions[0] += [.01, -.02, .03]
    actual = shell_geometry(basis, atoms, True, True)
    assert program._shell_gradient_chunks is cached
    reference_cfg = deepcopy(cfg)
    reference_cfg["runtime"]["evaluator"] = "torch"
    expected = shell_geometry(basis_from(reference_cfg), atoms, True, True)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=3e-10, atol=1e-12)
    with torch.no_grad():
        program.coefficient_values.copy_(program.coefficient_values.clone())
    repeated = shell_geometry(basis, atoms, True, True)
    assert program._shell_gradient_chunks is not cached
    cached = program._shell_gradient_chunks
    program.coefficient_values = program.coefficient_values.clone()
    replaced = shell_geometry(basis, atoms, True, True)
    assert program._shell_gradient_chunks is not cached
    for key in expected:
        np.testing.assert_array_equal(repeated[key], actual[key])
        np.testing.assert_array_equal(replaced[key], actual[key])


@pytest.mark.parametrize("angular_cap", [1, 2, 4])
def test_edge_factor_derivatives_are_pointwise_and_reusable(angular_cap):
    import torch

    cfg = config(ranks=(1, 2))
    cfg["representation"]["uncoupled_factor_inputs"]["l_max_per_rank"] = {1: angular_cap, 2: angular_cap}
    cfg["basis"]["catalogue"]["lmax_per_rank"] = {1: angular_cap, 2: angular_cap}
    basis = basis_from(cfg)
    len(basis.labels)
    source = basis._descriptor
    vectors = torch.tensor([[1.2, .4, .3], [-.7, 1.5, .4], [.4, .8, 1.7]],
                           dtype=torch.float64, requires_grad=True)
    types = torch.zeros(4, dtype=torch.long)
    edges = torch.tensor([[0, 0, 1], [1, 2, 3]])
    source._shell_transforms.clear()
    jacobian = source.edge_factor_derivatives(vectors, types, edges, 4)
    weights = torch.linspace(-.2, .3, jacobian.shape[1], dtype=vectors.dtype)
    value = source.geometry_values(vectors, types, edges, 4)[0] @ weights
    reference = torch.autograd.grad(value.sum(), vectors, create_graph=True)[0]
    actual = torch.einsum("epx,p->ex", jacobian, weights)
    torch.testing.assert_close(actual, reference, rtol=3e-10, atol=1e-12)
    # Forward differentiation must not detach position dependence or contaminate
    # cached radial transforms. A repeated call and a Hessian-vector probe check both.
    repeated = source.edge_factor_derivatives(vectors, types, edges, 4)
    torch.testing.assert_close(repeated, jacobian)
    hessian = torch.autograd.grad(actual.square().sum(), vectors)[0]
    expected = torch.autograd.grad(reference.square().sum(), vectors)[0]
    torch.testing.assert_close(hessian, expected, rtol=3e-9, atol=1e-11)
    changed = vectors.detach().clone()
    changed[1] += .02
    changed_values = source.geometry_values(changed, types, edges, 4)[0]
    original_values = source.geometry_values(vectors.detach(), types, edges, 4)[0]
    torch.testing.assert_close(changed_values[[0, 2]], original_values[[0, 2]], rtol=0, atol=0)
