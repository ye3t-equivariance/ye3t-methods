"""Position derivatives from Basis.create for every per-atom descriptor family.

Every family is checked on CPU-only backends against central finite
differences of Basis.create, the translation sum rule, the center sum,
rotation and inversion covariance and atom relabeling, on a skewed periodic
cell whose cutoff sphere contains periodic self-images.
"""
import numpy as np
import pytest
import torch
from ase import Atoms

from ye3t import YE3TRepresentation
from ye3t.core.rotation import wigner_D_numeric
from ye3t.core.tesseral import real_tesseral_to_complex_multiplet
from ye3t_methods import Basis


ROTATION = (np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
            @ np.array([[1.0, 0.0, 0.0], [0.0, np.cos(0.4), -np.sin(0.4)], [0.0, np.sin(0.4), np.cos(0.4)]]))
ORDER = np.array([2, 0, 3, 1])


@pytest.fixture(autouse=True)
def _isolated_compiler_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))


def _representation(ranks, eta, lmax, L=0):
    return YE3TRepresentation.from_config({
        "group": "O3", "ranks": list(ranks),
        "parent": {"young_lambda": "(N)", "L": L, "parity": "even" if L % 2 == 0 else "odd"},
        "factorization": "cauchy", "subspace": "full",
        "uncoupled_factor_inputs": {
            "eta_count_per_rank": {rank: eta for rank in ranks},
            "l_max_per_rank": {rank: lmax for rank in ranks}},
        "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}},
    })


DENSITY_RADIAL = {"family": "pace_chebexp_cos", "cutoff_A": 4.2, "cutoff_width_A": 0.01, "lambda": 0.8}
TAGGED_RADIAL = {"family": "shifted_jacobi", "cutoff_A": 4.2}
CPU_RUNTIME = {"evaluator": "torch", "neighbors": "ase", "cache": {"mode": "auto"}, "dtype": "float64", "device": "cpu"}


def _density(species, ranks=(1, 2, 3), L=0):
    partitions = {rank: [[rank]] for rank in ranks}
    if L % 2:
        partitions = {rank: ([[1]] if rank == 1 else [[1] * rank]) for rank in ranks}
    config = {
        "single_factors": {"species": list(species), "radial": dict(DENSITY_RADIAL), "chemical": {"kind": "explicit"}},
        "tensor_product": {"kind": "density"},
        "catalogue": {
            "ranks": list(ranks),
            "nmax_per_rank": {rank: 2 for rank in ranks},
            "lmax_per_rank": {rank: (0 if rank == 1 and L == 0 else 1) for rank in ranks},
            "source_block_partitions_by_rank": partitions,
        },
    }
    return Basis.from_config(config, representation=_representation(ranks, 2, 1, L), runtime=dict(CPU_RUNTIME))


def _shell(species, ranks=(1, 2, 3)):
    config = {
        "single_factors": {
            "species": list(species),
            "chemical": {"kind": "explicit"},
            "radial": {
                "family": "shell_filtered_chebyshev_c2_v1",
                "cutoff_A": 4.2,
                "shells": {"kind": "softmax_gaussian", "centers": [0.45, 0.8], "width": 0.2},
                "orthogonalization": {"scope": "joint_source", "factorization": "cholesky"},
            },
        },
        "tensor_product": {"kind": "shell_density"},
        "catalogue": {"ranks": list(ranks), "nmax_per_rank": {rank: 1 for rank in ranks},
                      "lmax_per_rank": {rank: 1 for rank in ranks}, "max_source_blocks": 2},
    }
    runtime = {"device": "cpu", "dtype": "float64", "evaluator": "torch", "neighbors": "ase"}
    return Basis.from_config(config, representation=_representation(ranks, 1, 1), runtime=runtime)


def _tagged_catalogue(ranks):
    return {
        "ranks": list(ranks),
        "nmax_per_rank": {rank: 2 for rank in ranks},
        "lmax_per_rank": {rank: 1 for rank in ranks},
        "source_block_partitions_by_rank": {rank: [[rank]] for rank in ranks},
    }


def _tagged(species, ranks=(1, 2)):
    config = {
        "single_factors": {"species": list(species), "radial": dict(TAGGED_RADIAL), "chemical": {"kind": "explicit"}},
        "tensor_product": {"kind": "tagged", "tag_counts_per_rank": {rank: [rank] for rank in ranks}},
        "catalogue": _tagged_catalogue(ranks),
    }
    runtime = dict(CPU_RUNTIME, evaluator="reference", neighbors="auto")
    return Basis.from_config(config, representation=_representation(ranks, 2, 1), runtime=runtime)


def _tagged_carriers(species):
    config = {
        "single_factors": {"species": list(species), "radial": dict(TAGGED_RADIAL), "chemical": {"kind": "explicit"}},
        "tensor_product": {"kind": "tagged", "tag_counts_per_rank": {1: [0, 1], 2: [0, 2]}},
        "catalogue": {"ranks": [1, 2], "nmax_per_rank": {1: 2, 2: 2}, "lmax_per_rank": {1: 1, 2: 1},
                      "source_block_partitions_by_rank": {1: [[1]], 2: [[2], [1, 1]]}},
    }
    runtime = dict(CPU_RUNTIME, evaluator="reference", cache={"mode": "off"})
    return Basis.from_config(config, representation=_representation((1, 2), 2, 1, L=1), runtime=runtime)


def _compact_density(species, tmp_path):
    # Compact constructor: soft-neighbor normalized atomic base, library defaults.
    return Basis(elements=list(species), source="density", cutoff=4.2, max_rank=2, nmax=2, lmax=1,
                 descriptor_cache_dir=tmp_path / "density")


def _combined(species, tmp_path):
    tagged = Basis(
        elements=list(species), source="tagged_cauchy_image", cutoff=4.0,
        rank=2, tag_counts=(0, 2), nmax_per_rank={2: 1}, lmax_per_rank={2: 1},
        source_block_partitions_by_rank={2: ((2,),)}, max_records_per_rank=6,
        max_features_per_rank=8, backend="reference", compiled_cache_dir=tmp_path / "tagged",
        compiler_validation="full")
    return Basis.combine({"ordinary": _compact_density(species, tmp_path), "tagged": tagged})


def _cell(species):
    # Two lattice vectors are shorter than the 4.2 Angstrom cutoff.
    cell = np.array([[4.0, 0.0, 0.0], [1.1, 3.9, 0.0], [0.6, 0.9, 4.1]])
    fractions = np.array([[0.02, 0.01, 0.0], [0.51, 0.48, 0.03], [0.24, 0.73, 0.52], [0.77, 0.26, 0.47]])
    return Atoms([species[index % len(species)] for index in range(len(fractions))],
                 scaled_positions=fractions, cell=cell, pbc=True)


def _transformed(atoms, matrix):
    moved = atoms.copy()
    moved.set_cell(atoms.cell.array @ matrix.T, scale_atoms=False)
    moved.positions = atoms.positions @ matrix.T
    return moved


def _finite_difference(basis, atoms, atom, axis, step=1e-5):
    plus, minus = atoms.copy(), atoms.copy()
    plus.positions[atom, axis] += step
    minus.positions[atom, axis] -= step
    return (basis.create(plus) - basis.create(minus)) / (2 * step)


def _check(basis, atoms, L=0):
    """Shared battery; returns (values, jacobian)."""
    values = basis.create(atoms)
    full_values, jacobian = basis.create(atoms, derivatives="full")
    summed_values, summed = basis.create(atoms, derivatives="summed")
    count = len(atoms)
    value_shape = values.shape[1:]
    np.testing.assert_allclose(full_values, values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(summed_values, values, rtol=1e-12, atol=1e-12)
    assert jacobian.shape == (count,) + value_shape + (count, 3)
    assert summed.shape == value_shape + (count, 3)
    np.testing.assert_array_equal(basis.create(atoms, derivatives=True)[1], jacobian)
    scale = max(1.0, float(np.abs(jacobian).max()))
    atom_axis = 1 + len(value_shape)
    np.testing.assert_allclose(summed, jacobian.sum(axis=0), rtol=1e-12, atol=1e-12 * scale)
    np.testing.assert_allclose(jacobian.sum(axis=atom_axis), 0.0, atol=1e-11 * scale)
    for atom, axis in ((0, 0), (1, 2), (count - 1, 1)):
        np.testing.assert_allclose(jacobian[..., atom, axis], _finite_difference(basis, atoms, atom, axis),
                                   rtol=2e-6, atol=2e-7 * scale)
    rotated_values, rotated = basis.create(_transformed(atoms, ROTATION), derivatives="full")
    if L == 0:
        np.testing.assert_allclose(rotated_values, values, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(rotated, jacobian @ ROTATION.T, rtol=1e-8, atol=1e-9 * scale)
    else:
        wigner = wigner_D_numeric(L, ROTATION)
        moved = np.moveaxis(jacobian, 2, -1)
        moved_rotated = np.moveaxis(rotated, 2, -1)
        complex_jacobian = real_tesseral_to_complex_multiplet(torch.as_tensor(moved), L).numpy()
        complex_rotated = real_tesseral_to_complex_multiplet(torch.as_tensor(moved_rotated), L).numpy()
        expected = np.einsum("ifayn,mn,xy->ifaxm", complex_jacobian, wigner, ROTATION)
        np.testing.assert_allclose(complex_rotated, expected, rtol=1e-8, atol=1e-9 * scale)
    parity = (-1) ** L
    inverted_values, inverted = basis.create(_transformed(atoms, -np.eye(3)), derivatives="full")
    np.testing.assert_allclose(inverted_values, parity * values, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(inverted, -parity * jacobian, rtol=1e-8, atol=1e-9 * scale)
    relabeled_values, relabeled = basis.create(atoms[ORDER], derivatives="full")
    np.testing.assert_allclose(relabeled_values, values[ORDER], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(relabeled, np.take(jacobian[ORDER], ORDER, axis=atom_axis),
                               rtol=1e-9, atol=1e-10 * scale)
    many = basis.create_many([atoms, atoms[ORDER]], derivatives="summed")
    np.testing.assert_allclose(many[0][1], summed, rtol=1e-12, atol=1e-12 * scale)
    return values, jacobian


def _central_species(label):
    channels = label.as_dict()["one_factor_channels"]
    centers = {channel["eta"]["central_species"] for channel in channels}
    assert len(centers) == 1
    return centers.pop()


def test_cell_contains_periodic_self_images():
    from ase.neighborlist import neighbor_list

    first, second, shifts = neighbor_list("ijS", _cell(["Fe"]), 4.2)
    assert np.any((first == second) & np.any(shifts != 0, axis=1))


def test_single_species_density():
    _check(_density(["Fe"]), _cell(["Fe"]))


def test_multispecies_density_keeps_exact_center_blocks():
    species = ["Fe", "Cr", "Si", "V"]
    basis = _density(species, ranks=(1, 2))
    atoms = _cell(species)
    values, jacobian = _check(basis, atoms)
    centers = [_central_species(label) for label in basis.labels]
    for index, symbol in enumerate(atoms.get_chemical_symbols()):
        other = [column for column, center in enumerate(centers) if center != symbol]
        assert other
        assert np.all(values[index, other] == 0.0)
        assert np.all(jacobian[index, other] == 0.0)


def test_density_multiplets():
    _check(_density(["Fe", "Cr"], ranks=(1, 2), L=1), _cell(["Fe", "Cr"]), L=1)


def test_shell_density_and_its_force_rows():
    species = ["Fe", "Cr"]
    basis = _shell(species)
    atoms = _cell(species)
    _check(basis, atoms)
    from ye3t_methods.shell_linear import shell_geometry

    rows = shell_geometry(basis, atoms, derivatives=True)["forces"]
    features = len(basis.labels)
    summed = basis.create(atoms, derivatives="summed")[1]
    species_sum = sum(rows[:, block * features:(block + 1) * features] for block in range(len(species)))
    np.testing.assert_allclose(-summed.reshape(features, -1).T, species_sum, rtol=1e-10, atol=1e-12)


def test_reference_tagged_scalar_route():
    _check(_tagged(["Fe", "Cr"]), _cell(["Fe", "Cr"]))


def test_compact_soft_neighbor_density(tmp_path):
    _check(_compact_density(["Fe", "Cr"], tmp_path), _cell(["Fe", "Cr"]))


def test_combined_basis_concatenates_components(tmp_path):
    species = ["Cr", "Fe"]  # tagged components order species lexically; combine needs one map
    basis = _combined(species, tmp_path)
    atoms = _cell(species)
    values, jacobian = _check(basis, atoms)
    offset = 0
    for component in basis._components.values():
        width = len(component.labels)
        component_values, component_jacobian = component.create(atoms, derivatives="full")
        np.testing.assert_array_equal(values[:, offset:offset + width], component_values)
        np.testing.assert_array_equal(jacobian[:, offset:offset + width], component_jacobian)
        offset += width
    assert offset == values.shape[1]


def test_tagged_carrier_multiplets():
    basis = _tagged_carriers(["Cr", "Fe"])
    assert basis.create(_cell(["Cr", "Fe"])).shape[2] == 3
    _check(basis, _cell(["Cr", "Fe"]), L=1)


def test_tagged_basis_without_evaluator_raises_the_values_error():
    basis = _tagged(["Cr", "Fe"])
    atoms = _cell(["Cr", "Fe"])
    basis.create(atoms)
    basis._descriptor = None
    with pytest.raises(RuntimeError, match="construct a Basis"):
        basis.create(atoms, derivatives=True)


def test_isolated_atom_has_zero_derivatives():
    basis = _density(["Fe"])
    atom = Atoms("Fe", positions=[[0.0, 0.0, 0.0]], cell=[9.0, 9.0, 9.0], pbc=False)
    values, jacobian = basis.create(atom, derivatives="full")
    assert jacobian.shape == (1, values.shape[1], 1, 3)
    assert np.all(jacobian == 0.0)


def test_invalid_derivative_requests():
    basis = _density(["Fe"])
    with pytest.raises(ValueError, match="derivatives must be"):
        basis.create(_cell(["Fe"]), derivatives="partial")
