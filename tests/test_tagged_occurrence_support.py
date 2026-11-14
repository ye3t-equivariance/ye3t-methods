"""Exact empty-assignment zeros, independent of fitted weights or tolerance."""
from copy import deepcopy

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from ye3t_methods import LinearModel
from ye3t_methods.atomistic.tagged_cauchy_image import (
    TaggedCauchyImageEvaluator, tagged_cauchy_source_plan,
)
from ye3t_methods.linear_fitting import _scalar_geometry_row
from test_linear_pair_config import config, build, atoms_fixture


def four_atoms():
    return Atoms('HOHO', positions=[[.1,.3,.2], [1.3,.6,.5], [.4,1.8,.7], [2.3,1.3,2.1]],
        cell=[[5.1,.2,.1], [.1,5.3,.4], [.3,.1,5.2]], pbc=True)


@pytest.fixture(scope='module')
def basis():
    value = build(config())
    value.create(four_atoms())
    return value


@pytest.mark.parametrize('polynomial_backend', ['reference', 'native'])
def test_empty_assignment_values_and_derivatives(basis, polynomial_backend):
    atoms = four_atoms()
    original = basis._descriptor.metadata['tagged_cauchy_image_evaluator']
    if polynomial_backend == 'native':
        from ye3t.runtime.execution_plan import native_execution_plan_capabilities
        if not native_execution_plan_capabilities()['cpu']:
            pytest.skip('requires optional native polynomial extension')
    evaluator = TaggedCauchyImageEvaluator(original.compiled, original.source_plan, original.program,
        backend=polynomial_backend, compiler_validation='integrity')
    types = torch.tensor([evaluator.type_map[s] for s in atoms.get_chemical_symbols()])
    edges, _, values, derivatives = evaluator.materialize(
        torch.tensor(atoms.positions), types, cell=torch.tensor(atoms.cell.array), pbc=True)
    # Independently identified homogeneous catalogue coordinates from the
    # retained failure: rank-two scalar/vector and rank-four two-tag products.
    for centers, features in (((0, 2), (2, 4, 40)), ((1, 3), (3, 5))):
        for center in centers:
            for feature in features:
                assert values[center, feature] == 0
                assert torch.count_nonzero(derivatives[edges[0] == center, feature]) == 0
    rows = _scalar_geometry_row(basis, atoms, True, True)
    for column in (2, 4, 40, 56+3, 56+5):
        assert rows['energy'][column] == 0
        assert np.count_nonzero(rows['forces'][:, column]) == 0
        assert np.count_nonzero(rows['stress'][:, column]) == 0
    populated = basis.create(atoms_fixture())
    assert abs(populated[0, 2]) > 1e-4
    assert abs(populated[1, 3]) > 1e-4


def test_support_inventory_reuses_cache_without_coefficients(basis, tmp_path, monkeypatch):
    import ye3t.couplings as couplings
    from ye3t.couplings import tagged_cauchy_general as general
    compiled = basis._descriptor.metadata['tagged_cauchy_image_evaluator'].compiled
    monkeypatch.setenv('YE3T_CACHE_DIR', str(tmp_path))
    monkeypatch.setenv('YE3T_CACHE_MODE', 'auto')
    expected = compiled.occurrence_support()
    assert expected['species_order'] == ['H', 'O']
    assert expected['alternatives_per_feature'][2] == [[2, 0]]
    assert expected['alternatives_per_feature'][40] == [[2, 0]]  # N=4 needs s=2.
    def forbidden(*args, **kwargs):
        pytest.fail('Warm support metadata must not reconstruct roles or coefficients')
    monkeypatch.setattr(general, '_tag_species', forbidden)
    monkeypatch.setattr(couplings, 'compile', forbidden)
    assert compiled.occurrence_support() == expected


def test_empty_geometry_and_ordinary_density_are_not_overmasked(basis):
    evaluator = basis._descriptor.metadata['tagged_cauchy_image_evaluator']
    h = evaluator.type_map['H']
    empty, derivative = evaluator.evaluate_edge_list(torch.empty((2, 0), dtype=torch.long),
        torch.empty((0, 3), dtype=torch.float64), torch.empty(0, dtype=torch.long), 1,
        atom_types=torch.tensor([h]))
    assert torch.count_nonzero(empty) == 0
    assert derivative.shape == (0, evaluator.feature_count, 3)
    values, derivative = evaluator.evaluate_edge_list(torch.tensor([[0], [1]]),
        torch.tensor([[.8, 0., 0.]], dtype=torch.float64), torch.tensor([h]), 2,
        atom_types=torch.tensor([h, h]))
    assert values[0, 0] != 0  # Rank-one pooled density.
    assert values[0, 2] == 0  # Two distinct tags, same primitive.


@pytest.mark.parametrize('realization', ['shifted_jacobi_three_term_v1', 'legacy_expanded_power_horner_v1'])
def test_independent_distinct_pair_cutoff_reference(basis, realization):
    original = basis._descriptor.metadata['tagged_cauchy_image_evaluator']
    source = tagged_cauchy_source_plan(original.compiled, original.cutoff,
        real_program=original.program, numerical_realization=realization,
        pair_cutoffs=original.source_plan['pair_cutoffs_A'], compiler_validation='integrity')
    evaluator = TaggedCauchyImageEvaluator(original.compiled, source, original.program,
        backend='reference', compiler_validation='integrity')
    h = evaluator.type_map['H']
    for distances in ((.8,), (.8, 2.), (.8, 2.1), (.8, 1.1), (2.-1e-5, 2.-2e-5)):
        displacement = torch.tensor([[r, 0., 0.] for r in distances], dtype=torch.float64,
                                    requires_grad=True)
        # Two periodic images may share an atom index but remain distinct
        # occurrences. The edge list deliberately uses the same destination.
        edges = torch.tensor([[0]*len(distances), [1]*len(distances)])
        values, derivative = evaluator.evaluate_edge_list(edges, displacement,
            torch.full((len(distances),), h), 2, atom_types=torch.tensor([h, h]))
        radial = torch.stack([np.sqrt(105.)*torch.clamp(1.-r/2., min=0.)**2
                              for r in displacement[:, 0]])
        reference = sum((radial[j]*radial[k] for j in range(len(distances))
                         for k in range(len(distances)) if j != k), displacement.sum()*0.)
        expected_derivative = torch.autograd.grad(reference, displacement, retain_graph=True)[0]
        if sum(r < 2. for r in distances) < 2:
            assert values[0, 2] == 0
            assert torch.count_nonzero(derivative[:, 2]) == 0
        else:
            assert values[0, 2] != 0  # A genuine tiny feature must survive.
            np.testing.assert_allclose(values[0, 2].detach(), reference.detach(), atol=2e-15, rtol=1e-6)
            np.testing.assert_allclose(derivative[:, 2].detach(), expected_derivative.detach(), atol=5e-14, rtol=1e-5)
        auto = torch.autograd.grad(values[0, 2], displacement)[0]
        np.testing.assert_allclose(auto, derivative[:, 2].detach(), atol=5e-13, rtol=2e-10)


def test_original_four_atom_fit_and_native_reload(basis, tmp_path):
    atoms = four_atoms()
    rows = _scalar_geometry_row(basis, atoms, True, True)
    beta = np.random.default_rng(24).normal(size=rows['energy'].size)
    frames = []
    for seed in range(3):
        frame = atoms.copy()
        frame.rattle(stdev=.03, seed=seed)
        design = _scalar_geometry_row(basis, frame, True, True)
        frame.calc = SinglePointCalculator(frame, energy=float(design['energy'] @ beta),
            forces=(design['forces'] @ beta).reshape(-1, 3), stress=design['stress'] @ beta)
        frames.append(frame)
    model = LinearModel(basis).fit(frames, config=config())
    maximum = max(float(value.abs().max()) for value in model._fitted.beta_by_species.values())
    print('maximum fitted coefficient', maximum)
    assert maximum < 1e4
    path = model.write(tmp_path / 'four_atoms.json')
    for fitted in (model, LinearModel.read(path)):
        expected = None
        for backend in ('torch', 'native_cpu'):
            probe = atoms.copy()
            probe.calc = fitted.ase_calculator(evaluator=backend, neighbors='ase')
            actual = [probe.get_potential_energy(), probe.get_forces(), probe.get_stress()]
            if expected is None:
                expected = actual
            else:
                for value, reference in zip(actual, expected):
                    np.testing.assert_allclose(value, reference, rtol=2e-10, atol=2e-10)
            if backend == 'native_cpu':
                features = probe.calc.native_runtime.evaluate_atoms(atoms, return_features=True)[-1]
                assert features[0, 2] == features[2, 2] == 0
    native_cfg = deepcopy(config())
    native_cfg['runtime']['evaluator'] = 'native_cpu'
    native_basis = build(native_cfg)
    native_basis.create(atoms)
    native_rows = _scalar_geometry_row(native_basis, atoms, True, True)
    for name in rows:
        np.testing.assert_allclose(native_rows[name], rows[name], rtol=3e-12, atol=3e-12)
    assert native_rows['energy'][2] == 0
    assert np.count_nonzero(native_rows['forces'][:, 2]) == 0
    assert np.count_nonzero(native_rows['stress'][:, 2]) == 0
    # AUTO may select a folded readout on populated geometry. Empty-support
    # geometry must still use the separate feature contributions correctly.
    automatic = atoms.copy()
    automatic.calc = model._fitted.ase_calculator(backend='native_cpu', execution_policy='auto', neighbors='ase')
    np.testing.assert_allclose(automatic.get_potential_energy(), expected[0], rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose(automatic.get_forces(), expected[1], rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize('family', [
    'orthogonal_shifted_jacobi_origin_regular_v1', 'chebyshev_c2_origin_regular_v1'])
@pytest.mark.parametrize('backend', ['reference', 'native'])
def test_other_radial_family_retained_source_empty_support(family, backend):
    from ye3t import couplings
    from ye3t_methods.atomistic.tagged_cauchy_carriers import (
        _TaggedCauchyOccurrenceSource, tagged_support_layout, tagged_support_chunks,
    )
    if backend == 'native':
        from ye3t.runtime.execution_plan import native_execution_plan_capabilities
        if not native_execution_plan_capabilities()['cpu']:
            pytest.skip('requires optional native polynomial extension')
    channel = {'neighbor_species': 'H', 'radial_channel': 1, 'l': 1,
               'source_family_id': family}
    compiled = [couplings.compile(couplings.tagged_cauchy_carriers_request(
        [channel], [rank], tag_count=2, target_Ls=[0])) for rank in (2, 4)]
    schedule = couplings.tagged_cauchy_carrier_schedule(compiled)
    source = _TaggedCauchyOccurrenceSource([schedule], ['H'], 2., backend=backend)
    edges = torch.tensor([[0, 0], [1, 2]])
    types = torch.zeros(3, dtype=torch.long)
    layout = tagged_support_layout(edges, 3)
    supports = list(tagged_support_chunks(layout, 2, 8))
    assert len(supports) == 1
    # A neighbor list can retain a skin edge outside the physical cutoff.
    # It must not populate a two-tag feature through roundoff.
    displacement = torch.tensor([[.8, .1, .05], [2.2, 0., 0.]],
                                dtype=torch.float64, requires_grad=True)
    values, density = source.geometry_values(displacement, types, edges, 3)
    result = source(2, values, density, supports[0], normalized=False)
    assert torch.count_nonzero(result) == 0
    gradient = torch.autograd.grad(result.sum(), displacement, create_graph=True)[0]
    assert torch.count_nonzero(gradient) == 0
    assert torch.count_nonzero(torch.autograd.grad(gradient.sum(), displacement)[0]) == 0
    populated = displacement.detach().clone()
    populated[1] = torch.tensor([1.3, .2, .1])
    values, density = source.geometry_values(populated, types, edges, 3)
    assert torch.count_nonzero(source(2, values, density, supports[0], normalized=False)) > 0
    single = tagged_support_layout(edges[:, :1], 3)
    assert not list(tagged_support_chunks(single, 2, 8))
