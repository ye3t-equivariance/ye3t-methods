"""Unfiltered C2 density through the shared compiler scalar application path."""
import json

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from ye3t import couplings, YE3TRepresentation
from ye3t_methods.linear import Basis, LinearModel
from ye3t_methods.shell_linear import shell_geometry


def config(species=('Ni',)):
    ranks = [1, 2, 3, 4]
    return {
        'metadata': {'schema': 'ye3t_config_v1', 'name': 'compiler_scalar_density'},
        'basis': {'single_factors': {'species': list(species), 'chemical': {'kind': 'explicit'},
            'radial': {'family': 'chebyshev_c2_origin_regular_v1', 'cutoff_A': 3.6}},
            'tensor_product': {'kind': 'density'},
            'catalogue': {'ranks': ranks, 'nmax_per_rank': {n: 1 for n in ranks},
                'lmax_per_rank': {n: 1 for n in ranks}, 'max_source_blocks': 2}},
        'representation': {'group': 'O3', 'ranks': ranks, 'factorization': 'cauchy',
            'subspace': 'full', 'parent': {'young_lambda': '(N)', 'L': 0, 'parity': 'even'},
            'uncoupled_factor_inputs': {'eta_count_per_rank': {n: 1 for n in ranks},
                'l_max_per_rank': {n: 1 for n in ranks}},
            'intermediates': {'young_kappa': 'all_valid', 'block_rotation': {'policy': 'all_valid'}}},
        'runtime': {'device': 'cpu', 'dtype': 'float64', 'evaluator': 'native', 'neighbors': 'ase'},
        'model': {'kind': 'linear', 'fit': {'solver': 'ridge', 'alpha': 1e-12,
            'objective': 'physical_mse', 'coefficient_penalty': 'training_normalized',
            'weights': {'energy': .1, 'forces': 1., 'stress': 1.}},
            'reference_energy': {'per_species_E0_eV': {s: 0. for s in species}, 'fit_E0': False}},
        'targets': {'energy': 'energy', 'forces': 'forces', 'stress': 'stress'},
        'validation': {'checks': ['force_fd', 'round_trip']}}


def build(cfg):
    return Basis.from_config(cfg['basis'], representation=YE3TRepresentation.from_config(
        cfg['representation']), runtime=cfg['runtime'])


def atoms():
    return Atoms('Ni4', positions=[[.2,.3,.4], [1.6,.5,.2], [.4,1.9,.7], [.6,.4,2.2]],
                 cell=[4.1,4.3,4.5], pbc=True)


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_ordinary_count_precedes_materialization_and_labels_preserve_source(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('No compile during source inventory.')
    with monkeypatch.context() as local:
        local.setenv('YE3T_CACHE_MODE', 'off')
        local.setattr(couplings, 'compile', forbidden)
        local.setattr(couplings, 'count', forbidden)
        basis = build(config())
        preview = basis.catalogue.counts()
        assert preview['label_allocations'] == 0
        assert not preview['source_image_resolution_performed']
    counts = couplings.count(basis.cauchy_compiler_request())
    assert basis.source == 'density'
    assert counts['multiplet_count'] == counts['physical_image_rank'] > 0
    assert preview['status'] == 'exact'
    assert preview['physical_multiplet_count'] == counts['physical_image_rank']
    labels = basis.labels
    assert len(labels) == counts['multiplet_count']
    assert {label.as_dict()['N'] for label in labels} == {1, 2, 3, 4}
    for label in labels:
        record = label.as_dict()['compiler_label']
        assert record['tag_count'] == 0 and record['tag_partition'] == []
        assert 'shell_partition' not in record
        assert all(kappa == [size] for kappa, size in zip(record['block_kappas'], record['block_sizes']))
        assert str(label) and label.latex()


def test_ordinary_native_and_torch_values_derivatives_and_physical_symmetry():
    cfg = config()
    native = build(cfg)
    cfg['runtime']['evaluator'] = 'torch'
    reference = build(cfg)
    system = atoms()
    values, jacobian = native.create(system, derivatives=True)
    ref_values, ref_jacobian = reference.create(system, derivatives=True)
    np.testing.assert_allclose(values, ref_values, rtol=2e-11, atol=1e-13)
    np.testing.assert_allclose(jacobian, ref_jacobian, rtol=2e-10, atol=1e-12)
    plus, minus = system.copy(), system.copy()
    plus.positions[1, 2] += 1e-5
    minus.positions[1, 2] -= 1e-5
    finite = (native.create(plus)-native.create(minus))/(2e-5)
    np.testing.assert_allclose(jacobian[:, :, 1, 2], finite, rtol=3e-6, atol=2e-9)
    np.testing.assert_allclose(jacobian.sum(axis=2), 0, atol=1e-12)
    rotation = np.linalg.qr(np.random.default_rng(78).normal(size=(3,3)))[0]
    moved = system.copy()
    moved.positions = system.positions@rotation
    moved.set_cell(system.cell.array@rotation)
    np.testing.assert_allclose(native.create(moved), values, rtol=3e-10, atol=1e-12)
    moved.positions *= -1
    moved.set_cell(-moved.cell.array)
    np.testing.assert_allclose(native.create(moved), values, rtol=3e-10, atol=1e-12)
    order = [2, 0, 3, 1]
    np.testing.assert_allclose(native.create(system[order]), values[order], rtol=3e-10, atol=1e-12)


@pytest.mark.parametrize('species', [('Ni',), ('Ni', 'Cu')])
def test_ordinary_analytic_force_stress_and_normalized_fit_reload(tmp_path, species):
    cfg = config(species)
    basis = build(cfg)
    width = len(basis.labels)*len(species)
    beta = np.linspace(-.1, .1, width)
    frames = []
    for index in range(5):
        system = atoms()
        system.set_chemical_symbols([species[(atom+index) % len(species)] for atom in range(4)])
        system.positions += np.random.default_rng(index+23).normal(scale=.07, size=(4,3))
        row = shell_geometry(basis, system, True, True)
        system.calc = SinglePointCalculator(system, energy=float(row['energy']@beta),
            forces=(row['forces']@beta).reshape(-1,3), stress=row['stress']@beta)
        frames.append(system)
    model = LinearModel(basis).fit(frames, config=cfg)
    assert model._fitted['beta'].shape == (width,)
    assert model._fitted['fit_metadata']['coordinate_penalty_metric'] == 'training_normalized_diagonal'
    path = model.write(tmp_path/'density.ye3t.json')
    assert json.loads(path.read_text())['schema'] == 'ye3t_methods_compiler_scalar_linear_v2'
    restored = LinearModel.read(path)
    assert restored.basis.source == 'density'
    native = json.loads(restored.export_lammps(tmp_path/'density.native.json').read_text())
    assert native['source_kind'] == 'density'
    assert native['radial_source']['radial_family'] == 'chebyshev_c2_origin_regular_v1'
    assert native['blocks'][0]['tag_count'] == 0
    assert len(native['coordinate_ids']) == len(basis.labels)
    for system in frames:
        expected = (system.get_potential_energy(), system.get_forces(), system.get_stress())
        replay = system.copy()
        replay.calc = restored.ase_calculator()
        for actual, target in zip((replay.get_potential_energy(), replay.get_forces(), replay.get_stress()), expected):
            np.testing.assert_allclose(actual, target, rtol=2e-6, atol=2e-8)
    assert model.describe(0)
    scores = model.score(frames, config=cfg)
    assert scores['forces_rmse_eV_per_A'] < 2e-8


def test_ordinary_rejects_shell_arguments():
    cfg = config()
    cfg['basis']['single_factors']['radial']['include_background'] = True
    with pytest.raises((ValueError, TypeError)):
        build(cfg)


def test_model_json_read_allocates_for_actual_file_and_retains_limit(tmp_path, monkeypatch):
    from pathlib import Path
    from ye3t_methods import linear
    basis = build(config())
    model = LinearModel(basis, reference_energies={'Ni': 0.0})
    model._fitted = {'beta': np.zeros(len(basis.labels)), 'fit_metadata': {}}
    path = model.write(tmp_path/'bounded.ye3t.json')
    size = path.stat().st_size
    original_open = Path.open
    reads = []

    class CheckedRead:
        def __init__(self, stream):
            self.stream = stream
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.stream.close()
        def fileno(self):
            return self.stream.fileno()
        def read(self, amount):
            reads.append(amount)
            assert amount <= size+1
            return self.stream.read(amount)

    def checked_open(target, *args, **kwargs):
        stream = original_open(target, *args, **kwargs)
        return CheckedRead(stream) if target == path and args == ('rb',) else stream

    monkeypatch.setattr(Path, 'open', checked_open)
    monkeypatch.setattr(linear, '_JSON_MODEL_MAX_BYTES', size)
    restored = LinearModel.read(path)
    assert len(restored.labels) == len(basis.labels)
    assert reads == [size+1]
    with original_open(path, 'ab') as stream:
        stream.write(b' ')
    with pytest.raises(ValueError, match='reader limit'):
        LinearModel.read(path)
    assert reads == [size+1]


def test_compiler_scalar_combination_fails_before_legacy_archive_dispatch():
    basis = build(config())
    with pytest.raises(ValueError, match='combined archive'):
        Basis.combine({'first': basis, 'second': basis})


def test_ordinary_multispecies_stress_and_force_rows():
    basis = build(config(('Ni', 'Cu')))
    system = atoms()
    system.set_chemical_symbols(['Ni', 'Cu', 'Ni', 'Cu'])
    rows = shell_geometry(basis, system, True, True)
    assert rows['forces'].shape == (12, 2*len(basis.labels))
    step = 1e-5
    energies = []
    for sign in (-1, 1):
        strained = system.copy()
        transform = np.eye(3)
        transform[0, 0] += sign*step
        strained.positions = system.positions@transform
        strained.set_cell(system.cell.array@transform)
        energies.append(shell_geometry(basis, strained)['energy'])
    np.testing.assert_allclose(rows['stress'][0], (energies[1]-energies[0])/(2*step*system.get_volume()),
                               rtol=4e-6, atol=2e-9)


def test_ordinary_empty_neighbor_environment():
    basis = build(config())
    system = Atoms('Ni', positions=[[0, 0, 0]], cell=[10, 10, 10], pbc=True)
    rows = shell_geometry(basis, system, True, True)
    for value in rows.values():
        np.testing.assert_array_equal(value, np.zeros_like(value))
    model = LinearModel(basis, reference_energies={'Ni': -.5})
    model._fitted = {'beta': np.ones(len(basis.labels)), 'fit_metadata': {}}
    system.calc = model.ase_calculator()
    assert system.get_potential_energy() == -.5
    np.testing.assert_array_equal(system.get_forces(), np.zeros((1,3)))
    np.testing.assert_array_equal(system.get_stress(), np.zeros(6))
