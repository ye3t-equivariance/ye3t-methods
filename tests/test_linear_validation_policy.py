"""Configured fit validation preserves deployment dispatch and detects changes."""
import os

import numpy as np
import pytest
from ase.calculators.calculator import Calculator

from ye3t import YE3TRepresentation
from ye3t_methods import Basis, LinearModel
from test_external_linear_regressor import fitting_data
from test_shared_physical_linear_fit import tagged_config
from test_shell_linear import atoms_fixture


def native_fit_data(tmp_path):
    from ye3t_methods.atomistic.tagged_cauchy_native import _bundled_native_library_path
    if not (os.environ.get('YE3T_TAGGED_C_API_LIBRARY') or _bundled_native_library_path()):
        pytest.skip('requires the optional built tagged C ABI library')
    cfg = tagged_config()
    cfg['runtime'].update(evaluator='native_cpu', neighbors='ase')
    cfg, basis, frames, _, _ = fitting_data(tmp_path, config=cfg)
    cfg['model']['fit'] = {'solver': 'ridge', 'objective': 'physical_mse',
        'alpha': .03, 'weights': {'energy': .3, 'forces': .7, 'stress': .2}}
    return cfg, basis, frames


def test_native_round_trip_uses_configured_evaluator_and_neighbors(tmp_path, monkeypatch):
    cfg, basis, frames = native_fit_data(tmp_path)
    cfg['validation']['checks'] = ['force_fd', 'round_trip']
    construct = LinearModel.ase_calculator
    seen = []

    def checked(model, **options):
        seen.append(options)
        assert options == {'evaluator': 'native_cpu', 'neighbors': 'ase'}
        calculator = construct(model, **options)
        assert calculator.native_runtime is not None
        return calculator

    monkeypatch.setattr(LinearModel, 'ase_calculator', checked)
    model = LinearModel(basis).fit(frames, config=cfg)
    assert len(seen) == 2
    report = model._fitted.fit_metadata['configured_validation']['results']
    assert report['round_trip'] == {'passed': True}
    assert report['force_fd']['absolute_error'] <= 1e-4 * max(1., abs(report['force_fd']['force_eV_per_A']))


@pytest.mark.parametrize('property_name', ['energy', 'forces', 'stress'])
def test_native_round_trip_rejects_corrupted_reloaded_output(tmp_path, monkeypatch, property_name):
    cfg, basis, frames = native_fit_data(tmp_path)
    cfg['validation']['checks'] = ['round_trip']
    read = LinearModel.read.__func__
    construct = LinearModel.ase_calculator
    seen = []

    class Corrupted(Calculator):
        implemented_properties = ['energy', 'forces', 'stress']

        def __init__(self, original):
            super().__init__()
            self.original = original

        def calculate(self, atoms=None, properties=None, system_changes=None):
            super().calculate(atoms, properties, system_changes)
            self.original.calculate(atoms, ['energy', 'forces', 'stress'], system_changes)
            self.results = dict(self.original.results)
            self.results[property_name] = np.asarray(self.results[property_name]) + 1e-3

    def marked_read(cls, path):
        model = read(cls, path)
        model._test_reloaded = True
        return model

    def checked(model, **options):
        seen.append(options)
        assert options == {'evaluator': 'native_cpu', 'neighbors': 'ase'}
        calculator = construct(model, **options)
        assert calculator.native_runtime is not None
        return Corrupted(calculator) if getattr(model, '_test_reloaded', False) else calculator

    monkeypatch.setattr(LinearModel, 'read', classmethod(marked_read))
    monkeypatch.setattr(LinearModel, 'ase_calculator', checked)
    model = LinearModel(basis)
    with pytest.raises(ValueError, match='Configured round_trip validation failed'):
        model.fit(frames, config=cfg)
    assert model._fitted is None
    assert model.reference_energies == {}
    assert len(seen) == 2


@pytest.mark.parametrize('evaluator', ['auto', 'torch', 'reference'])
def test_tagged_unsupported_neighbors_rejected_before_fit_or_materialization(monkeypatch, evaluator):
    from ye3t_methods import linear_fitting

    cfg = tagged_config()
    cfg['runtime'].update(evaluator=evaluator, neighbors='matscipy')
    cfg['model'] = {'kind': 'linear', 'fit': {'solver': 'ridge', 'objective': 'physical_mse',
        'alpha': .03, 'weights': {'energy': 1., 'forces': 1.}},
        'reference_energy': {'per_species_E0_eV': {'Ni': 0.}, 'fit_E0': False}}
    cfg['targets'] = {'energy': 'energy', 'forces': 'forces', 'stress': None}
    cfg['validation'] = {'checks': ['round_trip']}
    basis = Basis.from_config(cfg['basis'],
        representation=YE3TRepresentation.from_config(cfg['representation']), runtime=cfg['runtime'],
        _check_optional_dependencies=False)
    assert basis.resolution.capability_report['basis_create_available'] is False
    assert basis.resolution.capability_report['selected_evaluator'] is None

    def forbidden(*args, **kwargs):
        raise AssertionError('Unsupported runtime must fail before coefficient materialization or fitting')

    monkeypatch.setattr(linear_fitting, 'fit_physical_linear_model', forbidden)
    monkeypatch.setattr(Basis, '_materialize_configured', forbidden)
    with pytest.raises(ValueError, match="supports auto or ase neighbors; use native_cpu for matscipy"):
        LinearModel(basis).fit([atoms_fixture()], config=cfg)


@pytest.mark.parametrize('evaluator', ['auto', 'torch', 'reference'])
def test_tagged_ase_neighbors_fit_and_round_trip(tmp_path, monkeypatch, evaluator):
    import ase.neighborlist
    import ye3t_methods.atomistic.tagged_cauchy_native as native
    cfg = tagged_config()
    cfg['runtime'].update(evaluator=evaluator, neighbors='ase')
    calls = []
    neighbor_list = ase.neighborlist.neighbor_list

    def counted(*args, **kwargs):
        calls.append(True)
        return neighbor_list(*args, **kwargs)

    monkeypatch.setattr(ase.neighborlist, 'neighbor_list', counted)
    monkeypatch.setattr(native, 'neighbor_list', counted)
    cfg, basis, frames, _, _ = fitting_data(tmp_path, config=cfg)
    assert basis.resolution.capability_report['basis_create_available'] is True
    assert basis.resolution.capability_report['selected_neighbors'] == 'ase'
    cfg['model']['fit'] = {'solver': 'ridge', 'objective': 'physical_mse',
        'alpha': .03, 'weights': {'energy': .3, 'forces': .7, 'stress': .2}}
    model = LinearModel(basis).fit(frames, config=cfg)
    assert calls
    assert model._fitted.fit_metadata['configured_validation']['results']['round_trip'] == {'passed': True}
