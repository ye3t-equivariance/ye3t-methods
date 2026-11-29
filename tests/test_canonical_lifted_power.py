"""Scalar role averages/residuals consume complete canonical angular copies."""
import copy
import pickle
import shutil

import numpy as np
import pytest
import torch

from ye3t import couplings
from ye3t.runtime import symmetric_power as runtime
from ye3t_methods.atomistic import lifted_density as lifted


CANONICAL = 'canonical_normalized_blocks_v1'
LEGACY = 'legacy_orthogonal'


def _channels(ell, n=1, neighbor_type=0):
    return tuple(lifted.LiftedDensityChannel(n=n, l=ell, m=m, neighbor_type=neighbor_type)
        for m in range(-ell, ell+1))


def _plan(power, ell, copy_count=None):
    count = runtime.symmetric_power_output_multiplicity(power, ell, 0)
    if copy_count is not None:
        assert 0 < copy_count <= count
        count = copy_count
    return couplings.symmetric_power_product_plan([
        dict(descriptor_index=copy, power=power, input_L=ell, output_L=0,
            multiplicity_index=copy, component_index=0, channel_indices=tuple(range(2*ell+1)))
        for copy in range(count)], descriptor_count=count, channel_count=2*ell+1,
        coordinate_convention=CANONICAL, basis_convention='real_tesseral')


def _stored_polynomial(values, plan):
    """Evaluate collected coefficients once, without another orbit factor."""
    outputs = []
    for entry in plan.entries:
        value = values[..., 0]*0
        for term in entry.component_terms:
            product = torch.ones_like(value)
            for index, exponent in enumerate(term['exponents']):
                for _ in range(exponent):
                    product = product*values[..., index]
            coefficient = complex(term['coefficient'])*((-1j)**((entry.power*entry.input_L) % 2))
            assert abs(coefficient.imag) < 2e-12
            value = value+coefficient.real*product
        outputs.append(value)
    return torch.stack(outputs, -1)


def _model(convention=CANONICAL, ell=2):
    config = lifted.HybridACELiftedDensityConfig(branches=('A_s',), dtype='float64',
        lifted_density=lifted.LiftedDensityConfig(cutoff=3.5, channels=_channels(ell),
            readout_mode='ye3_power', num_filters=3, filter_width=.3,
            density_normalization='none', ye3_max_power=4, coordinate_convention=convention))
    model = lifted.HybridACELiftedDensityEnergyModel(config)
    with torch.no_grad():
        model.ye3_power_weight.copy_(torch.linspace(.11, .37, model.ye3_power_weight.numel()))
        model.ye3_power_bias.fill_(-.13)
    return model


def _outputs(model, shift=0.):
    xyz = torch.tensor([[0., 0., 0.], [1.1, .2, .1], [.1, 1.2, .3]],
        dtype=next(model.parameters()).dtype, requires_grad=True)
    xyz = xyz+torch.tensor([[0., 0., 0.], [shift, 0., 0.], [0., 0., 0.]], dtype=xyz.dtype)
    energy = model(xyz)
    gradient, = torch.autograd.grad(energy, xyz, create_graph=True)
    second, = torch.autograd.grad(gradient.square().sum(), xyz)
    return energy.detach(), gradient.detach(), second.detach()


def test_new_config_and_missing_field_dict_pickle_keep_distinct_frames():
    fresh = lifted.LiftedDensityConfig()
    assert fresh.coordinate_convention == CANONICAL
    payload = fresh.to_dict()
    assert lifted.LiftedDensityConfig.from_dict(payload).coordinate_convention == CANONICAL
    payload.pop('coordinate_convention')
    assert lifted.LiftedDensityConfig.from_dict(payload).coordinate_convention == LEGACY
    old = copy.deepcopy(fresh)
    old.__dict__.pop('coordinate_convention')
    assert pickle.loads(pickle.dumps(old)).coordinate_convention == LEGACY


def test_cold_new_scalar_model_avoids_legacy_frames_and_numeric_discovery(monkeypatch):
    import sympy as sp
    def forbidden(*args, **kwargs):
        raise AssertionError('New scalar preparation must use canonical constructive maps')
    runtime._symmetric_power_monomial_entries_cpu.cache_clear()
    runtime._COUNT_TABLE_CACHE.clear()
    monkeypatch.setattr(runtime, '_legacy_symmetric_power_monomial_entries_cpu', forbidden)
    monkeypatch.setattr(runtime, 'homogeneous_basis_states_by_L_numeric', forbidden)
    for name in ('svd', 'eigh', 'matrix_rank'):
        monkeypatch.setattr(np.linalg, name, forbidden)
    for name in ('nullspace', 'rref', 'rank'):
        monkeypatch.setattr(sp.MatrixBase, name, forbidden)
    model = _model(ell=3)
    assert model.config.lifted_density.coordinate_convention == CANONICAL
    assert model.ye3_power_weight.numel() >= 4


@pytest.mark.parametrize('policy', ['auto', 'product_evaluator'])
def test_two_copy_scalar_mu_eta_values_and_derivatives_match_stored_terms(policy):
    assert runtime.symmetric_power_output_multiplicity(4, 3, 0) == 2
    plan = _plan(4, 3)
    table = runtime.symmetric_power_monomial_table(4, 3, 0, product_plan=plan,
        coordinate_convention=CANONICAL)
    density = torch.linspace(-.4, .7, 42, dtype=torch.float64).reshape(2, 3, 7).requires_grad_()
    independent = density.detach().clone().requires_grad_()
    options = dict(max_power=4, rank_lmin={2: 4, 3: 4, 4: 3},
        optimization_policy=policy, monomial_tables={(4, 3): table})
    actual, _, sectors = lifted.ye3_power_invariants(density, _channels(3), **options)
    assert [(item['power'], item['slot_sector'], item['multiplicity']) for item in sectors] == [
        (4, 'trivial', 2), (4, 'standard', 2)]
    mu = independent.mean(1)
    eta = independent-mu[:, None]
    mu = lifted._site_real_block_to_ye3t_tesseral(mu, 3)
    eta = lifted._site_real_block_to_ye3t_tesseral(eta, 3)
    expected = torch.cat((_stored_polynomial(mu, plan), _stored_polynomial(eta, plan).sum(1)), -1)
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    assert actual.abs().max() > 0
    gradients = []
    for output, inputs in ((actual, density), (expected, independent)):
        first, = torch.autograd.grad(output.square().sum(), inputs, create_graph=True)
        second, = torch.autograd.grad(first.square().sum(), inputs)
        gradients.append((first, second))
    for left, right in zip(*gradients):
        torch.testing.assert_close(left, right, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize('roles', [1, 2, 3])
def test_role_zero_odd_cancellation_permutation_and_empty_batches(roles):
    density = torch.linspace(-.7, .6, 2*roles*5, dtype=torch.float64).reshape(2, roles, 5)
    values, _, sectors = lifted.ye3_power_invariants(density, _channels(2), max_power=3)
    swapped, _, _ = lifted.ye3_power_invariants(density.flip(1), _channels(2), max_power=3)
    torch.testing.assert_close(values, swapped, atol=1e-12, rtol=1e-12)
    for index, sector in enumerate(sectors):
        if sector['slot_sector'] == 'standard' and (roles == 1 or (roles == 2 and sector['power'] % 2)):
            torch.testing.assert_close(values[:, index], torch.zeros(2, dtype=torch.float64), atol=1e-12, rtol=0)
    empty, _, _ = lifted.ye3_power_invariants(density[:0], _channels(2), max_power=3)
    assert empty.shape == (0, values.shape[1])


def test_selected_rank_radial_angular_and_role_settings_preserve_column_order():
    channels = _channels(0)+_channels(0, n=2)+_channels(2)
    density = torch.linspace(-.3, .6, 42, dtype=torch.float64).reshape(2, 3, 7)
    values, _, sectors = lifted.ye3_power_invariants(density, channels, max_power=4,
        slot_sectors=('trivial',), include_rank1=True,
        rank_nmax={1: 1, 2: 1, 3: 1, 4: 1},
        rank_lmax={1: 0, 2: 0, 3: 2, 4: 0}, rank_lmin={3: 2})
    assert [(item['n'], item['l'], item['power'], item['slot_sector']) for item in sectors] == [
        (1, 0, 1, 'trivial'), (1, 0, 2, 'trivial'), (1, 0, 4, 'trivial'),
        (1, 2, 3, 'trivial')]
    mu = density.mean(1)
    expected = torch.cat((mu[:, :1], mu[:, :1].square(), mu[:, :1].pow(4),
        _stored_polynomial(lifted._site_real_block_to_ye3t_tesseral(mu[:, 2:], 2), _plan(3, 2))), -1)
    torch.testing.assert_close(values, expected, atol=2e-12, rtol=2e-12)


def test_owned_scalar_table_native_dispatch_and_missing_key_no_reconstruction(monkeypatch):
    from ye3t.runtime import execution_plan
    extension = execution_plan._prebuilt_extension()
    assert extension is not None, 'This qualified lane requires the existing native binary'
    plan = _plan(4, 3)
    table = runtime.symmetric_power_monomial_table(4, 3, 0, product_plan=plan)
    channels = _channels(3)
    density = torch.linspace(-.4, .7, 42, dtype=torch.float64).reshape(2, 3, 7)
    options = dict(max_power=4, rank_lmin={2: 4, 3: 4, 4: 3}, monomial_tables={(4, 3): table})
    expected, _, _ = lifted.ye3_power_invariants(density, channels, **options)
    calls = []
    original = execution_plan.symmetric_power_monomial_contraction
    def observed(*args, **kwargs):
        calls.append(kwargs['backend'])
        return original(*args, **kwargs)
    def forbidden(*args, **kwargs):
        raise AssertionError('Owned scalar evaluation must not rebuild or hash coefficients')
    monkeypatch.setenv('YE3T_REQUIRE_NATIVE', '1')
    monkeypatch.setattr(couplings, 'symmetric_power_product_plan', forbidden)
    monkeypatch.setattr(couplings, '_convention_hash', forbidden)
    runtime._COUNT_TABLE_CACHE.clear()
    runtime._symmetric_power_monomial_entries_cpu.cache_clear()
    with monkeypatch.context() as forward_guard:
        forward_guard.setattr(execution_plan, 'symmetric_power_monomial_contraction', observed)
        forward_guard.setattr(execution_plan, 'symmetric_power_monomial_reference', forbidden)
        actual, _, _ = lifted.ye3_power_invariants(density, channels, **options)
    assert calls and all(backend == 'auto' for backend in calls)
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    with pytest.raises(ValueError, match='table|missing|cover'):
        lifted.ye3_power_invariants(density, channels, **{**options, 'monomial_tables': {}})
    for dtype in (torch.float32, torch.float64):
        fresh = (density.to(dtype)+.03).requires_grad_()
        value, _, _ = lifted.ye3_power_invariants(fresh, channels, **options)
        first, = torch.autograd.grad(value.square().sum(), fresh, create_graph=True)
        second, = torch.autograd.grad(first.square().sum(), fresh)
        assert torch.isfinite(value).all() and torch.isfinite(first).all() and torch.isfinite(second).all()


def test_model_owns_plans_tables_after_inference_pickle_and_global_cache_eviction(monkeypatch):
    model = _model(ell=3)
    reference = _model(ell=3)
    assert model._symmetric_power_plans and model._symmetric_power_tables
    assert set(model._symmetric_power_plans) == set(model._symmetric_power_tables)
    assert (4, 3) in model._symmetric_power_plans
    assert len(model._symmetric_power_plans[4, 3].entries) == 2
    expected = [_outputs(reference, shift) for shift in (0., .03)]
    with torch.inference_mode():
        model(torch.tensor([[0., 0., 0.], [1.1, .2, .1], [.1, 1.2, .3]], dtype=torch.float64))
    restored = pickle.loads(pickle.dumps(model))
    runtime._COUNT_TABLE_CACHE.clear()
    runtime._symmetric_power_monomial_entries_cpu.cache_clear()
    def forbidden(*args, **kwargs):
        raise AssertionError('Prepared model must retain its scalar coefficient program')
    monkeypatch.setattr(couplings, 'symmetric_power_product_plan', forbidden)
    monkeypatch.setattr(couplings, '_convention_hash', forbidden)
    for shift, oracle in zip((0., .03), expected):
        for actual, target in zip(_outputs(restored, shift), oracle):
            torch.testing.assert_close(actual, target, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize('convention,version', [(LEGACY, 1), (CANONICAL, 2)])
def test_nonzero_bundle_relocated_replay_and_fresh_geometry(convention, version, tmp_path, monkeypatch):
    model = _model(convention)
    expected = _outputs(model)
    original = tmp_path/'original.pt'
    lifted.save_hybrid_ace_lifted_density_ase_bundle(original, model, type_map={'H': 0})
    payload = torch.load(original, weights_only=False)
    assert payload['version'] == version
    if version == 1:
        payload['config']['lifted_density'].pop('coordinate_convention')
        torch.save(payload, original)
    relocated = tmp_path/'relocated'/'model.pt';relocated.parent.mkdir()
    shutil.copy2(original, relocated)
    if version == 2:
        assert payload['symmetric_power_plans']
        def forbidden(*args, **kwargs):
            raise AssertionError('Frozen scalar replay must not reconstruct coefficients')
        monkeypatch.setattr(couplings, 'symmetric_power_product_plan', forbidden)
    restored, types = lifted.load_hybrid_ace_lifted_density_ase_bundle(relocated)
    assert types == {'H': 0}
    assert restored.config.lifted_density.coordinate_convention == convention
    if version == 2:
        monkeypatch.setattr(couplings, '_convention_hash', forbidden)
    for left, right in zip(_outputs(restored), expected):
        torch.testing.assert_close(left, right, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize('damage', ['missing_registry', 'wrong_frame', 'stale_coefficient',
    'missing_hash', 'empty_hash', 'whitespace_hash', 'nonstring_hash', 'missing_copy'])
def test_v2_registry_tamper_rejected(damage, tmp_path, monkeypatch):
    path = tmp_path/'model.pt'
    lifted.save_hybrid_ace_lifted_density_ase_bundle(path, _model(ell=3 if damage == 'missing_copy' else 2),
        type_map={'H': 0})
    payload = torch.load(path, weights_only=False)
    assert payload['version'] == 2
    if damage == 'missing_registry':
        payload.pop('symmetric_power_plans')
    elif damage == 'wrong_frame':
        payload['config']['lifted_density']['coordinate_convention'] = LEGACY
    elif damage == 'stale_coefficient':
        payload['symmetric_power_plans'][0]['plan']['entries'][0]['component_terms'][0]['coefficient'][0] += .1
    elif damage == 'missing_hash':
        payload['symmetric_power_plans'][0]['plan'].pop('convention_hash')
    elif damage == 'missing_copy':
        row = next(row for row in payload['symmetric_power_plans']
            if (row['power'], row['input_L']) == (4, 3))
        selected = _plan(4, 3, copy_count=1)
        assert selected.descriptor_count == 1 and selected.convention_hash
        row['plan'] = selected.to_dict()
        def forbidden(*args, **kwargs):
            raise AssertionError('Stored copy validation must not reconstruct a comparison plan')
        monkeypatch.setattr(couplings, 'symmetric_power_product_plan', forbidden)
    else:
        payload['symmetric_power_plans'][0]['plan']['convention_hash'] = {
            'empty_hash': '', 'whitespace_hash': ' ', 'nonstring_hash': 9}[damage]
    torch.save(payload, path)
    message = ('nonempty convention_hash' if damage.endswith('_hash') else
        'complete.*copy|copy.*count' if damage == 'missing_copy' else None)
    with pytest.raises((ValueError, KeyError), match=message):
        lifted.load_hybrid_ace_lifted_density_ase_bundle(path)


def test_manufactured_scalar_power_energy_force_fit_uses_configured_features(tmp_path):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ye3t_methods.ace.descriptors import YE3TDescriptors, YE3TModel, YE3TRepresentation
    descriptor = YE3TDescriptors.ye3t_basis({
        'elements': ['Ta'], 'type_map': {'Ta': 0},
        'representation': YE3TRepresentation.filtered_A_s(
            representation_subselection='equivariant', slot_sectors=('trivial',)),
        'lifted_density': {'cutoff': 4., 'channels': _channels(0),
            'filter_kind': 'softmax_gaussian', 'num_filters': 3, 'filter_width': .5,
            'radial_lambda': .3, 'readout_mode': 'ye3_power',
            'ye3_slot_sectors': ['trivial'], 'ye3_max_power': 4,
            'density_normalization': 'none', 'coordinate_convention': CANONICAL}})
    oracle = YE3TModel.lifted_density(descriptor)
    assert oracle.config.lifted_density.coordinate_convention == CANONICAL
    with torch.no_grad():
        oracle.ye3_power_weight.copy_(torch.linspace(.2, .6, oracle.ye3_power_weight.numel()))
        oracle.ye3_power_bias.fill_(-.2)
    structures = []
    for distance in (1.1, 1.3, 1.5, 1.7):
        atoms = Atoms('Ta3', positions=[[0, 0, 0], [distance, .2, 0], [.2, 1.2, .3]],
            cell=[8, 8, 8], pbc=False)
        atoms.calc = lifted.HybridACELiftedDensityCalculator(oracle, type_map={'Ta': 0})
        energy, forces = atoms.get_potential_energy(), atoms.get_forces()
        assert np.isfinite(energy) and np.max(np.abs(forces)) > 0
        atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
        structures.append(atoms)
    fitted = YE3TModel.linear(descriptor, {'ridge_alpha': 1e-12,
        'energy_weight': 1., 'force_weight': 1.}, structures=structures)
    assert fitted._ye3t_linear_fit_metadata['backend'] == 'A_s_streaming_normal_equations_linear_fit'
    path = tmp_path/'fitted.pt'
    lifted.save_hybrid_ace_lifted_density_ase_bundle(path, fitted, type_map={'Ta': 0})
    assert torch.load(path, weights_only=False)['version'] == 2
    restored, types = lifted.load_hybrid_ace_lifted_density_ase_bundle(path)
    for atoms in structures:
        candidate = atoms.copy()
        candidate.calc = lifted.HybridACELiftedDensityCalculator(restored, type_map=types)
        np.testing.assert_allclose(candidate.get_potential_energy(), atoms.get_potential_energy(), atol=1e-8)
        np.testing.assert_allclose(candidate.get_forces(), atoms.get_forces(), atol=1e-8)
