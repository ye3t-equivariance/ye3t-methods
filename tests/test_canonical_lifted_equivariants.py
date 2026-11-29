"""Full canonical power copies/M components and literal role-density source."""
import math

import pytest
import torch

from ye3t import couplings
from ye3t.runtime import symmetric_power as runtime
from ye3t_methods.atomistic import lifted_density as lifted


CONVENTION = 'canonical_normalized_blocks_v1'


def _channels(ell, n=1):
    return tuple(lifted.LiftedDensityChannel(n=n, l=ell, m=m) for m in range(-ell, ell+1))


def _plan(power, ell, angular, copies=None):
    count = runtime.symmetric_power_output_multiplicity(power, ell, angular)
    count = count if copies is None else copies
    width = 2*angular+1
    return couplings.symmetric_power_product_plan([
        dict(descriptor_index=copy*width+component, power=power, input_L=ell,
            output_L=angular, multiplicity_index=copy, component_index=component,
            channel_indices=tuple(range(2*ell+1)))
        for copy in range(count) for component in range(width)],
        descriptor_count=count*width, channel_count=2*ell+1,
        coordinate_convention=CONVENTION, basis_convention='real_tesseral')


def _programs(sectors):
    plans, tables = {}, {}
    for sector in sectors:
        key = (sector['power'], sector['l_in'], sector['target_L_R'])
        if key not in plans:
            plans[key] = _plan(*key)
            tables[key] = runtime.symmetric_power_monomial_table(*key, product_plan=plans[key])
    return plans, tables


def _polynomial(values, plan):
    rows = []
    for entry in plan.entries:
        value = values[..., 0]*0
        phase = (-1j)**((entry.power*entry.input_L-entry.output_L) % 2)
        for term in entry.component_terms:
            coefficient = phase*complex(term['coefficient'])
            assert abs(coefficient.imag) < 2e-12
            product = torch.ones_like(value)
            for index, exponent in enumerate(term['exponents']):
                for _ in range(exponent):product = product*values[..., index]
            value = value+coefficient.real*product
        rows.append(value)
    return torch.stack(rows, -1).reshape(*values.shape[:-1], -1, 2*plan.entries[0].output_L+1)


def _reference(density, sectors, plans):
    mu = lifted._site_real_block_to_ye3t_tesseral(density.mean(1), sectors[0]['l_in'])
    eta = lifted._site_real_block_to_ye3t_tesseral(density-density.mean(1)[:, None], sectors[0]['l_in'])
    pieces = []
    for sector in sectors:
        key = (sector['power'], sector['l_in'], sector['target_L_R'])
        pieces.append(_polynomial(mu, plans[key]) if sector['slot_sector'] == 'trivial'
            else _polynomial(eta, plans[key]).sum(1))
    return torch.cat(pieces, 1)


@pytest.mark.parametrize('power,ell,angular', [(3, 2, 3), (4, 2, 2)])
def test_full_copy_m_polynomial_and_first_second_derivatives(power, ell, angular):
    channels = _channels(ell)
    sectors = lifted.ye3_power_equivariant_sector_metadata(channels, max_power=power, target_L_R_values=[angular])
    plans, tables = _programs(sectors)
    if power == 4:assert runtime.symmetric_power_output_multiplicity(power, ell, angular) == 2
    density = torch.linspace(-.6, .7, 30, dtype=torch.float64).reshape(2, 3, 5).requires_grad_()
    independent = density.detach().clone().requires_grad_()
    actual, _, metadata = lifted.ye3_power_equivariants(density, channels,
        max_power=power, target_L_R_values=[angular], monomial_tables=tables)
    expected = _reference(independent, sectors, plans)
    assert metadata == sectors
    torch.testing.assert_close(actual[angular], expected, atol=2e-12, rtol=2e-12)
    assert actual[angular].abs().max() > 0
    derivatives = []
    for value, inputs in ((actual[angular], density), (expected, independent)):
        first, = torch.autograd.grad(value.square().sum(), inputs, create_graph=True)
        second, = torch.autograd.grad(first.square().sum(), inputs)
        derivatives.append((first, second))
    for left, right in zip(*derivatives):
        torch.testing.assert_close(left, right, atol=2e-10, rtol=2e-10)


def test_two_copy_full_m_occupation_gram_is_identity_development_reference():
    plan = _plan(4, 2, 2)
    weights = []
    for entry in plan.entries:
        row = {}
        for term in entry.component_terms:
            exponent = tuple(term['exponents'])
            orbit = math.factorial(4)//math.prod(math.factorial(value) for value in exponent)
            row[exponent] = complex(term['coefficient'])/math.sqrt(orbit)
        weights.append(row)
    gram = torch.tensor([[sum(left.get(key, 0).conjugate()*right.get(key, 0)
        for key in left) for right in weights] for left in weights], dtype=torch.complex128)
    torch.testing.assert_close(gram, torch.eye(10, dtype=torch.complex128), atol=3e-12, rtol=3e-12)


def test_odd_phase_canonical_nonzero_and_explicit_legacy_literal_zero():
    density = torch.tensor([[[.2, -.3, .7, .1, -.4], [.6, .4, -.2, .5, .3],
        [-.1, .8, .2, -.5, .4]]], dtype=torch.float64)
    canonical, _, sectors = lifted.ye3_power_equivariants(density, _channels(2), max_power=3, target_L_R_values=[3])
    legacy, _, old = lifted.ye3_power_equivariants(density, _channels(2), max_power=3,
        target_L_R_values=[3], coordinate_convention='legacy_orthogonal')
    assert sectors == old and all(sector['power'] == 3 for sector in sectors)
    assert canonical[3].abs().max() > 1e-6
    torch.testing.assert_close(legacy[3], torch.zeros_like(legacy[3]), atol=1e-12, rtol=0)


@pytest.mark.parametrize('roles', [1, 2, 3])
def test_roles_empty_batches_and_duplicate_output_selection(roles):
    density = torch.linspace(-.4, .8, 2*roles*5, dtype=torch.float64).reshape(2, roles, 5)
    options = dict(max_power=3, target_L_R_values=[3, 2, 3, 2])
    actual, _, sectors = lifted.ye3_power_equivariants(density, _channels(2), **options)
    unique, _, expected_sectors = lifted.ye3_power_equivariants(density, _channels(2),
        max_power=3, target_L_R_values=[3, 2])
    assert sectors == expected_sectors
    permuted, _, _ = lifted.ye3_power_equivariants(density.flip(1), _channels(2), **options)
    offset = {}
    for sector in sectors:
        angular = sector['target_L_R'];start = offset.get(angular, 0)
        offset[angular] = start+sector['multiplicity']
        if sector['slot_sector'] == 'standard_summed' and (roles == 1 or roles == 2 and sector['power'] % 2):
            value = actual[angular][:, start:offset[angular]]
            torch.testing.assert_close(value, torch.zeros_like(value), atol=1e-12, rtol=0)
    empty, _, empty_sectors = lifted.ye3_power_equivariants(density[:0], _channels(2), **options)
    assert empty_sectors == sectors
    for angular in actual:
        torch.testing.assert_close(actual[angular], unique[angular], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(actual[angular], permuted[angular], atol=1e-12, rtol=1e-12)
        assert empty[angular].shape == (0, *actual[angular].shape[1:])


def test_selected_scalar_public_inventory_matches_rank_one_and_role_order():
    channels = _channels(0)+_channels(0, n=2)+_channels(2)
    config = lifted.LiftedDensityConfig(channels=channels, readout_mode='ye3_power',
        ye3_slot_sectors=('trivial',), ye3_include_rank1=True,
        ye3_rank_nmax={1: 1, 2: 1, 3: 1, 4: 1},
        ye3_rank_lmax={1: 0, 2: 0, 3: 2, 4: 0}, ye3_rank_lmin={3: 2})
    inventory = lifted.lifted_A_s_descriptor_inventory(config)
    # The public display also ends with its existing zero-width future-runtime marker.
    assert inventory[-1].runtime_status == 'planned_not_public'
    assert (inventory[-1].slot_sector, inventory[-1].multiplicity) == ('arbitrary_young_specht', 0)
    assert [(row.rank, row.angular_l, row.slot_sector, row.multiplicity) for row in inventory[:-1]] == [
        (1, 0, 'trivial', 1), (2, 0, 'trivial', 1), (4, 0, 'trivial', 1), (3, 2, 'trivial', 1)]


def test_rank_six_all_l_metadata_is_coefficient_free_and_complete(monkeypatch):
    def forbidden(*args, **kwargs):raise AssertionError('Inventory must not materialize coefficients')
    monkeypatch.setattr(couplings, 'symmetric_power_product_plan', forbidden)
    monkeypatch.setattr(couplings, 'symmetric_power_coefficient_entries', forbidden)
    monkeypatch.setattr(runtime, 'symmetric_power_monomial_table', forbidden)
    sectors = lifted.ye3_power_equivariant_sector_metadata(_channels(3), max_power=6)
    for role in ('trivial', 'standard_summed'):
        dimension = sum(row['multiplicity']*(2*row['target_L_R']+1)
            for row in sectors if row['power'] == 6 and row['slot_sector'] == role)
        assert dimension == math.comb(12, 6) == 924


def _rotate(values, angular, angle):
    matrix = torch.tensor(couplings._real_to_complex_matrix_cpu(angular), dtype=torch.complex128)
    action = torch.exp(-1j*angle*torch.arange(-angular, angular+1, dtype=torch.float64))
    rotated = ((values.to(torch.complex128)@matrix)*action)@matrix.conj().T
    torch.testing.assert_close(rotated.imag, torch.zeros_like(rotated.imag), atol=2e-12, rtol=0)
    return rotated.real


def test_proper_rotation_and_inversion_parity_are_checked_for_each_metadata_row():
    channels = _channels(1)+_channels(2)
    density = torch.linspace(-.7, .8, 48, dtype=torch.float64).reshape(2, 3, 8)
    angle = .37
    rotated = torch.cat((torch.flip(_rotate(torch.flip(density[..., :3], [-1]), 1, angle), [-1]),
        torch.flip(_rotate(torch.flip(density[..., 3:], [-1]), 2, angle), [-1])), -1)
    inverted = torch.cat((-density[..., :3], density[..., 3:]), -1)
    options = dict(max_power=3, target_L_R_values=[1, 2, 3])
    values, _, sectors = lifted.ye3_power_equivariants(density, channels, **options)
    observed, _, _ = lifted.ye3_power_equivariants(rotated, channels, **options)
    parity_values, _, _ = lifted.ye3_power_equivariants(inverted, channels, **options)
    offsets = {}
    parities = {}
    for sector in sectors:
        angular = sector['target_L_R'];start = offsets.get(angular, 0)
        offsets[angular] = end = start+sector['multiplicity']
        parity = (-1)**(sector['power']*sector['l_in'])
        parities.setdefault(angular, set()).add(parity)
        torch.testing.assert_close(observed[angular][:, start:end],
            _rotate(values[angular][:, start:end], angular, angle), atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(parity_values[angular][:, start:end],
            parity*values[angular][:, start:end], atol=2e-12, rtol=2e-12)
    assert parities[3] == {-1, 1}, 'One output-L group can contain distinct row inversion parities'


@pytest.mark.parametrize('damage', ['missing', 'prefix'])
def test_equivariant_owned_registry_requires_all_keys_and_complete_copies(damage, monkeypatch):
    sectors = lifted.ye3_power_equivariant_sector_metadata(_channels(2), max_power=4, target_L_R_values=[2])
    _, tables = _programs(sectors)
    if damage == 'missing':
        tables.pop((4, 2, 2))
    else:
        tables[4, 2, 2] = runtime.symmetric_power_monomial_table(4, 2, 2, product_plan=_plan(4, 2, 2, copies=1))
    def forbidden(*args, **kwargs):raise AssertionError('Incomplete supplied tables must not reconstruct')
    monkeypatch.setattr(couplings, 'symmetric_power_product_plan', forbidden)
    with pytest.raises(ValueError, match='table|multiplicity|complete'):
        lifted.ye3_power_equivariants(torch.ones(2, 3, 5, dtype=torch.float64), _channels(2),
            max_power=4, target_L_R_values=[2], monomial_tables=tables)


def test_scalar_supplied_prefix_cannot_accompany_complete_copy_metadata():
    plan = _plan(4, 3, 0, copies=1)
    table = runtime.symmetric_power_monomial_table(4, 3, 0, product_plan=plan)
    with pytest.raises(ValueError, match='table|multiplicity|complete'):
        lifted.ye3_power_invariants(torch.ones(2, 3, 7, dtype=torch.float64), _channels(3),
            max_power=4, rank_lmin={2: 4, 3: 4, 4: 3}, monomial_tables={(4, 3): table})


def test_owned_full_m_native_forward_and_fresh_dtype_derivatives_no_constructors_hash(monkeypatch):
    from ye3t.runtime import execution_plan
    assert execution_plan._prebuilt_extension() is not None
    channels = _channels(2)
    sectors = lifted.ye3_power_equivariant_sector_metadata(channels, max_power=4, target_L_R_values=[2])
    plans, tables = _programs(sectors)
    original = execution_plan.symmetric_power_monomial_contraction
    calls = []
    def observed(*args, **kwargs):
        calls.append(kwargs['backend'])
        return original(*args, **kwargs)
    def forbidden(*args, **kwargs):raise AssertionError('Owned evaluation must not reconstruct/hash/fallback')
    runtime._COUNT_TABLE_CACHE.clear()
    runtime._symmetric_power_monomial_entries_cpu.cache_clear()
    monkeypatch.setenv('YE3T_REQUIRE_NATIVE', '1')
    monkeypatch.setattr(couplings, 'symmetric_power_product_plan', forbidden)
    monkeypatch.setattr(couplings, '_convention_hash', forbidden)
    for dtype in (torch.float64, torch.float32):
        density = torch.linspace(-.4, .8, 30, dtype=dtype).reshape(2, 3, 5).requires_grad_()
        with monkeypatch.context() as forward_guard:
            forward_guard.setattr(execution_plan, 'symmetric_power_monomial_contraction', observed)
            forward_guard.setattr(execution_plan, 'symmetric_power_monomial_reference', forbidden)
            actual, _, _ = lifted.ye3_power_equivariants(density, channels,
                max_power=4, target_L_R_values=[2], monomial_tables=tables)
        expected = _reference(density, sectors, plans)
        if dtype == torch.float64:
            torch.testing.assert_close(actual[2], expected, atol=2e-12, rtol=2e-12)
        first, = torch.autograd.grad(actual[2].square().sum(), density, create_graph=True)
        second, = torch.autograd.grad(first.square().sum(), density)
        assert torch.isfinite(first).all() and torch.isfinite(second).all()
    assert calls and all(backend == 'auto' for backend in calls)


def test_rank_six_scalar_three_copy_materialization_bounded_separate_lane():
    assert runtime.symmetric_power_output_multiplicity(6, 3, 0) == 3
    plan = _plan(6, 3, 0)
    assert plan.descriptor_count == 3
    values = torch.linspace(-.4, .6, 14, dtype=torch.float64).reshape(2, 7)
    table = runtime.symmetric_power_monomial_table(6, 3, 0, product_plan=plan)
    actual = runtime.symmetric_power_real_tesseral(values, 6, 3, 0, monomial_table=table)
    expected = _polynomial(values, plan).reshape(2, 3)
    torch.testing.assert_close(actual.reshape(2, 3), expected, atol=2e-12, rtol=2e-12)
