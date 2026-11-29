"""Symmetric helper coordinates preserve copies, derivatives and old objects."""

import numpy as np
import pickle
import pytest
import torch

from ye3t import couplings
from ye3t.core.rotation import wigner_D_numeric
from ye3t.core.tesseral import complex_multiplet_to_real_tesseral, real_tesseral_to_complex_multiplet
from ye3t.runtime.symmetric_power import symmetric_power_product_plan_contraction
from ye3t_methods.atomistic import symmetric_power as helpers


CANONICAL = "canonical_normalized_blocks_v1"
LEGACY = "legacy_orthogonal"


def _spec(power, ell, output):
    return helpers.SymmetricPowerFeatureSpec("test_source", ell, power, output, "complete_copies")


def _reference_plan(power, ell, output):
    report = couplings.count(content=(1,)*power, input_Ls=(ell,)*power,
        target_L=output, target_permutation="trivial", carrier="ACE_density")
    labels = tuple(report.labels_for_target(output))
    entries = [{"descriptor_index": copy*(2*output+1)+component,
        "power": power, "input_L": ell, "output_L": output,
        "multiplicity_index": copy, "component_index": component,
        "channel_indices": tuple(range(2*ell+1))}
        for copy, _label in enumerate(labels) for component in range(2*output+1)]
    return couplings.symmetric_power_product_plan(entries,
        descriptor_count=len(entries), channel_count=2*ell+1,
        basis_convention="real_tesseral", coordinate_convention=CANONICAL), len(labels)


@pytest.mark.parametrize("power,ell,output,width", [(4, 2, 2, 10), (3, 3, 3, 14)])
def test_canonical_helper_complete_copy_values_vjp_hvp_and_rotation(power, ell, output, width, monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    plan, copies = _reference_plan(power, ell, output)
    assert copies == 2
    schedule = helpers.build_symmetric_power_runtime_schedule(
        input_L=ell, power=power, output_Ls=(output,))
    projector = helpers.SymmetricPowerFeatureProjector((_spec(power, ell, output),))
    assert schedule.multiplicities == (2,)
    assert schedule.as_dict()["coordinate_convention"] == CANONICAL
    assert projector.as_dict()["coordinate_convention"] == CANONICAL
    assert projector.feature_dim() == projector.as_dict()["feature_dim"] == width
    initial = torch.linspace(-.31, .73, 2*(2*ell+1), dtype=torch.float64).reshape(2, -1)
    results = []
    for operation in (lambda x: projector({ell: x}),
                      lambda x: symmetric_power_product_plan_contraction(x, plan, backend="reference")):
        x = initial.clone().requires_grad_(True)
        values = operation(x)
        weights = torch.linspace(-.2, .8, values.numel(), dtype=torch.float64).reshape(values.shape)
        first, = torch.autograd.grad((values*weights).sum().real, x, create_graph=True)
        direction = torch.linspace(.1, .6, x.numel(), dtype=torch.float64).reshape(x.shape)
        second, = torch.autograd.grad((first*direction).sum(), x)
        results.append((values, first, second))
    assert results[0][0].shape == (2, width)
    for actual, expected, tolerance in zip(*results, (1e-12, 2e-11, 2e-10)):
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    scheduled = helpers.evaluate_symmetric_power_runtime_schedule(initial, schedule)
    torch.testing.assert_close(scheduled[output].reshape(2, -1), results[0][0], atol=1e-12, rtol=1e-12)
    angle = .37
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                         [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    input_complex = real_tesseral_to_complex_multiplet(initial, ell)
    rotated_input = complex_multiplet_to_real_tesseral(
        input_complex @ torch.as_tensor(wigner_D_numeric(ell, rotation).T), ell, range(-ell, ell+1))
    output_complex = real_tesseral_to_complex_multiplet(results[0][0].reshape(2, copies, 2*output+1), output)
    expected_rotation = complex_multiplet_to_real_tesseral(
        output_complex @ torch.as_tensor(wigner_D_numeric(output, rotation).T), output, range(-output, output+1))
    torch.testing.assert_close(projector({ell: rotated_input}).reshape(2, copies, -1),
        expected_rotation, atol=2e-11, rtol=2e-11)


def test_conventions_separate_schedule_cache_and_old_absent_field_objects(monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(helpers, "_RUNTIME_SCHEDULE_CACHE", {})
    options = {"input_L": 2, "power": 4, "output_Ls": (2,)}
    canonical = helpers.build_symmetric_power_runtime_schedule(**options)
    legacy = helpers.build_symmetric_power_runtime_schedule(**options, coordinate_convention=LEGACY)
    assert canonical is not legacy
    assert canonical is helpers.build_symmetric_power_runtime_schedule(**options)
    assert legacy is helpers.build_symmetric_power_runtime_schedule(**options, coordinate_convention=LEGACY)
    old_schedule = helpers.build_symmetric_power_runtime_schedule(**options, coordinate_convention=LEGACY)
    old_schedule.__dict__.pop("coordinate_convention", None)
    old_projector = helpers.SymmetricPowerFeatureProjector((_spec(4, 2, 2),), coordinate_convention=LEGACY)
    old_projector.__dict__.pop("coordinate_convention", None)
    x = torch.linspace(-.2, .7, 10, dtype=torch.float64).reshape(2, 5)
    from ye3t.runtime.symmetric_power import symmetric_power_real_tesseral
    expected = symmetric_power_real_tesseral(x, 4, 2, 2, coordinate_convention=LEGACY).reshape(2, -1)
    torch.testing.assert_close(old_projector({2: x}), expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(helpers.evaluate_symmetric_power_runtime_schedule(x, old_schedule)[2].reshape(2, -1),
        expected, atol=1e-12, rtol=1e-12)
    assert old_projector.as_dict()["coordinate_convention"] == LEGACY
    assert old_schedule.as_dict()["coordinate_convention"] == LEGACY


def test_warm_projector_and_schedule_do_not_reconstruct_or_hash(monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    projector = helpers.SymmetricPowerFeatureProjector((_spec(4, 2, 2),))
    schedule = helpers.build_symmetric_power_runtime_schedule(input_L=2, power=4, output_Ls=(2,))
    x = torch.linspace(-.2, .7, 10, dtype=torch.float64).reshape(2, 5)
    expected = projector({2: x})
    helpers.evaluate_symmetric_power_runtime_schedule(x, schedule)
    def forbidden(*args, **kwargs):
        pytest.fail("Warm symmetric helper reconstructed or hashed coefficients")
    monkeypatch.setattr(couplings, "symmetric_power_product_plan", forbidden)
    monkeypatch.setattr(couplings, "symmetric_power_coefficient_entries", forbidden)
    from ye3t.couplings import canonical_ace
    monkeypatch.setattr(canonical_ace, "_stable_hash", forbidden)
    torch.testing.assert_close(projector({2: x}), expected, atol=0, rtol=0)
    torch.testing.assert_close(helpers.evaluate_symmetric_power_runtime_schedule(x, schedule)[2].reshape(2, -1),
        expected, atol=0, rtol=0)


def test_prepared_helpers_and_pickle_replay_survive_global_coefficient_cache_eviction(monkeypatch, tmp_path):
    from ye3t.runtime import symmetric_power as runtime
    from ye3t.couplings import canonical_ace
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    projector = helpers.SymmetricPowerFeatureProjector((_spec(4, 2, 2),))
    schedule = helpers.build_symmetric_power_runtime_schedule(
        input_L=2, power=4, output_Ls=(2,), include_term_counts=False)
    x = torch.linspace(-.2, .7, 10, dtype=torch.float64).reshape(2, 5)
    expected = projector({2: x})
    expected_single = projector({2: x.float()})
    encoded = pickle.dumps((projector, schedule))
    # This process owns these test caches; live helpers must own their programs.
    for module in (runtime, canonical_ace):
        for value in vars(module).values():
            clear = getattr(value, "cache_clear", None)
            if clear is not None:
                clear()
    monkeypatch.setattr(runtime, "_COUNT_TABLE_CACHE", {})
    monkeypatch.setattr(runtime, "_COMBINED_COUNT_TABLE_CACHE", {})
    monkeypatch.setattr(runtime, "_PRODUCT_PLAN_COUNT_TABLE_CACHE", {})
    def forbidden(*args, **kwargs):
        pytest.fail("A live or replayed helper reconstructed coefficients after eviction")
    monkeypatch.setattr(couplings, "symmetric_power_product_plan", forbidden)
    monkeypatch.setattr(couplings, "symmetric_power_coefficient_entries", forbidden)
    monkeypatch.setattr(canonical_ace, "_stable_hash", forbidden)
    monkeypatch.setattr(canonical_ace, "_block_components", forbidden)
    monkeypatch.setattr(runtime, "_symmetric_power_monomial_entries_cpu", forbidden)
    restored_projector, restored_schedule = pickle.loads(encoded)
    for active_projector, active_schedule in ((projector, schedule), (restored_projector, restored_schedule)):
        torch.testing.assert_close(active_projector({2: x}), expected, atol=0, rtol=0)
        single = active_projector({2: x.float()})
        assert single.dtype == torch.float32 and single.device == x.device
        torch.testing.assert_close(single, expected_single, atol=0, rtol=0)
        torch.testing.assert_close(helpers.evaluate_symmetric_power_runtime_schedule(x, active_schedule)[2].reshape(2, -1),
            expected, atol=0, rtol=0)
        changed = (x+.031).requires_grad_(True)
        value = active_projector({2: changed})
        first, = torch.autograd.grad(value.square().sum(), changed, create_graph=True)
        second, = torch.autograd.grad(first.square().sum(), changed)
        assert torch.isfinite(first).all() and torch.isfinite(second).all()
