"""Packing and call-local sharing preserve complete canonical derivatives."""

import pytest
import torch
import gc
import weakref

from ye3t import couplings
from ye3t_methods.atomistic.equivariant_calc.ace_eval_v2 import ACECovariantEvaluator
from test_canonical_factorized_binding import collection, site_config


def test_public_summed_multispecies_pair_cutoffs_preserve_physical_bindings():
    import numpy as np
    from ase import Atoms
    from ye3t import YE3TRepresentation
    from ye3t_methods import Basis
    from test_canonical_basis_layout import _basis
    source = _basis("factorized", nmax=2)._construction
    from copy import deepcopy
    basis_config = deepcopy(source["basis"])
    basis_config["single_factors"]["species"] = ["Ni", "Cu"]
    radial = basis_config["single_factors"]["radial"]
    radial["bonds"] = {
        "Ni-Ni": {"cutoff_A": 2.5, "cutoff_width_A": .01, "lambda": .79},
        "Ni-Cu": {"cutoff_A": 1.2, "cutoff_width_A": .01, "lambda": .79},
        "Cu-Ni": {"cutoff_A": 1.2, "cutoff_width_A": .01, "lambda": .79},
        "Cu-Cu": {"cutoff_A": 2., "cutoff_width_A": .01, "lambda": .79}}
    bases = []
    for layout in ("factorized", "expanded"):
        runtime = deepcopy(source["runtime"])
        runtime["construction"]["coefficient_layout"] = layout
        bases.append(Basis.from_config(basis_config, representation=
            YE3TRepresentation.from_config(source["representation"]), runtime=runtime))
    atoms = Atoms("NiCuNi", positions=[[.1, .2, .3], [1.5, .3, .2], [.4, 1., .6]],
                  cell=[4., 4.2, 4.4], pbc=True)
    values, full = bases[0].create(atoms, derivatives=True)
    summed_values, summed = bases[0].create(atoms, derivatives="summed")
    expanded_values, expanded = bases[1].create(atoms, derivatives="summed")
    np.testing.assert_allclose(summed_values, values, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(summed_values, expanded_values, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(summed, full.sum(0), atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(summed, expanded, atol=2e-11, rtol=2e-11)
    specs = bases[0]._descriptor.descriptor_specs
    assert {spec.channels[0].mu0 for spec in specs} == {0, 1}
    assert {channel.mu for spec in specs for channel in spec.channels} == {0, 1}


@pytest.mark.parametrize("geometry", ["periodic", "empty_edges"])
def test_public_scalar_summed_analytic_dispatch_and_workspace_chunks(geometry, monkeypatch):
    import numpy as np
    from ase import Atoms
    from test_canonical_basis_layout import _basis
    from ye3t_methods import linear
    from ye3t_methods.atomistic.equivariant_calc import gradients
    atoms = (Atoms("Ni2", positions=[[.1, .2, .3], [1.05, .3, .2]],
                   cell=[1.7, 1.8, 1.9], pbc=True) if geometry == "periodic" else
             Atoms("Ni2", positions=[[0, 0, 0], [8, 0, 0]], cell=[20, 20, 20]))
    basis, expanded = _basis("factorized", nmax=2), _basis("expanded", nmax=2)
    calls = []
    original = gradients.descriptor_sum_position_jacobian_analytic_product
    def record(*args, **kwargs):
        assert not torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        calls.append(kwargs["chunk_size"])
        return original(*args, **kwargs)
    monkeypatch.setattr(gradients, "descriptor_sum_position_jacobian_analytic_product", record)
    values, full = basis.create(atoms, derivatives=True)
    assert not calls
    expected_values, expected = expanded.create(atoms, derivatives="summed")
    assert not calls
    actual_values, actual = basis.create(atoms, derivatives="summed")
    assert len(calls) == 1
    np.testing.assert_allclose(actual_values, values, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual_values, expected_values, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(actual, full.sum(0), atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-11)
    monkeypatch.setattr(linear, "_DENSITY_SUMMED_SEED_WORKSPACE_BYTES", 1)
    chunk_values, chunk_jacobian = basis.create(atoms, derivatives="summed")
    assert calls[-1] == 1 and len(basis.labels) > 1
    np.testing.assert_allclose(chunk_values, actual_values, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(chunk_jacobian, actual, atol=2e-11, rtol=2e-11)
    if geometry == "empty_edges":
        np.testing.assert_array_equal(actual, np.zeros_like(actual))


def test_inference_warmup_then_fresh_autograd_packed_multiple_copy_full_m(monkeypatch, tmp_path):
    from ye3t.core.labels import normalize_compact_label
    from ye3t.runtime import symmetric_power
    from ye3t_methods.atomistic.equivariant_calc import ace_eval_v2
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(symmetric_power, "_PRODUCT_PLAN_COUNT_TABLE_CACHE", {})
    monkeypatch.setattr(symmetric_power, "_COUNT_TABLE_CACHE", {})
    monkeypatch.setattr(symmetric_power, "_COMBINED_COUNT_TABLE_CACHE", {})
    monkeypatch.setattr(ace_eval_v2, "_CHANNEL_INDEX_TENSOR_CACHE", {})
    labels = tuple(normalize_compact_label({"n_tuple": [1]*4, "l_tuple": [2]*4,
        "internal_Ls": [2], "L_R": 2, "tree_type": "balanced",
        "basis_key": ["sym", 2, copy]}) for copy in range(2))
    compact, expanded = collection(labels, 2, False), collection(labels, 2, True)
    specs = tuple(spec for M in range(-2, 3) for spec in compact.specs_by_M[M])
    rows = tuple(spec for M in range(-2, 3) for spec in expanded.specs_by_M[M])
    evaluator = ACECovariantEvaluator(site_config(2))
    reference = ACECovariantEvaluator(site_config(2))
    edges = torch.tensor([[0, 0, 0], [1, 2, 3]])
    types = torch.zeros(4, dtype=torch.long)
    initial = torch.tensor([[.4, .7, .3], [1.1, .2, .8], [.3, -.8, 1.3]], dtype=torch.float64)
    assert not symmetric_power._PRODUCT_PLAN_COUNT_TABLE_CACHE
    assert not evaluator._compiled_descriptor_cache
    with torch.inference_mode():
        evaluator(x_ij=initial, edge_index=edges, atom_types=types,
            descriptors=specs, real_if_scalar=False)
    assert symmetric_power._PRODUCT_PLAN_COUNT_TABLE_CACHE
    plan = evaluator._compile_descriptors(specs).factorized_plan
    assert len(plan.groups) == 1 and plan.groups[0].schedule.basis_count == 2
    assert plan.groups[0].schedule.component_count == 10
    results = []
    for engine, descriptors in ((evaluator, specs), (reference, rows)):
        positions = (initial + .037).requires_grad_(True)
        values = engine(x_ij=positions, edge_index=edges, atom_types=types,
            descriptors=descriptors, real_if_scalar=False)
        weights = torch.linspace(.1, .9, values.numel(), dtype=torch.float64).reshape(values.shape)
        first, = torch.autograd.grad((values*weights).sum().real, positions, create_graph=True)
        second, = torch.autograd.grad(first.square().sum(), positions)
        results.append((values, first, second))
    for actual, expected, tolerance in zip(*results, (1e-12, 2e-11, 2e-10)):
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("preexisting", [False, True])
def test_real_factorized_schedule_identity_conversion_does_not_retain_weak_key(preexisting):
    from ye3t.core.couplings import FactorizedCoefficientSchedule
    from ye3t_methods.atomistic.equivariant_calc import gradients
    report = couplings.count(content=(1, 1), input_Ls=(1, 1),
        target_L=0, target_permutation="trivial", carrier="ACE_density")
    label = next(iter(report.labels_for_target(0)))
    compiled = couplings.compile_ace_coordinate(label,
        coordinate_convention="canonical_normalized_blocks_v1",
        constructor_backend="python", materialize_rows=False)
    schedule = FactorizedCoefficientSchedule.from_dict(compiled["coefficient_plan"]["outer"]).to_torch(
        device="cpu", dtype=torch.complex128)
    cache = gradients._FACTORIZED_SCHEDULE_DEVICE_CACHE
    key = ("cpu", str(torch.complex128))
    if preexisting:
        cache[schedule] = {key: schedule}
    reference = weakref.ref(schedule)
    output = gradients._factorized_schedule_to_device_cached(
        schedule, device="cpu", dtype=torch.complex128)
    assert output is schedule
    assert schedule not in cache
    del output, schedule
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("spherical", ["real", "complex"])
def test_packed_groups_reuse_blocks_without_retaining_geometry_graph(spherical, monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    report = couplings.count(content=(1, 1, 2, 2), input_Ls=(1,)*4,
        target_L=2, target_permutation="trivial", carrier="ACE_density")
    labels = tuple(report.labels_for_target(2))
    assert len(labels) > 1
    compact, expanded = collection(labels, 2, False), collection(labels, 2, True)
    def select(records):
        result = tuple(spec for M in range(-2, 3) for spec in records.specs_by_M[M])
        return result + (result[-1],)
    specs, rows = select(compact), select(expanded)
    evaluator = ACECovariantEvaluator(site_config(1, spherical))
    reference = ACECovariantEvaluator(site_config(1, spherical))
    edges = torch.tensor([[0, 0, 0], [1, 2, 3]])
    types = torch.zeros(4, dtype=torch.long)
    initial = torch.tensor([[.4, .7, .3], [1.1, .2, .8], [.3, -.8, 1.3]], dtype=torch.float64)
    calls = []
    original = evaluator._block_value_for_factorized_descriptor
    def record(*args, **kwargs):
        calls.append(kwargs["spec"]["_execution_reuse_key"])
        return original(*args, **kwargs)
    monkeypatch.setattr(evaluator, "_block_value_for_factorized_descriptor", record)
    for shift in (0., .07):
        results = []
        calls.clear()
        for engine, descriptors in ((evaluator, specs), (reference, rows)):
            positions = (initial + shift).requires_grad_(True)
            values = engine(x_ij=positions, edge_index=edges, atom_types=types,
                descriptors=descriptors, real_if_scalar=False)
            weights = torch.linspace(.1, .9, values.numel(), dtype=torch.float64).reshape(values.shape)
            first, = torch.autograd.grad((values*weights).sum().real, positions, create_graph=True)
            second, = torch.autograd.grad(first.square().sum(), positions)
            results.append((values, first, second))
        for actual, expected, tolerance in zip(*results, (1e-12, 2e-11, 2e-10)):
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        plan = evaluator._compile_descriptors(specs).factorized_plan
        assert len(plan.groups) < len(labels)
        visits = sum(len(blocks) for group in plan.groups for blocks in group.block_specs)
        assert len(calls) == len(set(calls)) < visits
        assert sum(group.schedule.basis_count for group in plan.groups) == len(labels)
        assert sum(len(group.component_indices) for group in plan.groups) == len(specs)
