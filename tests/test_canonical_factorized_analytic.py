"""Analytic forces use supplied canonical programs and complete component seeds."""
import pytest
import torch

from ye3t import couplings
from ye3t.core.labels import normalize_compact_label
from ye3t_methods.atomistic.equivariant_calc import ace_eval_v2, gradients
from ye3t_methods.atomistic.equivariant_calc.ace_eval_v2 import ACECovariantEvaluator
from ye3t_methods.atomistic.equivariant_calc.site_basis_v2 import SiteBasisConfig
from test_canonical_factorized_binding import collection, site_config


def coordinate_labels(case):
    if case in {"scalar", "two_copy"}:
        size, ell, angular, copies = (2, 1, 0, 1) if case == "scalar" else (4, 2, 2, 2)
        return tuple(normalize_compact_label({"n_tuple": [1]*size, "l_tuple": [ell]*size,
            "internal_Ls": [angular], "L_R": angular, "tree_type": "balanced",
            "basis_key": ["sym", angular, copy]}) for copy in range(copies)), ell, angular
    angular = 0 if case == "odd_scalar" else 1
    report = couplings.count(content=(1, 2, 3), input_Ls=(1, 1, 1), target_L=angular,
                             target_permutation="trivial", carrier="ACE_density")
    return (next(label for label in report.labels_for_target(angular) if label.internal_Ls[0] == 1),), 1, angular


def forbid_legacy(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Supplied canonical analytic execution reconstructed a legacy coefficient block.")
    for name in ("_complex_symmetric_power_block_reverse", "_complex_symmetric_power_product_plan",
                 "_real_symmetric_power_block_reverse", "ace_real_symmetric_power_table",
                 "_factorized_descriptor_group_linear_form_root_adjoint_native_real",
                 "_factorized_descriptor_group_linear_form_root_adjoint_real"):
        monkeypatch.setattr(gradients, name, forbidden)
    for name in ("_complex_symmetric_power_product_plan", "ace_complex_symmetric_power_entries",
                 "generate_factorized_coefficient_schedule_for_labels"):
        monkeypatch.setattr(ace_eval_v2, name, forbidden)


@pytest.mark.parametrize("case", ["scalar", "two_copy", "odd_scalar", "three_vector"])
@pytest.mark.parametrize("spherical", ["real", "complex"])
@pytest.mark.parametrize("normalization", ["none", "soft_neighbor"])
def test_supplied_analytic_jacobian_linear_force_strain_and_force_loss(
        case, spherical, normalization, monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    selected, ell, angular = coordinate_labels(case)
    ordered = collection(selected, angular, True)
    compact = collection(selected, angular, False)
    raw_specs = tuple(spec for magnetic in range(-angular, angular+1) for spec in ordered.specs_by_M[magnetic])
    specs = tuple(spec for magnetic in range(-angular, angular+1) for spec in compact.specs_by_M[magnetic])
    cfg = site_config(ell, spherical)
    options = {name: getattr(cfg, name) for name in cfg.__record_fields__}
    options.update(atomic_base_normalization=normalization, atomic_base_normalization_epsilon=1e-4)
    cfg = SiteBasisConfig(**options)
    evaluator = ACECovariantEvaluator(cfg)
    reference_evaluator = ACECovariantEvaluator(cfg)
    positions = torch.tensor([[0., 0., 0.], [.4, .7, .3], [1.1, .2, .8], [.3, -.8, 1.3]],
                             dtype=torch.float64, requires_grad=True)
    cell = torch.eye(3, dtype=torch.float64)*7
    edges = torch.tensor([[0, 0, 0], [1, 2, 3]])
    types = torch.zeros(4, dtype=torch.long)
    weights = torch.linspace(-.31, .47, len(specs), dtype=torch.float64).requires_grad_(True)
    displacements = positions[edges[1]]-positions[edges[0]]
    expected = reference_evaluator(x_ij=displacements, edge_index=edges, atom_types=types,
        descriptors=raw_specs, real_if_scalar=False)
    assert expected.abs().max().item() > 1e-12
    reference_gradient, = torch.autograd.grad((expected*weights).sum().real, positions, create_graph=True,
                                             retain_graph=True)
    expected_jacobian = torch.stack([torch.autograd.grad(expected[:, index].sum().real, positions,
        retain_graph=True)[0].reshape(-1) for index in range(len(specs))])
    forbid_legacy(monkeypatch)
    actual, jacobian = gradients.descriptor_sum_position_jacobian_analytic_product(
        evaluator, positions, cell, edges, types, specs, real_if_scalar=False)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(jacobian.real, expected_jacobian, atol=2e-11, rtol=2e-11)
    torch.testing.assert_close(actual[1:], torch.zeros_like(actual[1:]), atol=0, rtol=0)
    linear, analytic_gradient = gradients.descriptor_linear_form_position_vjp(
        evaluator, positions, cell, edges, types, specs, weights, real_if_scalar=False,
        method="analytic_factorized")
    torch.testing.assert_close(linear, (expected*weights).sum(1), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(analytic_gradient, reference_gradient, atol=2e-11, rtol=2e-11)
    # Affine homogeneous strain of this isolated occurrence star: dE/de=R^T grad_R E.
    strain = torch.zeros((3, 3), dtype=torch.float64, requires_grad=True)
    moved = positions @ (torch.eye(3, dtype=torch.float64)+strain)
    strained = reference_evaluator(x_ij=moved[edges[1]]-moved[edges[0]], edge_index=edges,
        atom_types=types, descriptors=raw_specs, real_if_scalar=False)
    reference_strain, = torch.autograd.grad((strained*weights).sum().real, strain, retain_graph=True)
    torch.testing.assert_close(positions.T @ analytic_gradient, reference_strain, atol=2e-11, rtol=2e-11)
    loss_gradients = torch.autograd.grad(analytic_gradient.square().sum(), (positions, weights), retain_graph=True)
    reference_loss_gradients = torch.autograd.grad(reference_gradient.square().sum(), (positions, weights), retain_graph=True)
    for loss_gradient, reference_loss_gradient in zip(loss_gradients, reference_loss_gradients):
        torch.testing.assert_close(loss_gradient, reference_loss_gradient, atol=2e-10, rtol=2e-10)
    bound = evaluator._compile_descriptors(specs).factorized_plan
    assert sum(group.schedule.basis_count for group in bound.groups) == len(selected)
    assert sum(group.schedule.component_count for group in bound.groups) == len(selected)*(2*angular+1)
    assert sum(len(group.descriptor_indices) for group in bound.groups) == len(selected)*(2*angular+1)


def test_supplied_analytic_position_hvp_matches_ordered_autograd_boundary():
    """Preserve the primitive position-HVP regression against energy autograd."""
    selected, ell, angular = coordinate_labels("scalar")
    raw_specs = collection(selected, angular, True).specs_by_M[0]
    specs = collection(selected, angular, False).specs_by_M[0]
    options = {name: getattr(site_config(ell, "real"), name)
               for name in SiteBasisConfig.__record_fields__}
    options.update(atomic_base_normalization="none", atomic_base_normalization_epsilon=1e-4)
    cfg = SiteBasisConfig(**options)
    positions = torch.tensor([[0., 0., 0.], [.4, .7, .3], [1.1, .2, .8], [.3, -.8, 1.3]],
                             dtype=torch.float64, requires_grad=True)
    edges = torch.tensor([[0, 0, 0], [1, 2, 3]])
    types = torch.zeros(4, dtype=torch.long)
    weight = torch.tensor([-.31], dtype=torch.float64, requires_grad=True)
    expected = ACECovariantEvaluator(cfg)(x_ij=positions[edges[1]]-positions[edges[0]],
        edge_index=edges, atom_types=types, descriptors=raw_specs, real_if_scalar=False)
    expected_force, = torch.autograd.grad((expected*weight).sum().real, positions, create_graph=True)
    _linear, actual_force = gradients.descriptor_linear_form_position_vjp(
        ACECovariantEvaluator(cfg), positions, torch.eye(3, dtype=torch.float64)*7,
        edges, types, specs, weight, real_if_scalar=False, method="analytic_factorized")
    actual_hvp, = torch.autograd.grad(actual_force.square().sum(), positions)
    expected_hvp, = torch.autograd.grad(expected_force.square().sum(), positions)
    torch.testing.assert_close(actual_hvp, expected_hvp, atol=2e-10, rtol=2e-10)


def test_full_m_binding_decodes_and_executes_once_with_repeated_selected_components(monkeypatch):
    from ye3t.core.couplings import FactorizedCoefficientSchedule
    selected, ell, angular = coordinate_labels("two_copy")
    complete = collection(selected[:1], angular, False)
    # Preserve order and duplicate the positive-M output, testing additive reverse seeds.
    specs = tuple(complete.specs_by_M[magnetic][0] for magnetic in (2, -2, 0, 2))
    original = FactorizedCoefficientSchedule.from_dict
    calls = []
    def decoded(payload):
        calls.append(payload)
        return original(payload)
    monkeypatch.setattr(FactorizedCoefficientSchedule, "from_dict", decoded)
    evaluator = ACECovariantEvaluator(site_config(ell))
    compiled = evaluator._compile_descriptors(specs)
    assert len(calls) == 1 and len(compiled.factorized_plan.groups) == 1
    group = compiled.factorized_plan.groups[0]
    assert group.component_indices == (4, 0, 2, 4)
    atomic = torch.linspace(-.4, .8, 2*len(compiled.channels), dtype=torch.float64).reshape(2, -1).to(torch.complex128)
    atomic.requires_grad_(True)
    blocks = []
    forward = evaluator._block_value_for_factorized_descriptor
    def watched(*args, **kwargs):
        blocks.append(kwargs["spec"])
        return forward(*args, **kwargs)
    monkeypatch.setattr(evaluator, "_block_value_for_factorized_descriptor", watched)
    values = evaluator._contract_atomic_products(compiled, atomic, descriptor_count=len(specs),
                                                 real_if_scalar=False, imag_tol=1e-12)
    assert len(blocks) == 1
    seeds = torch.tensor([[[.2, -.7, .3, .9], [-.4, .1, .8, .6]]], dtype=torch.complex128)
    expected, = torch.autograd.grad((values*seeds[0]).sum().real, atomic)
    _values, reverse = gradients._factorized_descriptor_plan_root_adjoint(
        evaluator, compiled.factorized_plan, atomic, seeds)
    torch.testing.assert_close(reverse[0].conj(), expected, atol=2e-11, rtol=2e-11)
    assert evaluator._compile_descriptors(specs) is compiled and len(calls) == 1
