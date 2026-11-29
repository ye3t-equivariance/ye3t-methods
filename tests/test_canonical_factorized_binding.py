"""Supplied canonical programs preserve ordered-reference values and derivatives."""
from copy import deepcopy

import pytest
import torch

from ye3t import couplings
from ye3t.core.labels import normalize_compact_label, DescriptorSpec, SingleChannelLabel
from ye3t_methods.atomistic.equivariant_calc import descriptor_sets, ace_eval_v2
from ye3t_methods.atomistic.equivariant_calc.ace_eval_v2 import ACECovariantEvaluator
from ye3t_methods.atomistic.equivariant_calc.site_basis_v2 import SiteBasisConfig


def collection(selected, angular, rows):
    size = selected[0].rank
    settings = descriptor_sets.DescriptorGenerationSettings(
        ranks=(size,), basis_type="no_charge", elems=("Ni",), nmax=(3,),
        lmax=(max(selected[0].l_tuple),), lmin=(0,), L_R=angular,
        coordinate_convention="canonical_normalized_blocks_v1")
    library = descriptor_sets._compiled_scalar_coordinate_library(
        selected, settings, {"options": {"materialize_rows": rows}}, construction_backend="python")
    return descriptor_sets.build_descriptor_specs_from_settings(
        selected, settings, library, center_mu_values=(0,), restrict_neighbor_mu=(0,),
        max_variants_per_label=None)


def site_config(ell, spherical="complex", types=(0,)):
    return SiteBasisConfig(rc=[4.0]*(len(types)**2), lmbda=[.25]*(len(types)**2),
        nradmax=3, lmax=ell, possible_types=types, source_backend="torch", spherical_backend=spherical)


@pytest.mark.parametrize("case", ["scalar", "two_copy", "odd_scalar", "three_vector"])
@pytest.mark.parametrize("spherical", ["complex", "real"])
def test_supplied_program_all_m_values_gradients_and_second_derivatives_match_rows(case, spherical, monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    if case in {"scalar", "two_copy"}:
        size, ell, angular, copies = (2, 1, 0, 1) if case == "scalar" else (4, 2, 2, 2)
        selected = tuple(normalize_compact_label({"n_tuple": [1]*size, "l_tuple": [ell]*size,
            "internal_Ls": [angular], "L_R": angular, "tree_type": "balanced",
            "basis_key": ["sym", angular, copy]}) for copy in range(copies))
    else:
        size, ell, angular = 3, 1, 0 if case == "odd_scalar" else 1
        report = couplings.count(content=(1, 2, 3), input_Ls=(ell,)*size,
            target_L=angular, target_permutation="trivial", carrier="ACE_density")
        selected = (next(label for label in report.labels_for_target(angular)
                         if tuple(label.internal_Ls)[0] == 1),)
    ordered = collection(selected, angular, True)
    from ye3t.couplings import canonical_ace
    def forbidden(*args, **kwargs):
        pytest.fail("Supplied canonical execution reconstructed ordered coefficients or legacy blocks.")
    monkeypatch.setattr(canonical_ace, "_construct_coordinate_rows", forbidden)
    monkeypatch.setattr(canonical_ace, "_block_components", forbidden)
    compact = collection(selected, angular, False)
    for specs in compact.specs_by_M.values():
        assert all(not spec.ms_combinations and not spec.coeffs and spec.coefficient_plan for spec in specs)
    frozen = deepcopy(compact.specs_by_M[0][0].coefficient_plan)
    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", forbidden)
    monkeypatch.setattr(ace_eval_v2, "generate_factorized_coefficient_schedule_for_labels", forbidden)
    monkeypatch.setattr(ace_eval_v2, "generate_real_factorized_coefficient_schedule_for_labels", forbidden)
    monkeypatch.setattr(ace_eval_v2, "_complex_symmetric_power_product_plan", forbidden)
    monkeypatch.setattr(ace_eval_v2, "ace_complex_symmetric_power_entries", forbidden)
    cfg = site_config(ell, spherical)
    # Three independent neighbor directions make the odd three-vector scalar
    # nonzero; a two-neighbor root would hide an incorrect phase in exact zeros.
    edges = torch.tensor([[.4, .7, .3], [1.1, .2, .8], [.3, -.8, 1.3]], dtype=torch.float64)
    indices = torch.tensor([[0, 0, 0], [1, 2, 3]])
    def evaluate(specs_by_m):
        evaluator = ACECovariantEvaluator(cfg)
        displacement = edges.clone().requires_grad_(True)
        values = torch.cat([evaluator(x_ij=displacement, edge_index=indices,
            atom_types=torch.zeros(4, dtype=torch.long), descriptors=specs_by_m[magnetic],
            real_if_scalar=False) for magnetic in range(-angular, angular+1)], dim=1)
        gradient, = torch.autograd.grad(values.abs().square().sum(), displacement, create_graph=True)
        second, = torch.autograd.grad(gradient.square().sum(), displacement)
        return values, gradient, second, evaluator
    reference = evaluate(ordered.specs_by_M)
    actual = evaluate(compact.specs_by_M)
    assert reference[0].abs().max().item() > 1e-12
    for candidate, expected, tolerance in zip(actual[:3], reference[:3], (1e-12, 2e-11, 2e-10)):
        torch.testing.assert_close(candidate, expected, atol=tolerance, rtol=tolerance)
    assert compact.specs_by_M[0][0].coefficient_plan == frozen
    from ye3t.core.couplings import FactorizedCoefficientSchedule
    monkeypatch.setattr(FactorizedCoefficientSchedule, "from_dict", forbidden)
    monkeypatch.setattr(couplings.SymmetricPowerProductPlan, "from_dict", forbidden)
    report = actual[3].precompile_descriptors(compact.specs_by_M[0])
    assert report["compiled_descriptor_cache_status"] == "hit"
    assert report["factorized_descriptor_count"] == len(selected)
    assert report["native_real_sym_power_backend"] == "supplied_canonical_monomial_plan"


def test_no_row_binding_rejects_mixed_channels_explicit_rows_and_missing_program():
    label = normalize_compact_label({"n_tuple": [1, 1], "l_tuple": [1, 1],
        "internal_Ls": [0], "L_R": 0, "tree_type": "balanced", "basis_key": ["sym", 0, 0]})
    spec = collection((label,), 0, False).specs_by_M[0][0]
    evaluator = ACECovariantEvaluator(site_config(1, types=(0, 1)))
    other = SingleChannelLabel(mu0=0, mu=1, kappa0=0, kappa=0, n=1, l=1, m=0)
    mixed = DescriptorSpec(spec.key, spec.label, (spec.channels[0], other), (), (), 0, 0,
                           coefficient_plan=spec.coefficient_plan)
    with pytest.raises(ValueError, match="same physical channel.*materialize_rows=True"):
        evaluator._compile_descriptors((mixed,))
    other_center = SingleChannelLabel(mu0=1, mu=0, kappa0=0, kappa=0, n=1, l=1, m=0)
    mixed_center = DescriptorSpec(spec.key, spec.label, (spec.channels[0], other_center), (), (), 0, 0,
                                 coefficient_plan=spec.coefficient_plan)
    with pytest.raises(ValueError, match="one central species mu0"):
        evaluator._compile_descriptors((mixed_center,))
    with pytest.raises(ValueError, match="materialize_rows=True.*explicit rows"):
        evaluator._compile_descriptors((spec,), explicit_rows=True)
    missing = DescriptorSpec(spec.key, spec.label, spec.channels, (), (), 0, 0)
    with pytest.raises(RuntimeError, match="neither an active.*route"):
        evaluator._compile_descriptors((missing,))
    with pytest.raises(ValueError, match="materialize_rows=True"):
        ACECovariantEvaluator(site_config(1), factorized_descriptor_runtime_policy="off")._compile_descriptors((spec,))
    with pytest.raises(ValueError, match="unsupported native APIs"):
        ACECovariantEvaluator(site_config(1), backend="triton", strict_backend=True)._compile_descriptors((spec,))


def test_no_row_option_is_boolean_and_canonical_only():
    # This rejection specifically exercises the historical coordinate choice.
    settings = descriptor_sets.DescriptorGenerationSettings(ranks=(2,), basis_type="no_charge",
        elems=("Ni",), nmax=(1,), lmax=(1,), lmin=(0,), L_R=0,
        coordinate_convention="legacy_independent")
    with pytest.raises(ValueError, match="requires canonical"):
        descriptor_sets._compiled_scalar_coordinate_library((), settings, {"options": {"materialize_rows": False}})
    canonical = descriptor_sets.DescriptorGenerationSettings.from_dict({
        **settings.as_dict(), "coordinate_convention": "canonical_normalized_blocks_v1"})
    with pytest.raises(ValueError, match="must be a bool"):
        descriptor_sets._compiled_scalar_coordinate_library((), canonical, {"options": {"materialize_rows": 0}})
