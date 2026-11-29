"""Methods explicit-row and accelerated descriptor compilation cache isolation."""

import pytest
import torch
from ase import Atoms

from ye3t.core.basis import ExactACELabeler
from ye3t.core.labels import normalize_compact_label
from ye3t_methods.atomistic import YE3TDescriptors
from ye3t_methods.atomistic.equivariant_calc.ace_eval_v2 import ACECovariantEvaluator
from ye3t_methods.atomistic.equivariant_calc.neighbors import neighbor_data_from_ase_atoms


TOL = 1e-11


def test_explicit_row_cache_isolated_from_default_and_rejects_required_schedule():
    evaluator_type = ACECovariantEvaluator
    labels = tuple(map(normalize_compact_label, ExactACELabeler((1, 1), (1, 1)).compact_labels_for_target(0)))
    assert len(labels) == 1 and labels[0].basis_key == ("sym", 0, 0)
    type_map = {"Ni": 0}
    cutoff = 3.5
    # Exercise historical direct-kernel caching; canonical execution has separate tests.
    descriptor = YE3TDescriptors.ace({
        "elements": ["Ni"], "type_map": type_map, "cutoff": cutoff,
        "ranks": [2], "nmax": [1], "lmax": [1], "lmin": [0],
        "L_R": 0, "M_R_values": [0], "basis_type": "no_charge",
        "k_o_max": 0, "k_max": [0], "manual_labels": labels,
        "settings": {"ranks": [2], "basis_type": "no_charge", "elems": ["Ni"],
                     "nmax": [1], "lmax": [1], "lmin": [0], "L_R": 0,
                     "M_R_values": [0], "k_o_max": 0, "k_max": [0], "aux_lmax": 0,
                     "coordinate_convention": "legacy_independent"},
        "max_variants_per_label": 1, "use_descriptor_cache": False,
        "site_basis": {"mode": "explicit", "rc": [cutoff], "lmbda": [0.25]},
        "backend": "pytorch",
    })
    atoms = Atoms("Ni4", positions=[
        [0, 0, 0], [1.4, .2, .1], [-.3, 1.2, .4], [.5, -.2, 1.5],
    ], cell=[8, 8, 8], pbc=False)
    assert all(not str(spec.key).endswith("|physical_eta_bound") for spec in descriptor.descriptor_specs)
    site_config = descriptor.calculator.evaluator.site_basis.cfg
    specs = tuple(descriptor.descriptor_specs)
    neighbors = neighbor_data_from_ase_atoms(atoms, cutoff, type_map)
    geometry = {"x_ij": torch.as_tensor(neighbors.x_ij, dtype=torch.float64),
                "edge_index": torch.as_tensor(neighbors.edge_index, dtype=torch.long),
                "atom_types": torch.as_tensor(neighbors.atom_types, dtype=torch.long)}
    for order in ((False, True), (True, False)):
        evaluator = evaluator_type(site_config, backend="pytorch", factorized_descriptor_runtime_policy="off")
        compiled = {}
        values = {}
        for explicit in order:
            plan = evaluator._compile_descriptors(specs, explicit_rows=explicit)
            assert evaluator.backend_report()["last_compile_cache_status"] == "miss"
            compiled[explicit] = plan
            assert plan.factorized_plan is None
            if explicit:
                assert plan.direct_symmetric_power_plan is None
                assert all(rows.numel() and coeffs.numel()
                           for rows, coeffs in zip(plan.channel_rows_cpu, plan.coeffs_cpu, strict=True))
                _, atomic_base = evaluator._compute_atomic_base(**geometry, compiled=plan)
                values[explicit] = evaluator._contract_atomic_products(
                    plan, atomic_base, descriptor_count=len(specs), real_if_scalar=True, imag_tol=1e-12,
                )
            else:
                assert plan.direct_symmetric_power_plan is not None
                active = plan.direct_symmetric_power_plan.active_descriptor_indices
                assert active and all(not plan.coeffs_cpu[index].numel() for index in active)
                values[explicit] = evaluator(**geometry, descriptors=specs)
        assert compiled[False] is not compiled[True]
        assert evaluator.backend_report()["compiled_descriptor_cache_entries"] == 2
        for explicit in order:
            assert evaluator._compile_descriptors(specs, explicit_rows=explicit) is compiled[explicit]
            assert evaluator.backend_report()["last_compile_cache_status"] == "hit"
        assert torch.isfinite(values[False]).all() and values[False].abs().max() > TOL
        torch.testing.assert_close(values[False], values[True], atol=TOL, rtol=TOL)
    for policy in ("require", "force"):
        evaluator = evaluator_type(site_config, backend="pytorch", factorized_descriptor_runtime_policy=policy)
        with pytest.raises(ValueError, match="Explicit normal-equation rows require an optional factorized runtime policy"):
            evaluator._compile_descriptors(specs, explicit_rows=True)
        assert not evaluator._compiled_descriptor_cache
