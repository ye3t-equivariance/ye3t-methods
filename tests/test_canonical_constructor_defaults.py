"""New ordinary constructors select canonical coordinates; old records retain theirs."""

import pickle

import pytest
import torch

from ye3t_methods.atomistic.equivariant_calc import descriptor_sets, ace_eval_v2
from ye3t_methods.atomistic.equivariant_calc.descriptor_sets import DescriptorGenerationSettings
from ye3t_methods.ace.descriptors import ACEDescriptor
from test_canonical_factorized_binding import collection, site_config


def settings(**changes):
    options = dict(ranks=(2,), basis_type="no_charge", elems=("Ni",),
        nmax=(1,), lmax=(1,), lmin=(1,), L_R=0)
    options.update(changes)
    return DescriptorGenerationSettings(**options)


@pytest.mark.parametrize("changes", [{}, {"basis_type": "charge"},
    {"basis_type": "tensor"}, {"basis_type": "magnetic"}, {"aux_lmax": 1},
    {"k_o_max": 1}, {"k_max": (1,)}, {"elems": ("Ni", "Cu")}])
def test_new_settings_default_is_limited_to_ordinary_inputs(changes):
    expected = "legacy_independent" if changes else "canonical_normalized_blocks_v1"
    assert settings(**changes).coordinate_convention == expected


def test_historical_dict_and_pickle_missing_convention_remain_legacy():
    original = settings()
    payload = original.to_dict() if hasattr(original, "to_dict") else original.as_dict()
    payload.pop("coordinate_convention")
    assert DescriptorGenerationSettings.from_dict(payload).coordinate_convention == "legacy_independent"
    del original.__dict__["coordinate_convention"]
    restored = pickle.loads(pickle.dumps(original))
    assert restored.coordinate_convention == "legacy_independent"
    assert restored.ranks == original.ranks


def test_new_count_labels_do_not_construct_coefficients_and_label_recovery_is_legacy(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Coefficient constructor reached during label counting")
    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", forbidden)
    monkeypatch.setattr(descriptor_sets, "compile_scalar_ace_coordinate", forbidden)
    labels = descriptor_sets.enumerate_compact_labels(settings(), use_descriptor_cache=False)
    assert len(labels) == 1
    from ye3t_methods.atomistic.equivariant_calc.rotation_checks import _default_settings_from_labels
    assert _default_settings_from_labels(labels).coordinate_convention == "legacy_independent"


def test_complete_eta_independent_scalar_count():
    from ye3t import couplings
    # AA, AB and BB are three independent complete-content scalar coordinates.
    counts = [couplings.count(content=content, input_Ls=(1, 1), target_L=0,
        target_permutation="trivial", carrier="ACE_density")
        for content in ((1, 1), (1, 2), (2, 2))]
    assert sum(len(tuple(report.labels_for_target(0))) for report in counts) == 3


@pytest.mark.parametrize("rank,ell,L,copies", [(2, 1, 0, 1), (4, 2, 2, 2)])
def test_direct_factory_uses_actual_canonical_compilation(rank, ell, L, copies, monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    calls = []
    compile_coordinate = descriptor_sets.compile_ace_coordinate
    def record(label, **options):
        calls.append(options["coordinate_convention"])
        return compile_coordinate(label, **options)
    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", record)
    config = {"elements": ["Ni"], "ranks": [rank], "nmax": [1],
        "lmax": [ell], "lmin": [ell], "L_R": L,
        "M_R_values": list(range(-L, L+1)), "backend": "pytorch",
        "use_descriptor_cache": False, "site_basis_config": site_config(ell),
        "scalar_coordinate_compiler": {"options": {"constructor_backend": "python"}}}
    built = ACEDescriptor.from_config(config)
    assert built.settings.coordinate_convention == "canonical_normalized_blocks_v1"
    assert calls and set(calls) == {"canonical_normalized_blocks_v1"}
    assert len(built.calculator.labels) == copies
    reference = collection(tuple(built.calculator.labels), L, True)
    complete = descriptor_sets.build_descriptor_specs_from_settings(
        built.calculator.labels, built.settings, built.calculator.coupling_library,
        center_mu_values=(0,), restrict_neighbor_mu=(0,), max_variants_per_label=None)
    specs = tuple(spec for M in range(-L, L+1) for spec in complete.specs_by_M[M])
    raw_specs = tuple(spec for M in range(-L, L+1) for spec in reference.specs_by_M[M])
    assert len(specs) == copies*(2*L+1)
    edges = torch.tensor([[0, 0, 0], [1, 2, 3]])
    types = torch.zeros(4, dtype=torch.long)
    initial = torch.tensor([[.4, .7, .3], [1.1, .2, .8], [.3, -.8, 1.3]], dtype=torch.float64)
    results = []
    for descriptors in (specs, raw_specs):
        positions = initial.clone().requires_grad_(True)
        values = ace_eval_v2.ACECovariantEvaluator(site_config(ell))(
            x_ij=positions, edge_index=edges, atom_types=types, descriptors=descriptors,
            real_if_scalar=False)
        gradient, = torch.autograd.grad(values.abs().square().sum(), positions)
        results.append((values, gradient))
    for actual, expected, tolerance in zip(*results, (1e-12, 2e-11)):
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


def test_legacy_acceleration_explicitly_pins_old_coordinates(monkeypatch):
    received = []
    original = ace_eval_v2.symmetric_power_product_plan
    def record(*args, **options):
        received.append(options["coordinate_convention"])
        return original(*args, **options)
    monkeypatch.setattr(ace_eval_v2, "symmetric_power_product_plan", record)
    plan = ace_eval_v2._complex_symmetric_power_product_plan(2, 1, 0, 0)
    assert received == ["legacy_independent"]
    values = torch.tensor([[.2, .3, .4]], dtype=torch.complex128)
    from ye3t.runtime.symmetric_power import symmetric_power_product_plan_contraction
    actual = symmetric_power_product_plan_contraction(values, plan, backend="reference")
    from ye3t_methods.atomistic.equivariant_calc.ace_symmetric_power import ace_complex_symmetric_power_entries
    expected = values.new_zeros((1, 1))
    for component, indices, coefficient in ace_complex_symmetric_power_entries(2, 1, 0, 0):
        expected[:, component] += coefficient*values[:, list(indices)].prod(-1)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("source", ["raw_settings", "pace_request"])
def test_factory_preserves_explicit_historical_settings_and_requests(source, monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    config = {"elements": ["Ni"], "ranks": [2], "nmax": [1], "lmax": [1],
        "lmin": [1], "L_R": 0, "backend": "pytorch", "use_descriptor_cache": False,
        "site_basis_config": site_config(1)}
    if source == "raw_settings":
        config["settings"] = settings().as_dict()
        config["settings"].pop("coordinate_convention")
    else:
        config["scalar_coordinate_compiler"] = {"options": {
            "coordinate_contract": "pace_compatible_exact", "constructor_backend": "python"}}
    assert ACEDescriptor.from_config(config).settings.coordinate_convention == "legacy_independent"


def test_factory_replays_valid_serialized_historical_coordinate(monkeypatch, tmp_path):
    from ye3t import couplings
    from ye3t_methods.ace.lammps_export import _serialize_scalar_coordinate
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    label = descriptor_sets.enumerate_compact_labels(settings(), use_descriptor_cache=False)[0]
    stored = _serialize_scalar_coordinate(couplings.compile_scalar_ace_coordinate(label))
    request = {"mode": "serialized", "coordinates": [{"compiled_coordinate": stored}]}
    expected_rows = tuple(tuple(row) for row in stored["magnetic_tuples"])
    expected_coefficients = tuple(complex(*value) for value in stored["coefficients"])
    def forbidden(*args, **kwargs):
        pytest.fail("Stored scalar replay reconstructed coefficients")
    config = {"elements": ["Ni"], "ranks": [2], "nmax": [1], "lmax": [1],
        "lmin": [1], "L_R": 0, "backend": "pytorch", "use_descriptor_cache": False,
        "site_basis_config": site_config(1), "compact_labels": (label,)}
    reference = ACEDescriptor.from_config({**config, "settings":
        settings(coordinate_convention="legacy_independent").as_dict()})
    monkeypatch.setattr(descriptor_sets, "compile_scalar_ace_coordinate", forbidden)
    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", forbidden)
    def evaluate(specs):
        positions = torch.tensor([[.4, .7, .3], [1.1, .2, .8]], dtype=torch.float64, requires_grad=True)
        values = ace_eval_v2.ACECovariantEvaluator(site_config(1))(x_ij=positions,
            edge_index=torch.tensor([[0, 0], [1, 2]]), atom_types=torch.zeros(3, dtype=torch.long),
            descriptors=specs, real_if_scalar=True)
        gradient, = torch.autograd.grad(values.sum(), positions)
        return values, gradient
    expected = evaluate(reference.descriptor_specs)
    for key in ("scalar_coordinate_compiler", "_scalar_coordinate_compiler"):
        built = ACEDescriptor.from_config({**config, key: request})
        assert built.settings.coordinate_convention == "legacy_independent"
        assert built.descriptor_specs[0].ms_combinations == expected_rows
        assert built.descriptor_specs[0].coeffs == expected_coefficients
        for actual, wanted, tolerance in zip(evaluate(built.descriptor_specs), expected, (1e-12, 2e-11)):
            torch.testing.assert_close(actual, wanted, atol=tolerance, rtol=tolerance)
    with pytest.raises(ValueError, match="serialized historical"):
        ACEDescriptor.from_config({**config, "settings": settings().as_dict(),
                                   "scalar_coordinate_compiler": request})
    with pytest.raises(ValueError, match="serialized historical"):
        ACEDescriptor.from_config({**config, "coordinate_convention": "canonical_normalized_blocks_v1",
                                   "scalar_coordinate_compiler": request})
