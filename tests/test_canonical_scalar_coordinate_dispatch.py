"""Explicit canonical scalar libraries preserve Core ordered coefficients."""
import numpy as np
import pytest

from ye3t.core.labels import normalize_compact_label
from ye3t_methods.atomistic.equivariant_calc import descriptor_sets


CONVENTION = "canonical_normalized_blocks_v1"


def settings(size=2, ell=1, angular=0):
    return descriptor_sets.DescriptorGenerationSettings(
        ranks=(size,), basis_type="no_charge", elems=("Ni",), nmax=(1,),
        lmax=(ell,), lmin=(0,), L_R=angular,
        M_R_values=tuple(range(-angular, angular+1)), coordinate_convention=CONVENTION)


def labels(size=2, ell=1, angular=0, copies=1):
    return tuple(normalize_compact_label({
        "n_tuple": [1]*size, "l_tuple": [ell]*size, "internal_Ls": [angular],
        "L_R": angular, "tree_type": "balanced", "basis_key": ["sym", angular, copy],
    }) for copy in range(copies))


@pytest.fixture
def cold_origin(monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    from ye3t.core.basis import homogeneous
    from ye3t.representations import young_angular_paths, _compact_typed_angular, builder
    from ye3t.couplings import canonical_ace
    canonical_ace._block_components.cache_clear()
    young_angular_paths.young_angular_path_basis.cache_clear()
    def forbidden(*args, **kwargs):
        raise AssertionError("Canonical scalar library reconstructed historical coefficients.")
    for name in ("homogeneous_basis_states_by_L", "homogeneous_basis_states_by_L_numeric",
                 "_highest_weight_basis", "_highest_weight_basis_numeric"):
        monkeypatch.setattr(homogeneous, name, forbidden)
    monkeypatch.setattr(young_angular_paths, "_symmetric_occupation_path_change", forbidden)
    monkeypatch.setattr(_compact_typed_angular, "prepare_compact_typed_angular_frame", forbidden)
    monkeypatch.setattr(builder, "_exact_domain_nullspace", forbidden)
    monkeypatch.setattr(descriptor_sets, "compile_scalar_ace_coordinate", forbidden)
    compile_coordinate = descriptor_sets.compile_ace_coordinate
    plan = descriptor_sets.plan_couplings
    events = []
    def planned(*args, **kwargs):
        assert kwargs["work_policy"] == "no_coefficients"
        result = plan(*args, **kwargs)
        events.append(("plan", kwargs))
        return result
    def compiled(label, **kwargs):
        assert events and events[0][0] == "plan"
        assert kwargs["coordinate_convention"] == CONVENTION
        events.append(("compile", kwargs))
        return compile_coordinate(label, **kwargs)
    monkeypatch.setattr(descriptor_sets, "plan_couplings", planned)
    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", compiled)
    return events


@pytest.mark.parametrize("size,ell,angular,copies", [(2, 1, 0, 1), (3, 1, 1, 1), (4, 2, 2, 2)])
def test_explicit_canonical_library_retains_full_components_and_copy_records(cold_origin, size, ell, angular, copies):
    selected = labels(size, ell, angular, copies)
    library = descriptor_sets._compiled_scalar_coordinate_library(
        selected, settings(size, ell, angular), None, construction_backend="python")
    assert set(library.data) == set(range(-angular, angular+1))
    metadata = library.metadata["ace_coordinate"]
    assert metadata["coordinate_convention"] == CONVENTION
    assert metadata["local_gauge"] == "young_branching_normalized_cg_paths_v1"
    assert metadata["term_semantics"] == "ordered_magnetic_factors"
    assert metadata["parent_shuffle_factor"] == 1
    assert len(metadata["coordinate_records"]) == copies
    assert [row["label"] for row in metadata["coordinate_records"]] == [label.to_dict() for label in selected]
    for record in metadata["coordinate_records"]:
        assert record["certificate"]["passed"]
        assert record["certificate"]["coordinate_convention"] == CONVENTION
    for magnetic in range(-angular, angular+1):
        for label in selected:
            payload = library.data[magnetic][size][label.full_key()]
            assert payload["rank"] == size
            assert len(payload["ms_combs"]) == len(payload["coeffs"]) > 0
            assert all(sum(word) == magnetic for word in payload["ms_combs"])
    assert [event[0] for event in cold_origin] == ["plan"] + ["compile"]*copies
    if angular == 0:
        payload = library.data[0][2][selected[0].full_key()]
        actual = {tuple(word): complex(*coefficient) for word, coefficient in zip(payload["ms_combs"], payload["coeffs"])}
        assert set(actual) == {(-1, 1), (0, 0), (1, -1)}
        for word, sign in [((-1, 1), 1), ((0, 0), -1), ((1, -1), 1)]:
            np.testing.assert_allclose(actual[word], sign/np.sqrt(3), atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("mode", ["all", "missing_only"])
def test_canonical_scalar_request_forwards_resources_and_constructor(cold_origin, mode):
    options = {"maximum_unique_monomials": 100, "maximum_term_contributions": 1000,
               "maximum_exact_symbolic_bytes": 100000, "maximum_coordinate_bytes": 100000,
               "constructor_backend": "python", "coefficient_materialization": "exact",
               "coordinate_contract": "native_compiled"}
    descriptor_sets._compiled_scalar_coordinate_library(
        labels(), settings(), {"mode": mode, "options": options})
    forwarded = cold_origin[-1][1]
    for name, value in options.items():
        if name not in {"coefficient_materialization", "coordinate_contract"}:
            assert forwarded[name] == value
    assert "coordinate_contract" not in forwarded
    with pytest.raises(MemoryError, match="maximum_coordinate_bytes"):
        descriptor_sets._compiled_scalar_coordinate_library(
            labels(), settings(), {"mode": "all", "options": {"maximum_coordinate_bytes": 1}},
            construction_backend="python")


@pytest.mark.parametrize("options,match", [
    ({"coordinate_contract": "pace_compatible_exact"}, "native_compiled contract"),
    ({"coordinate_contract": "pace_frozen_exact"}, "native_compiled contract"),
    ({"coordinate_contract": "unknown"}, "native_compiled contract"),
    ({"membership_mode": "exact"}, "historical options"),
    ({"collection_tolerance": 1e-12}, "historical options"),
    ({"outer_coefficient_tolerance": 1e-12}, "historical options"),
    ({"coefficient_materialization": "numeric"}, "exact coefficient"),
    ({"constructor_backend": "other"}, "construction backend"),
    ({"unknown_option": 1}, "Unsupported scalar-coordinate"),
])
def test_canonical_scalar_rejects_unsupported_or_historical_options(cold_origin, options, match):
    with pytest.raises(ValueError, match=match):
        descriptor_sets._compiled_scalar_coordinate_library(labels(), settings(), {"options": options})


def test_canonical_scalar_rejects_serialized_coordinates_and_backend_conflict(cold_origin):
    with pytest.raises(ValueError, match="serialized historical"):
        descriptor_sets._compiled_scalar_coordinate_library(
            labels(), settings(), {"mode": "serialized", "coordinates": [{}]})
    with pytest.raises(ValueError, match="conflicts"):
        descriptor_sets._compiled_scalar_coordinate_library(
            labels(), settings(), {"options": {"constructor_backend": "cpp"}}, construction_backend="python")
