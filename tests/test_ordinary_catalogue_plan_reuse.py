"""The ordinary source and its exported coordinates share Core qualification."""

import pytest

from ye3t import couplings
from ye3t.core import _factorized_runtime_cpp
from ye3t.fixed_content import FixedContentModule
from ye3t_methods.ace import catalogue_selection, lammps_export


pytestmark = pytest.mark.fast


def _unexpected(*args, **kwargs):
    pytest.fail("Ordinary catalogue construction repeated legacy count or native probing.")


def test_generated_ordinary_catalogue_reuses_core_reports_and_preserves_bytes(monkeypatch):
    request = {
        "tensor_orders": [2, 3],
        "nmax_by_tensor_order": {2: 2, 3: 3},
        "lmax_by_tensor_order": {2: 1, 3: 1},
        "channel_multiplicity_partitions_by_order": {2: [[2], [1, 1]], 3: [[2, 1], [1, 1, 1]]},
        "target_descriptor_counts": [8],
        "compiler": {"constructor_backend": "python"},
    }
    membership_plans = {}
    legacy_count = couplings.count
    monkeypatch.setattr(_factorized_runtime_cpp, "_prebuilt_extension", _unexpected)
    with monkeypatch.context() as modern_guards:
        modern_guards.setattr(couplings, "count", _unexpected)
        modern_guards.setattr(FixedContentModule, "decompose", _unexpected)
        source, manifest = catalogue_selection.resolve_ordinary_scalar_catalogues(
            request, catalogue_id="reuse", target_parity="even", _membership_plans=membership_plans)
        assert membership_plans
        modern_guards.setattr(lammps_export, "plan_couplings", _unexpected)
        application = lammps_export.compile_ordinary_scalar_catalogue(
            source, "reuse_8", _membership_plans=membership_plans)

    for component in manifest["components"]:
        legacy = legacy_count(content=tuple(component["n"]), input_Ls=tuple(component["l"]),
                              target_L=0, target_permutation="trivial", carrier="ACE_density",
                              tree_schedule="balanced", validation_scope="counts",
                              metadata={"consumer": "ye3t_methods.ace.catalogue_selection"})
        assert component["coupling_convention_hash"] == legacy.convention_hash

    def legacy_membership(**kwargs):
        kwargs.pop("work_policy")
        return legacy_count(**kwargs)

    monkeypatch.setattr(lammps_export, "plan_couplings", legacy_membership)
    expected = lammps_export.compile_ordinary_scalar_catalogue(source, "reuse_8")
    assert application == expected


def test_ordinary_scalar_export_rejects_odd_parity_labels(monkeypatch):
    report = couplings.count(content=(1, 2, 3), input_Ls=(1, 1, 1), target_L=0)
    (label,) = report.labels_for_target()
    source = {"schema": "ye3t_ordinary_scalar_manual_labels_v1",
              "catalogue_id": "odd", "manual_labels": [label.to_dict()]}
    monkeypatch.setattr(FixedContentModule, "decompose", _unexpected)
    with pytest.raises(ValueError, match="require even parity"):
        lammps_export.compile_ordinary_scalar_catalogue(source)
