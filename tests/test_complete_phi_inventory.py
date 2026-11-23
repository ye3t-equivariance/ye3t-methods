"""Complete Phi reports support both typed and historical coefficient maps."""

import json

import pytest

from ye3t_methods.ace.descriptors import YE3TDescriptors


pytestmark = pytest.mark.fast


@pytest.mark.parametrize("ell", [0, 1])
def test_complete_phi_reports_mixed_parent_with_existing_coupler(ell, tmp_path):
    channels = [{"n": 1, "l": 0}, {"n": 2, "l": ell}, {"n": 3, "l": 0}]
    descriptor = YE3TDescriptors.phi_complete({
        "elements": ["Ni"],
        "coupling_tree": "balanced",
        "subduction_cache_dir": tmp_path,
        "phi": {
            "cutoff": 3.0,
            "channels": channels,
            "motif_specs": [{
                "name": "decorated_triangle",
                "template": {"name": "triangle", "vertex_count": 3,
                             "edges": [[0, 1], [1, 2], [0, 2]]},
                "channels": channels,
            }],
        },
    })
    report = descriptor.metadata["phi_complete_inventory"]
    assert report["passed"] and report["coupler_validation_passed"]
    json.dumps(report)
    motif, = report["motifs"]
    assert motif["orbit_partition"] == [1, 1, 1]
    assert motif["slot_l_values"] == [0, ell, 0]
    mixed, = [row for row in motif["couplers"] if row["target_partition"] == [2, 1]]
    assert mixed["L_R"] == ell
    assert mixed["multiplicity"] == 2
    assert mixed["angular_map"]
    components = mixed["component_inventory"]
    assert components["all_component_families_present"]
    assert components["alpha_label_count"] == 2
    subduction = mixed["subduction_map"]
    if ell:
        assert components["subduction_map_count"] == 0
        assert subduction["map_kind"] == "typed_joint_factorized_v1"
        young, = subduction["young_tables"]
        assert young["storage"] == "identity_coset_plus_sparse_adjacent_generators_v1"
        assert young["target_tableau_dim"] == young["gamma_count"] == 2
        assert len(young["restricted_values"][0]) == 4
        assert "coset_representatives" not in subduction
    else:
        assert components["subduction_map_count"] > 0
        assert subduction["map_kind"] == "YoungSubductionMap"
