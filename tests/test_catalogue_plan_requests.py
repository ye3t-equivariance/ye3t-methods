import json

import pytest

from ye3t import YE3TRepresentation, couplings
from ye3t.couplings import lifted_cauchy_scalar, tagged_cauchy_general
from ye3t.representations import projectors
from ye3t_methods import Basis
from ye3t_methods.catalogue_planning import _catalogue_plan_request
from ye3t_methods.config import _explicit_tagged_request, _tagged_carrier_catalogue_config

from test_explicit_catalogue_inputs import selected_config
from test_fixed_tag_star_profiles import _inputs
from test_ordered_phi_star import _config as phi_config
from test_public_config import _config as density_config
from test_shell_linear import config as shell_config


pytestmark = pytest.mark.fast


@pytest.fixture
def guard_preparation(monkeypatch):
    def protect():
        def forbidden(*args, **kwargs):
            pytest.fail("Catalogue request preparation attempted label, coefficient, or image work")

        for module, names in (
            (couplings, ("count", "compile")),
            (tagged_cauchy_general, ("_general_count", "_exact_pivot_image")),
            (lifted_cauchy_scalar, ("_role_schur_vectors", "_compile_block_template")),
            (projectors, ("canonical_irrep_matrices", "adjacent_transposition_representation_matrix")),
        ):
            for name in names:
                monkeypatch.setattr(module, name, forbidden)

    return protect


def _first_group(request):
    assert request["family"] == "construction_catalogue"
    component, = request["components"]
    group, = component["groups"]
    return group


def test_density_request_reuses_resolved_complete_contents(guard_preparation):
    rep, config, runtime = density_config()
    rep_payload = rep.to_dict()
    rep_payload["uncoupled_factor_inputs"]["eta_max_per_rank"] = {1: 1, 2: 1}
    rep = YE3TRepresentation.from_config(rep_payload)
    basis = Basis.from_config(config, representation=rep, runtime=runtime)
    payload = basis.resolution.to_dict()
    component = payload["components"][0]
    guard_preparation()
    request = _catalogue_plan_request(basis.resolution)
    group = _first_group(request)
    assert request["species"] == tuple(payload["species"])
    assert group == {
        "center": None, "physical_domain": "independent_density_moments",
        "request": {"family": "fixed_content_catalogue", "carrier": "ACE_density",
                    "target_permutation": "trivial", "target_rotation": {"L_R": 0, "parity": "even", "group": "O3"},
                    "catalogue": {"ranks": component["ranks"],
                                  "content_ids_by_rank": component["active_compiler_content_ids_by_rank"],
                                  "lmax_per_rank": component["lmax_per_rank"],
                                  "eta_max_per_rank": component["eta_max_per_rank"],
                                  "source_block_partitions_by_rank": component["source_block_partitions_by_rank"]}},
    }
    with pytest.raises(MemoryError, match="candidate fixed contents before parity"):
        _catalogue_plan_request(basis.resolution, maximum_fixed_contents=1)


@pytest.mark.parametrize("profile", ["A", "B"])
def test_pooled_request_preserves_legacy_settings_before_feature_resolution(profile, guard_preparation):
    rep, config, runtime = _inputs(profile)
    rep_config = rep.to_dict()
    rep_config["uncoupled_factor_inputs"]["retained_max_per_rank"] = {4: 2}
    rep_config["intermediates"] = {"young_kappa": {"policy": "explicit", "by_block_size": {4: ["(4)"]}},
                                  "block_rotation": {"policy": "explicit", "Lambda_values_by_block_size": {4: [0]}}}
    rep = YE3TRepresentation.from_config(rep_config)
    config["catalogue"]["chemical_patterns_by_rank"] = {4: [["Ni"] * 4]}
    config["catalogue"]["angular_patterns_by_rank"] = {4: [[0] * 4]}
    basis = Basis.from_config(config, representation=rep, runtime=runtime)
    reference = basis.cauchy_compiler_request()
    guard_preparation()
    group = _first_group(_catalogue_plan_request(basis.resolution))
    assert group["center"] is None
    request = group["request"]
    assert request["family"] == reference["family"]
    assert request["species"] == reference["species"]
    assert request["catalogue"] == {**reference["catalogue"], "max_features_per_rank": "all"}
    assert request["catalogue"]["max_records_per_rank"] == {"4": 1}


def test_explicit_root_requests_preserve_normalized_chemistry_and_empty_root(guard_preparation):
    config = selected_config()
    config["basis"]["single_factors"]["species"] = ["O", "H"]
    config["basis"]["catalogue"].update(generated_ranks=[])
    config["basis"]["catalogue"]["explicit_labels"][0]["chemical"] = [1] * 4
    basis = Basis.from_config(config["basis"], representation=YE3TRepresentation.from_config(config["representation"]),
                              runtime=config["runtime"])
    payload = basis.resolution.to_dict()
    component = payload["components"][0]
    reference = {center: _explicit_tagged_request(payload, component, center) for center in payload["species"]}
    legacy = basis.cauchy_compiler_request()
    guard_preparation()
    prepared = _catalogue_plan_request(basis.resolution)
    groups = {group["center"]: group["request"] for group in prepared["components"][0]["groups"]}
    assert groups == reference
    assert set(groups) == {"H", "O"}
    assert groups["H"]["catalogue"]["additional_source_contents_by_rank"] == {}
    assert groups["O"]["catalogue"]["additional_source_contents_by_rank"] == legacy["catalogue"]["additional_source_contents_by_rank"]
    channel, = groups["O"]["catalogue"]["additional_source_contents_by_rank"]["4"][0]["channels"]
    assert channel["neighbor_species"] == "H"


def test_retained_request_preserves_materializer_catalogue_and_target(guard_preparation):
    rep, config, runtime = _inputs("B")
    rep_config = rep.to_dict()
    rep_config["parent"]["L"] = 2
    rep_config["uncoupled_factor_inputs"].update(l_max_per_rank={4: 1}, retained_max_per_rank={4: 2})
    config["catalogue"]["lmax_per_rank"] = {4: 1}
    basis = Basis.from_config(config, representation=YE3TRepresentation.from_config(rep_config), runtime=runtime)
    payload = basis.resolution.to_dict()
    record_cap = sum(row["candidate_fixed_contents_before_parity"]
                     for row in basis.catalogue.repeated_content_summary()["by_component"]["main"])
    reference = couplings.tagged_cauchy_carriers_request(
        catalogue=_tagged_carrier_catalogue_config(payload["components"][0], payload["representation"], record_cap),
        species=payload["species"],
    )
    guard_preparation()
    group = _first_group(_catalogue_plan_request(basis.resolution))
    assert group["request"] == reference
    assert group["physical_domain"] == {"kind": "retained_tagged_source",
                                        "target_rotation": {"L_R": 2, "group": "O3", "parity": "even"}}


@pytest.mark.parametrize("kind", ["explicit_phi", "shell_density"])
def test_unproved_components_retain_actual_compiler_request(kind, guard_preparation):
    if kind == "explicit_phi":
        representation, config, runtime = phi_config()
    else:
        full = shell_config(ranks=(1,))
        representation, config, runtime = full["representation"], full["basis"], full["runtime"]
    basis = Basis.from_config(config, representation=YE3TRepresentation.from_config(representation), runtime=runtime)
    resolved = basis.resolution.to_dict()
    reference = (resolved["components"][0]["compiler_request"] if kind == "explicit_phi"
                 else basis.cauchy_compiler_request())
    guard_preparation()
    prepared = _catalogue_plan_request(basis.resolution)
    assert prepared["components"][0]["kind"] == kind
    group = _first_group(prepared)
    assert group["physical_domain"] == "unproved"
    assert group["reason"]
    request = group["request"]
    if kind == "explicit_phi":
        request = dict(request)
        assert request.pop("metadata") == {"selected_typed_alpha": 12}
    assert json.dumps(request, sort_keys=True) == json.dumps(reference, sort_keys=True)
