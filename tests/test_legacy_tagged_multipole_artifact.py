"""Historical omitted caps replay exactly in their stored coordinate system."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest
from ase import Atoms

from ye3t import YE3TRepresentation, couplings
from ye3t_methods import Basis, LinearModel, linear
from ye3t_methods.config import preset_config


pytestmark = pytest.mark.fast
CAPS = {"eta_max_per_rank", "retained_max_per_rank"}


def _write(path, payload):
    payload["self_hash"] = hashlib.sha256(linear._full_m_canonical_bytes(
        {key: value for key, value in payload.items() if key != "self_hash"})).hexdigest()
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def historical_model(tmp_path, monkeypatch):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    config = preset_config("tagged", species=["Ni"], cutoff_A=2.4)
    config["representation"]["ranks"] = [2]
    config["representation"]["parent"].update(L=1, parity="odd")
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: 2}, "l_max_per_rank": {2: 1}, "retained_max_per_rank": {2: 0},
    }
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {2: [0, 1]}
    config["basis"]["catalogue"] = {
        "nmax_per_rank": {2: 2}, "source_block_partitions_by_rank": {2: [[1, 1]]},
    }
    config["runtime"].update(evaluator="reference", cache={"mode": "off"})
    config["model"] = {"kind": "linear", "output": {"scope": "per_atom"},
                       "fit": {"solver": "ridge", "alpha": 0.0}}
    config["targets"] = {"per_atom": {"key": "dipoles", "input": "real_tesseral", "units": "fixture"}}
    config["validation"] = {"checks": []}
    representation = YE3TRepresentation.from_config(config["representation"])
    catalogue_builder = linear._tagged_carrier_catalogue_config

    def historical_catalogue(*args, **kwargs):
        return {key: value for key, value in catalogue_builder(*args, **kwargs).items()
                if key not in CAPS}

    frames = [Atoms("Ni4", positions=[
        [0, 0, 0], [1.0 + shift, .2, .1],
        [.1, 1.2 - shift, .2], [.2, .1, 1.3 + shift],
    ]) for shift in (0.0, .12, -.09)]
    with monkeypatch.context() as historical:
        historical.setattr(linear, "_tagged_carrier_catalogue_config", historical_catalogue)
        basis = Basis.from_config(config["basis"], representation=representation,
                                  runtime=config["runtime"])
        for frame in frames:
            values = basis.create(frame)
            assert values.shape == (4, 2, 3)
            frame.new_array("dipoles", np.einsum("nfm,f->nm", values, [0.4, 1.2]))
        model = LinearModel(basis).fit(frames, config=config)
        path = model.write(tmp_path / "historical.ye3t.json")
    return config, json.loads(path.read_text(encoding="utf-8")), model, frames[0]


@pytest.mark.parametrize("version", [1, 2])
def test_replay_reproduces_and_resaves_historical_coordinates(
        historical_model, version, monkeypatch, tmp_path):
    config, payload, original, frame = historical_model
    if version == 1:
        payload["schema"] = "ye3t_methods_tagged_full_m_per_atom_v1"
        payload.pop("native_property_plan")
    path = _write(tmp_path / "versioned.ye3t.json", payload)
    fresh = Basis.from_config(config["basis"], runtime=config["runtime"],
                              representation=YE3TRepresentation.from_config(config["representation"]))
    assert fresh.create(frame).shape == (4, 4, 3)

    def forbidden(*args, **kwargs):
        pytest.fail("A restored full-M artifact recompiled its embedded collection")

    monkeypatch.setattr(couplings, "compile", forbidden)
    restored = LinearModel.read(path)
    assert restored.basis.resolution.sha256 == payload["resolution_sha256"]
    history = restored.basis.resolved["historical_tagged_source"]
    assert history["artifact_schema"] == payload["schema"]
    assert history["requested_caps"] == {"eta_max_per_rank": {"2": 2},
                                         "retained_max_per_rank": {"2": 0}}
    assert history["effective_compiler_request"] == payload["compiled_catalogue"]["request"]
    expected = original.predict(frame)["mean_real_tesseral"]
    raw_report = couplings.count(payload["compiled_catalogue"]["request"])
    raw_count = sum(label["target_L"] == 1 and label["target_parity"] == -1
                    for candidate in raw_report["candidate_records"]
                    for label in couplings.count(candidate["request"])["labels"])
    resaved = restored.write(tmp_path / "resaved.ye3t.json")
    for checked in (restored, LinearModel.read(resaved)):
        assert [label.identity for label in checked.labels] == payload["selected_coordinate_ids"]
        counts = checked.basis.catalogue.counts()["by_component"]["main"]
        assert counts["exact_image_count"] == len(checked.labels) == 2
        assert counts["groups"][0]["original_certification_required_coefficients"] is True
        changed_limit = checked.basis.catalogue.counts(maximum_fixed_contents=12)
        assert changed_limit["by_component"]["main"]["exact_image_count"] == 2
        bound = checked.basis.catalogue.plan(maximum_fixed_contents=12)
        abstract = bound.preflight_counts(kind="abstract")
        assert abstract["count"] == raw_count
        stored = bound.to_dict()["request"]["components"][0]["groups"][0]["request"]
        assert json.loads(json.dumps(stored)) == payload["compiled_catalogue"]["request"]
        np.testing.assert_array_equal(checked._fitted["beta"], payload["fit"]["beta"])
        np.testing.assert_array_equal(checked.predict(frame)["mean_real_tesseral"], expected)


def test_historical_reader_still_rejects_changed_caps_request_and_coordinates(historical_model, tmp_path):
    _config, original, _model, _frame = historical_model
    path = tmp_path / "invalid.ye3t.json"
    invalid = deepcopy(original)
    invalid["construction"]["representation"]["uncoupled_factor_inputs"]["retained_max_per_rank"]["2"] = 1
    with pytest.raises(ValueError, match="basis resolution hash mismatch"):
        LinearModel.read(_write(path, invalid))

    invalid = deepcopy(original)
    compiled = invalid["compiled_catalogue"]
    request = compiled["request"]
    compiled["request"] = couplings.tagged_cauchy_carriers_request(
        catalogue={**request["catalogue"], "max_records_per_rank": 7},
        species=request["species"])
    compiled["self_hash"] = hashlib.sha256(linear._full_m_canonical_bytes(
        {key: value for key, value in compiled.items() if key != "self_hash"})).hexdigest()
    with pytest.raises(ValueError, match="Embedded tagged carrier catalogue hash or request mismatch"):
        LinearModel.read(_write(path, invalid))

    invalid = deepcopy(original)
    invalid["selected_coordinate_ids"].reverse()
    with pytest.raises(ValueError, match="compiler plan or selected coordinates changed"):
        LinearModel.read(_write(path, invalid))

    invalid = deepcopy(original)
    invalid["fit"]["beta"].append(0.0)
    with pytest.raises(ValueError, match="fitted columns or coefficients changed"):
        LinearModel.read(_write(path, invalid))

    invalid = deepcopy(original)
    invalid["schema"] = "ye3t_methods_tagged_full_m_per_atom_v1"
    invalid.pop("native_property_plan")
    invalid["fit"]["fit_metadata"]["resolved_fit_config_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="saved fit request hash"):
        LinearModel.read(_write(path, invalid))
