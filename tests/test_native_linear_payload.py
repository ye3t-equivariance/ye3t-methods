"""The native scalar boundary retains exact compiler tables and fitted ordering."""

import json

import numpy as np
import pytest

from ye3t import YE3TRepresentation
from ye3t_methods import Basis, LinearModel
from ye3t_methods.native_linear_export import _native_linear_payload

from test_shell_linear import atoms_fixture, basis_from, config as shell_config
from test_tagged_star_v5 import configuration as tagged_config


@pytest.mark.parametrize("mode", ["retained", "pooled_distinct", "pooled_all_assignments"])
def test_tagged_native_payload_uses_compiled_v5_maps(mode, tmp_path, monkeypatch):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    config = tagged_config(mode)
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    width = len(basis.labels)
    model = LinearModel(basis)
    model._fitted = {"beta": (np.arange(width)+0.5).tolist()}
    payload = json.loads(json.dumps(_native_linear_payload(model)))
    assert payload["source_kind"] == "tagged_star"
    assert payload["schema"] == "ye3t_lammps_canonical_linear_source_program_v1"
    assert sum(len(block["readout_columns"]) for block in payload["blocks"]) == width
    assert [column for block in payload["blocks"] for column in block["readout_columns"]] == list(range(width))
    assert all(block["source_realization"]["tag_realization"] == mode for block in payload["blocks"])
    assert all(block["tables"]["schema"] == "ye3t_frozen_cauchy_native_tables_v1"
               for block in payload["blocks"])
    assert payload["beta"] == [model._fitted["beta"]]


def test_shell_native_payload_carries_frozen_radial_transform(tmp_path, monkeypatch):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    basis = basis_from(shell_config(ranks=(2,), shells=2))
    basis.create(atoms_fixture())
    width = len(basis.labels)
    model = LinearModel(basis)
    model._fitted = {"beta": np.arange(width, dtype=float), "fit_metadata": {}}
    payload = json.loads(json.dumps(_native_linear_payload(model)))
    assert payload["source_kind"] == "shell_density"
    assert payload["radial_source"]["schema"].startswith("ye3t_shell_filtered_radial_source_plan_v")
    assert payload["radial_source"]["transforms"]
    assert payload["blocks"][0]["readout_columns"] == list(range(width))
    assert payload["blocks"][0]["tables"]["output_dimension"] == width


def test_tagged_selected_centers_use_one_readout_and_global_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    config = tagged_config("retained")
    config["representation"]["ranks"] = [2]
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: 2}, "l_max_per_rank": {2: 0}}
    factors = config["basis"]["single_factors"]
    factors["species"] = ["H", "He"]
    factors["radial"]["bonds"] = {"H-H": {"cutoff_A": 3.},
        "H-He": {"cutoff_A": 3.}, "He-He": {"cutoff_A": 3.}}
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {2: [1]}
    config["basis"]["catalogue"] = {"nmax_per_rank": {2: 1},
        "source_block_partitions_by_rank": {2: [[2], [1, 1]]},
        "generated_ranks": [], "explicit_labels": [
        {"center": species, "chemical": [species]*2, "radial": [0]*2,
         "angular": [0]*2, "tag_counts": [1]} for species in ("H", "He")]}
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]),
        runtime=config["runtime"])
    width = len(basis.labels)
    model = LinearModel(basis)
    model._fitted = {"beta": (np.arange(width)+0.5).tolist()}
    payload = json.loads(json.dumps(_native_linear_payload(model)))
    assert payload["readout_scope"] == "center_selected_shared"
    assert payload["beta"] == [model._fitted["beta"]]*2
    assert [block["center"] for block in payload["blocks"]] == ["H", "He"]
    assert [column for block in payload["blocks"]
            for column in block["readout_columns"]] == list(range(width))
