"""Standardized tagged multipoles retain their per-rank source selections."""

import json

import numpy as np
import pytest
from ase import Atoms

from ye3t import YE3TRepresentation
from ye3t_methods import Basis
from ye3t_methods.config import preset_config


pytestmark = pytest.mark.fast


@pytest.mark.parametrize("eta_max, expected_count", [(1, 2), (2, 4)])
def test_standard_tagged_multipoles_preserve_input_caps(
        eta_max, expected_count, monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    config = preset_config("tagged", species=["Ni"], cutoff_A=2.4)
    config["representation"]["ranks"] = [2]
    config["representation"]["parent"].update(L=1, parity="odd")
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: eta_max},
        "l_max_per_rank": {2: 1},
        "retained_max_per_rank": {2: 0},
    }
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {2: [0, 1]}
    config["basis"]["catalogue"] = {
        "nmax_per_rank": {2: 2},
        "source_block_partitions_by_rank": {2: [[1, 1]]},
    }
    config["runtime"].update(evaluator="reference", cache={"mode": "off"})
    config["model"] = {}
    config["targets"] = {}
    config["validation"] = {}
    # Both Python rank keys and their serialized JSON form are public inputs.
    if eta_max == 2:
        config = json.loads(json.dumps(config))

    representation = YE3TRepresentation.from_config(config["representation"])
    basis = Basis.from_config(config["basis"], representation=representation,
                              runtime=config["runtime"])
    assert basis.resolution.capability_report["basis_create_available"]
    preview = basis.catalogue.counts()["by_component"]["main"]
    # The zero-tag image has products A_(n,0) A_(n',1): two diagonal
    # radial pairs at eta_max=1, all four ordered radial pairs at eta_max=2.
    assert preview["raw_opportunity_count"] == expected_count
    atoms = Atoms("Ni3", positions=[[0, 0, 0], [1, .1, .2], [.2, 1.2, .3]])
    values = basis.create(atoms)
    assert values.shape == (len(atoms), expected_count, 3)
    assert len(basis.labels) == expected_count
    assert np.isfinite(values).all() and np.linalg.norm(values) > 1e-10
    labels = [label.as_dict() for label in basis.labels]
    assert all(label["N"] == 2 and label["L"] == 1
               and label["target_parity"] == -1 and label["tag_count"] == 0
               for label in labels)
    inverted = atoms.copy()
    inverted.positions *= -1
    np.testing.assert_allclose(basis.create(inverted), -values, rtol=1e-11, atol=1e-12)

    compiled = basis._descriptor.metadata["tagged_cauchy_carriers_compiled"]
    catalogue = compiled["request"]["catalogue"]
    assert catalogue["eta_max_per_rank"] == {"2": eta_max}
    assert catalogue["retained_max_per_rank"] == {"2": 0}
    for source in compiled["sources"]:
        assert source["request"]["tag_count"] == 0
        assert len({(channel["neighbor_species"], channel["radial_channel"])
                    for channel in source["request"]["channels"]}) <= eta_max
