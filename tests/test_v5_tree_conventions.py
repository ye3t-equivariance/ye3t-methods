"""Fresh canonical V5 configs and literal saved coefficient conventions."""
import json

import numpy as np
import pytest
from ase import Atoms

from ye3t import couplings, YE3TRepresentation
from ye3t_methods import Basis, LinearModel
from ye3t_methods.config import preset_config


def config(mode="retained", version=None):
    result = preset_config("tagged", species=["H"], cutoff_A=3.)
    result["representation"].update(ranks=[4], uncoupled_factor_inputs={
        "eta_max_per_rank": {4: 1}, "l_max_per_rank": {4: 0}})
    result["basis"]["catalogue"] = dict(nmax_per_rank={4: 1}, source_block_partitions_by_rank={4: [[4]]})
    if version is not None:
        result["basis"]["catalogue"]["angular_basis_backend"] = version
    result["basis"]["tensor_product"] = dict(kind="tagged", tag_realization=mode,
        background_policy="inclusive", tag_counts_per_rank={4: [1]})
    result["runtime"].update(evaluator="reference", cache={"mode": "off"})
    return result


def basis_from(configured):
    return Basis.from_config(configured["basis"],
        representation=YE3TRepresentation.from_config(configured["representation"]), runtime=configured["runtime"])


@pytest.mark.parametrize("mode", ["retained", "pooled_distinct", "pooled_all_assignments"])
@pytest.mark.parametrize("version", [None, "normalized_cg_paths_v1", "normalized_cg_paths_v2"])
def test_selected_version_reaches_coefficient_free_counts_and_all_compiled_blocks(mode, version, monkeypatch):
    basis = basis_from(config(mode, version))
    with monkeypatch.context() as guarded:
        guarded.setattr(couplings, "compile", lambda *a, **k: pytest.fail("counts materialized coefficients"))
        inventory = basis.catalogue.plan().preflight_counts(kind="independent_physical")
        assert inventory["status"] == "exact" and inventory["count"] == 1
    assert len(basis.labels) == 1
    selected = version or "normalized_cg_paths_v2"
    request = basis.cauchy_compiler_request()
    assert request["catalogue"]["angular_basis_backend"] == selected
    for record in basis._tagged_star_compiled["catalogues"]:
        for block in record["compiled"]["source_blocks"]:
            assert block["compiled"]["request"]["angular_basis_backend"] == selected


@pytest.mark.parametrize("version", ["normalized_cg_paths_v1", "normalized_cg_paths_v2"])
def test_saved_omitted_config_selector_replays_actual_numerical_convention(version, tmp_path, monkeypatch):
    basis = basis_from(config(version=version))
    model = LinearModel(basis)
    model._fitted = dict(kind="tagged_star_scalar_v5", beta=[.75]*len(basis.labels), fit_metadata={})
    atoms = Atoms("H3", positions=[[0, 0, 0], [1., .2, 0], [-.4, 1.1, .1]], cell=[6., 6., 6.], pbc=True)
    bindings = {1: {0: ((1, (0, 0, 0)),)}}
    expected = model.predict(atoms, bindings=bindings)
    path = model.write(tmp_path / "model.ye3t.json")
    payload = json.loads(path.read_text())
    payload["construction"]["basis"]["catalogue"].pop("angular_basis_backend")
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(couplings, "compile", lambda *a, **k: pytest.fail("reconstructed saved coefficients"))
    restored = LinearModel.read(path)
    assert restored.basis.cauchy_compiler_request()["catalogue"]["angular_basis_backend"] == version
    for name, value in restored.predict(atoms, bindings=bindings).items():
        np.testing.assert_array_equal(value, expected[name])
    payload["construction"]["basis"]["catalogue"]["angular_basis_backend"] = (
        "normalized_cg_paths_v2" if version.endswith("v1") else "normalized_cg_paths_v1")
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="tree conventions differ"):
        LinearModel.read(path)
