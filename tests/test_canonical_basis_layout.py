"""Configured scalar and full-M layouts use the same canonical coordinates."""

import numpy as np
import json
import hashlib
import pytest
from ase import Atoms

from ye3t import YE3TRepresentation
from ye3t_methods import Basis, LinearModel
from ye3t_methods.config import preset_config


def _basis(layout, L=0, evaluator="torch", nmax=1):
    config = preset_config("density", species=["Ni"], cutoff_A=2.5)
    config["representation"].update(ranks=[2], parent={
        "young_lambda": "(N)", "L": L, "parity": "even"})
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: nmax}, "l_max_per_rank": {2: 1}}
    config["basis"]["single_factors"]["radial"] = {
        "family": "pace_chebexp_cos", "cutoff_A": 2.5,
        "cutoff_width_A": .01, "lambda": .79}
    config["basis"]["catalogue"] = {"nmax_per_rank": {2: nmax},
        "source_block_partitions_by_rank": {2: [[2]]}}
    config["runtime"].update(evaluator=evaluator, cache={"mode": "off"},
        construction={"backend": "python", "coefficient_layout": layout})
    return Basis.from_config(config["basis"], representation=
        YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])


@pytest.mark.parametrize("L", [0, 2])
def test_canonical_factorized_and_expanded_coordinates(L):
    atoms = Atoms("Ni3", positions=[[0, 0, 0], [.8, .2, .1], [.1, .9, .3]])
    factorized, expanded = _basis("factorized", L), _basis("expanded", L)
    assert factorized.catalogue.counts() == expanded.catalogue.counts()
    expected = expanded.create(atoms)
    actual = factorized.create(atoms)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
    assert actual.ndim == (2 if L == 0 else 3)
    assert all(spec.coefficient_plan is not None for spec in factorized._descriptor.descriptor_specs)
    assert all(spec.coefficient_plan is None for spec in expanded._descriptor.descriptor_specs)
    assert factorized._coefficient_layout == "factorized"
    assert expanded._coefficient_layout == "expanded"


def test_new_canonical_native_request_has_precise_boundary():
    with pytest.raises(ValueError, match="Torch|torch"):
        _basis("expanded", evaluator="native_cpu").create(
            Atoms("Ni2", positions=[[0, 0, 0], [1, 0, 0]]))


@pytest.mark.parametrize("layout,L", [("factorized", 0), ("expanded", 0),
                                       ("factorized", 2), ("expanded", 2)])
def test_canonical_layout_fit_and_reconstruction_free_replay(layout, L, tmp_path, monkeypatch):
    basis = _basis(layout, L, nmax=2 if L else 1)
    source = basis._construction
    atoms = Atoms("Ni3", positions=[[0, 0, 0], [.8, .2, .1], [.1, .9, .3]])
    values = basis.create(atoms)
    config = {"metadata": {"schema": "ye3t_config_v1", "name": "canonical_layout", "status": "experimental"},
        "basis": source["basis"], "representation": source["representation"], "runtime": source["runtime"],
        "model": {"kind": "linear", "fit": {"solver": "ridge", "alpha": 1e-8},
                  "reference_energy": {"fit_E0": False, "per_species_E0_eV": {"Ni": 0.0}}},
        "targets": {"energy": "energy", "forces": None, "stress": None},
        "validation": {"checks": []}}
    if L:
        config["model"].pop("reference_energy")
        atoms.new_array("target", values.sum(1))
        config["model"]["output"] = {"scope": "per_atom"}
        config["targets"] = {"per_atom": {"key": "target", "input": "real_tesseral", "units": "arbitrary"}}
    else:
        atoms.info["energy"] = float(values.sum() * .37)
    model = LinearModel(basis).fit([atoms], config=config)
    if not L and layout == "expanded":
        with pytest.raises(ValueError, match="require their compiler tables"):
            model.ase_calculator(factorized_descriptor_runtime_policy="auto")
    def evaluate(fitted):
        if L:
            return fitted.predict(atoms)
        probe = atoms.copy()
        probe.set_cell([4, 4, 4])
        probe.calc = fitted.ase_calculator()
        return {"energy": probe.get_potential_energy(), "forces": probe.get_forces(),
                "stress": probe.get_stress()}
    expected = evaluate(model)
    path = model.write(tmp_path / ("model.ye3t.json" if L else "model.pt"))
    if L:
        assert json.loads(path.read_text())["schema"] == (
            "ye3t_methods_density_full_m_per_atom_v3" if layout == "factorized" else
            "ye3t_methods_density_full_m_per_atom_v4")
        payload = json.loads(path.read_text())
        changed = 0
        for rows in payload["compiled_density"]["specs_by_M"]:
            for spec in rows:
                for content, channel in zip(spec["label"]["n_tuple"], spec["channels"]):
                    if content == 1:
                        channel["n"] = 2
                        changed += 1
        assert changed > 0
        def digest(record):
            return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        payload["compiler_hash"] = digest(payload["compiled_density"])
        native = payload["native_property_plan"]
        native["compiler_hash"] = payload["compiler_hash"]
        native["self_hash"] = digest({key: value for key, value in native.items() if key != "self_hash"})
        payload["self_hash"] = digest({key: value for key, value in payload.items() if key != "self_hash"})
        corrupt = tmp_path / "changed_n.ye3t.json"
        corrupt.write_text(json.dumps(payload))
        with pytest.raises(ValueError, match="physical content mapping"):
            LinearModel.read(corrupt)
    from ye3t_methods.atomistic.equivariant_calc import descriptor_sets
    def forbidden(*args, **kwargs):
        raise AssertionError("Saved coordinate replay reconstructed coefficients")
    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", forbidden)
    restored = LinearModel.read(path)
    actual = evaluate(restored)
    for key in expected:
        if isinstance(expected[key], (np.ndarray, float, int)):
            np.testing.assert_allclose(actual[key], expected[key], atol=2e-11, rtol=2e-11)
