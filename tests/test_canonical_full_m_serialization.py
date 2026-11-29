"""Compact full-M records retain shared numerical programs and application phase."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from ye3t import couplings
from ye3t_methods import linear
from ye3t_methods.atomistic.equivariant_calc.descriptor_sets import (
    DescriptorGenerationSettings, compile_descriptor_artifacts)
from ye3t_methods.atomistic.equivariant_calc.site_basis_v2 import SiteBasisConfig


def compiled_record():
    labels = tuple(couplings.count(content=(1,)*4, input_Ls=(2,)*4, target_L=2,
        target_permutation="trivial", carrier="ACE_density").labels_for_target(2))
    settings = DescriptorGenerationSettings(ranks=(4,), basis_type="no_charge", elems=("Ni",),
        nmax=(1,), lmin=(2,), lmax=(2,), L_R=2,
        coordinate_convention="canonical_normalized_blocks_v1")
    _, _, collection = compile_descriptor_artifacts(
        settings, compact_labels=labels, use_descriptor_cache=False,
        center_mu_values=(0,), restrict_neighbor_mu=(0,), max_variants_per_label=None,
        scalar_coordinate_compiler={"options": {"materialize_rows": False}}, construction_backend="python")
    site = SiteBasisConfig(rc=[4.], lmbda=[.25], nradmax=1, lmax=2,
                           possible_types=(0,), source_backend="torch")
    calculator = SimpleNamespace(labels=labels, site_basis_config=site)
    ordered = tuple(collection.specs_by_M[m] for m in range(-2, 3))
    return calculator, ordered


def test_full_m_record_stores_each_canonical_program_once_without_rehash(monkeypatch):
    calculator, ordered = compiled_record()
    from ye3t.couplings import canonical_ace

    def forbidden(*args, **kwargs):
        raise AssertionError("Internal artifact preparation reconstructed or rehashed coefficient data.")

    monkeypatch.setattr(couplings, "compile_ace_coordinate", forbidden)
    monkeypatch.setattr(canonical_ace, "_stable_hash", forbidden)
    record = linear._density_full_m_compiler_record(calculator, ordered)
    assert record["schema"] == "ye3t_density_full_m_compiler_v2"
    assert record["coupled_phase_convention"] == "ye3t_global_real_form_phase_v1"
    assert len(record["coefficient_plans"]) == 2
    for rows in record["specs_by_M"]:
        assert [row["coefficient_plan_ref"] for row in rows] == [0, 1]
        assert all(row["coupled_phase"] == [1., 0.] and row["ms_combinations"] == [] and row["coeffs"] == []
                   for row in rows)
    restored = json.loads(json.dumps(record))
    assert len(restored["coefficient_plans"]) == 2
    assert linear._density_full_m_coefficient_hash(ordered) != linear._density_full_m_coefficient_hash(
        tuple(tuple(reversed(rows)) for rows in ordered))


def test_property_record_preserves_frozen_references_phase_and_readout():
    calculator, ordered = compiled_record()
    record = linear._density_full_m_compiler_record(calculator, ordered)
    basis = SimpleNamespace(_density_full_m_compiled_record=record,
        labels=tuple(SimpleNamespace(identity="coordinate-"+str(index)) for index in range(2)),
        elements=("Ni",), _density_full_m_plan_hash="compiler-record",
        _density_full_m_convention_hash="real-form",
        _resolved={"components": [{"physical_eta_by_center": {"Ni": []},
                                   "single_factors": {"radial": {"cutoff_A": 4.}}}]})
    convention = {"L": 2, "parity": "even", "M_values": list(range(-2, 3))}
    fitted = {"beta": np.asarray([.4, -.7])}
    result = linear._density_full_m_property_plan(basis, fitted, convention)
    assert result["schema"] == "ye3t_density_full_m_native_property_plan_v2"
    assert result["coefficient_layout"] == "frozen_canonical_factorized"
    assert [feature["coefficient_plan_ref"] for feature in result["features"]] == [0, 1]
    assert all(feature["coupled_phase"] == [1., 0.] for feature in result["features"])
    assert result["readout"]["coefficients"] == [.4, -.7]


def test_torch_descriptor_record_roundtrip_preserves_owned_coefficients(tmp_path):
    _, ordered = compiled_record()
    target = tmp_path / "descriptor_specs.pt"
    torch.save({"specs": ordered}, target)
    restored = torch.load(target, weights_only=False)["specs"]
    for original, rows in zip(ordered, restored, strict=True):
        for expected, actual in zip(original, rows, strict=True):
            assert actual.key == expected.key
            assert actual.channels == expected.channels
            assert actual.coefficient_plan == expected.coefficient_plan
            assert not actual.ms_combinations and not actual.coeffs


@pytest.mark.parametrize("rank,angular,nmax,lmax,partition", [(4, 2, 1, 2, [4]), (2, 1, 2, 1, [1, 1])])
def test_frozen_full_m_model_fits_and_replays_without_coefficients_or_proof_loops(
        tmp_path, monkeypatch, rank, angular, nmax, lmax, partition):
    from ye3t import YE3TRepresentation
    from ye3t_methods import Basis, LinearModel
    from ye3t.couplings import canonical_ace
    from ye3t_methods.atomistic.equivariant_calc import descriptor_sets

    representation = YE3TRepresentation.from_config({
        "group": "O3", "ranks": [rank], "parent": {"young_lambda": "(N)", "L": angular, "parity": "even"},
        "factorization": "cauchy", "subspace": "full",
        "uncoupled_factor_inputs": {"eta_count_per_rank": {rank: nmax}, "l_max_per_rank": {rank: lmax}},
        "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}}})
    basis = Basis.from_config({
        "single_factors": {"species": ["Ni"], "chemical": {"kind": "explicit"},
            "radial": {"family": "pace_chebexp_cos", "cutoff_A": 1.4, "cutoff_width_A": .01, "lambda": .79}},
        "tensor_product": {"kind": "density"},
        "catalogue": {"ranks": [rank], "nmax_per_rank": {rank: nmax}, "lmax_per_rank": {rank: lmax},
                      "source_block_partitions_by_rank": {rank: [partition]}}},
        representation=representation, runtime={"evaluator": "torch", "neighbors": "ase", "cache": {"mode": "off"}})

    def forbidden(*args, **kwargs):
        raise AssertionError("Frozen full-M workflow reconstructed rows or repeated a mathematical proof.")

    monkeypatch.setattr(canonical_ace, "_construct_coordinate_rows", forbidden)
    monkeypatch.setattr(linear, "_validate_density_full_m_intertwiner", forbidden)
    # Exercise the prepared internal integration seam while the public
    # coefficient-format spelling/default is awaiting user review.
    basis._materialize_density_multiplets(basis._resolved["components"][0], _canonical_factorized=True)
    assert basis._density_full_m_compiled_record["schema"] == "ye3t_density_full_m_compiler_v2"
    beta = np.linspace(.2, .6, len(basis.labels))
    frames = []
    for shift in (0., .08, -.06):
        atoms = Atoms("Ni3", positions=[[0, 0, 0], [.8+shift, .2, .1], [.1, .9-shift, .3]])
        atoms.new_array("target", np.einsum("nfm,f->nm", basis.create(atoms), beta))
        frames.append(atoms)
    construction = basis._construction
    request = {"metadata": {"schema": "ye3t_config_v1", "name": "canonical_full_m", "status": "experimental"},
        "basis": construction["basis"], "representation": construction["representation"], "runtime": construction["runtime"],
        "model": {"kind": "linear", "output": {"scope": "per_atom"}, "fit": {"solver": "ridge", "alpha": 0.}},
        "targets": {"per_atom": {"key": "target", "input": "real_tesseral", "units": "arbitrary"}},
        "validation": {"checks": ["round_trip"]}}
    model = LinearModel(basis).fit(frames, config=request)
    saved = model.write(tmp_path / "canonical.ye3t.json")
    payload = json.loads(saved.read_text())
    assert payload["schema"] == "ye3t_methods_density_full_m_per_atom_v3"
    assert payload["native_property_plan"]["schema"] == "ye3t_density_full_m_native_property_plan_v2"
    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", forbidden)
    monkeypatch.setattr(couplings, "compile_ace_coordinate", forbidden)
    restored = LinearModel.read(saved)
    expected = model.predict(frames[0])["mean_real_tesseral"]
    actual = restored.predict(frames[0])["mean_real_tesseral"]
    np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=2e-10)
    with monkeypatch.context() as warm:
        warm.setattr(canonical_ace, "_stable_hash", forbidden)
        np.testing.assert_array_equal(restored.predict(frames[0])["mean_real_tesseral"], actual)
    compiled = payload["compiled_density"]
    raw = compiled["specs_by_M"][0][0]
    if len(compiled["coefficient_plans"]) > 1:
        raw["coefficient_plan_ref"] = (raw["coefficient_plan_ref"]+1) % len(compiled["coefficient_plans"])
    else:
        raw["coupled_phase"] = [-value for value in raw["coupled_phase"]]
    import hashlib
    payload["compiler_hash"] = hashlib.sha256(linear._full_m_canonical_bytes(compiled)).hexdigest()
    payload["self_hash"] = hashlib.sha256(linear._full_m_canonical_bytes(
        {name: value for name, value in payload.items() if name != "self_hash"})).hexdigest()
    corrupted = tmp_path / "wrong_program.ye3t.json"
    corrupted.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="binding or phase"):
        LinearModel.read(corrupted)
