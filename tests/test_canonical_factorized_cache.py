"""Frozen coefficient programs survive disk reuse and distinct geometry keys."""
import json

from ye3t import couplings
from ye3t_methods.atomistic.cache.descriptors import DescriptorBuildCache
from ye3t_methods.atomistic.equivariant_calc import descriptor_sets
from ye3t_methods.ace.linear_ace import _descriptor_cache_signature


def artifacts(directory, mode="auto"):
    settings = descriptor_sets.DescriptorGenerationSettings(
        ranks=(4,), basis_type="no_charge", elems=("Ni",), nmax=(1,),
        lmin=(2,), lmax=(2,), L_R=2,
        coordinate_convention="canonical_normalized_blocks_v1")
    labels = couplings.count(content=(1,)*4, input_Ls=(2,)*4, target_L=2,
        target_permutation="trivial", carrier="ACE_density").labels_for_target(2)
    cache = DescriptorBuildCache(cache_dir=directory, cache_mode=mode)
    result = descriptor_sets.compile_descriptor_artifacts(
        settings, compact_labels=labels, descriptor_cache=cache,
        center_mu_values=(0,), restrict_neighbor_mu=(0,), max_variants_per_label=None,
        scalar_coordinate_compiler={"options": {"materialize_rows": False}},
        construction_backend="python")
    return cache, result


def test_frozen_disk_cache_shares_one_program_per_copy_and_forbids_reconstruction(tmp_path, monkeypatch):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path / "core"))
    cache, first = artifacts(tmp_path / "descriptors")
    assert cache.artifact_disk_writes == 1
    labels, library, collection = first
    assert len(labels) == 2
    owners = {id(spec.coefficient_plan) for rows in collection.specs_by_M.values() for spec in rows}
    assert len(owners) == len(labels)
    envelopes = list((tmp_path / "descriptors" / "artifacts" / "ace_descriptor_artifacts").glob("*.json"))
    assert len(envelopes) == 1
    stored = json.loads(envelopes[0].read_text())["payload"]["library"]
    assert len(stored["coefficient_plans"]) == 2
    assert all("coefficient_plan_ref" in record and "coefficient_plan" not in record
               for m_block in stored["data"].values() for rank in m_block.values() for record in rank.values())

    def forbidden(*args, **kwargs):
        raise AssertionError("Disk replay constructed coupling coefficients.")

    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", forbidden)
    reopened, restored = artifacts(tmp_path / "descriptors", "read_only")
    assert reopened.artifact_disk_hits == 1
    assert restored[0] == labels
    replay = restored[2]
    assert len({id(spec.coefficient_plan) for rows in replay.specs_by_M.values() for spec in rows}) == 2
    for m, rows in collection.specs_by_M.items():
        for expected, actual in zip(rows, replay.specs_by_M[m], strict=True):
            assert expected.key == actual.key and expected.channels == actual.channels
            assert expected.coefficient_plan == actual.coefficient_plan


def test_geometry_signatures_separate_canonical_copies_without_rehash(tmp_path, monkeypatch):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path / "core"))
    _, (_, _, collection) = artifacts(tmp_path / "descriptors")
    specs = collection.specs_by_M[0]
    assert specs[0].channels == specs[1].channels
    assert specs[0].ms_combinations == specs[1].ms_combinations == ()
    from ye3t.couplings import canonical_ace

    def forbidden(*args, **kwargs):
        raise AssertionError("Geometry identity rehashed a whole coefficient record.")

    monkeypatch.setattr(canonical_ace, "_stable_hash", forbidden)
    first, second = (_descriptor_cache_signature((spec,)) for spec in specs)
    assert first != second
    assert first[0]["coefficient_plan"]["coefficient_identity"] == specs[0].coefficient_plan["coefficient_identity"]
