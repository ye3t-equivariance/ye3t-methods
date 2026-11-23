"""An unbounded request binds only its exact resolved compiler inventory."""

import json

import pytest

from ye3t import couplings
from ye3t_methods.ace.descriptors import YE3TDescriptors


pytestmark = pytest.mark.fast


@pytest.fixture
def compiled_catalogues(monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    catalogue = {
        "nmax_per_rank": {2: 2}, "lmax_per_rank": {2: 0},
        "source_block_partitions_by_rank": {2: [[2]]}, "tag_counts_by_rank": {2: [0]},
        "max_records_per_rank": {2: 2}, "max_features_per_rank": "all",
    }
    union = {
        **catalogue, "additional_source_contents_by_rank": {
            2: [{"channels": [
                {"neighbor_species": "Ni", "radial_channel": 0, "l": 0},
                {"neighbor_species": "Ni", "radial_channel": 1, "l": 0},
            ], "block_sizes": [1, 1]}]},
    }
    capped = {**union, "max_features_per_rank": {2: 1}}
    artifacts = tuple(couplings.compile(couplings.plan(couplings.count(
        couplings.tagged_cauchy_image_request(catalogue=request, species=["Ni"]))))
        for request in (catalogue, union, capped))

    def forbidden(*args, **kwargs):
        pytest.fail("Binding a compiler artifact performed another count or compilation")

    monkeypatch.setattr(couplings, "count", forbidden)
    monkeypatch.setattr(couplings, "compile", forbidden)
    return (catalogue, union, capped), artifacts


def _bind(catalogue, **options):
    return YE3TDescriptors.ye3t_basis({
        "elements": ["Ni"], "backend": "reference",
        "tagged_cauchy_image": {"catalogue": catalogue, "cutoff_A": 3.0,
                               "compiler_validation": "integrity", **options},
    })


@pytest.mark.parametrize("explicit_union, expected", [(0, 2), (1, 3)])
def test_bind_supplied_unbounded_compiler_artifact(compiled_catalogues, explicit_union, expected):
    catalogues, artifacts = compiled_catalogues
    artifact = artifacts[explicit_union]
    report = artifact.plan.report
    assert report.request["catalogue"]["max_features_per_rank"] == {"2": expected}
    descriptor = _bind(catalogues[explicit_union], compiled_artifact=artifact)
    assert descriptor.metadata["tagged_cauchy_image_compiled"] is artifact
    assert descriptor.metadata["feature_count"] == expected


def test_unbounded_binding_rejects_undersized_finite_artifact(compiled_catalogues, tmp_path):
    (_, union, capped), (_, full, limited) = compiled_catalogues
    assert limited.plan.report.raw_label_count == full.plan.report.raw_label_count == 3
    assert limited.plan.report.request["catalogue"]["max_features_per_rank"] == {"2": 1}
    for catalogue, artifact in ((union, limited), (capped, full)):
        with pytest.raises(ValueError, match="Supplied Cauchy artifact request differs"):
            _bind(catalogue, compiled_artifact=artifact)
    cache_key = couplings.tagged_cauchy_image_request(catalogue=union, species=["Ni"])["request_hash"]
    path = tmp_path / (cache_key + ".json")
    path.write_text(json.dumps(full.to_dict()), encoding="utf-8")
    assert _bind(union, compiled_cache_dir=tmp_path).metadata["feature_count"] == 3
    path.write_text(json.dumps(limited.to_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="General tagged compiler cache request mismatch"):
        _bind(union, compiled_cache_dir=tmp_path)
