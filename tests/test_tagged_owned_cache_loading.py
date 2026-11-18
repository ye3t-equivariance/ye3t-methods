"""Owned compiler-cache decoding reuses its tree and preserves input integrity."""
import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from ase import Atoms

from test_tagged_cauchy_general_workflow import general_descriptor
from ye3t_methods.atomistic.ace.descriptors import YE3TDescriptors
from ye3t_methods.atomistic.representations import YE3TRepresentation


def configuration(descriptor, directory=None, artifact=None):
    tagged = dict(descriptor.metadata["tagged_cauchy_image_config"])
    if directory is not None:
        tagged["compiled_cache_dir"] = directory
    if artifact is not None:
        tagged["compiled_artifact"] = artifact
    return {"representation": YE3TRepresentation.tagged_cauchy_image(),
            "elements": ["H", "O"], "backend": "auto", "tagged_cauchy_image": tagged}


def test_owned_file_tree_is_reused_with_identical_descriptor_values(general_descriptor, monkeypatch):
    original = json.loads
    decoded = []

    def capture(*args, **kwargs):
        value = original(*args, **kwargs)
        if isinstance(value, dict) and {"plan", "payload", "self_hash", "provenance"} <= set(value):
            decoded.append(value)
        return value

    monkeypatch.setattr(json, "loads", capture)
    cached = YE3TDescriptors.ye3t_basis(configuration(general_descriptor))
    compiled = cached.metadata["tagged_cauchy_image_compiled"]
    assert len(decoded) == 1
    # Re-decoding must not retain a second complete proof tree. The file
    # reader owns this dict; normalization can consume its list containers.
    assert compiled.payload is decoded[0]["payload"]
    assert compiled.self_hash == general_descriptor.metadata["tagged_cauchy_image_compiled"].self_hash
    atoms = Atoms("HOH", positions=[[0., 0., 0.], [1., .2, .1], [.3, 1.1, -.2]])
    np.testing.assert_allclose(cached.create(atoms), general_descriptor.create(atoms), rtol=0, atol=0)


def test_supplied_caller_tree_remains_isolated(general_descriptor):
    original = general_descriptor.metadata["tagged_cauchy_image_compiled"]
    supplied = json.loads(json.dumps(original.to_dict()))
    before = copy.deepcopy(supplied)
    cached = YE3TDescriptors.ye3t_basis(configuration(general_descriptor, artifact=supplied))
    assert supplied == before
    assert cached.metadata["tagged_cauchy_image_compiled"].payload is not supplied["payload"]
    assert cached.metadata["tagged_cauchy_image_compiled"].self_hash == original.self_hash


def test_supplied_accepted_object_is_reused_without_serialization(general_descriptor, monkeypatch):
    import ye3t.couplings.tagged_cauchy_image as core
    original = general_descriptor.metadata["tagged_cauchy_image_compiled"]
    def forbidden(*args, **kwargs):
        pytest.fail("Passing an accepted compiler object must not export or rehash it")
    monkeypatch.setattr(type(original), "to_dict", forbidden)
    monkeypatch.setattr(core, "_tagged_artifact_content_hash", forbidden)
    config = configuration(general_descriptor, artifact=original)
    config["tagged_cauchy_image"]["compiler_validation"] = "integrity"
    cached = YE3TDescriptors.ye3t_basis(config)
    assert cached.metadata["tagged_cauchy_image_compiled"] is original


def test_owned_file_tree_still_rejects_changed_proof(general_descriptor, tmp_path):
    original = Path(general_descriptor.metadata["tagged_cauchy_image_config"]["compiled_cache_dir"])
    source = next(original.glob("*.json"))
    destination = tmp_path / source.name
    shutil.copy2(source, destination)
    payload = json.loads(destination.read_text())
    payload["payload"]["unused_proof_tamper"] = True
    destination.write_text(json.dumps(payload, sort_keys=True))
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        YE3TDescriptors.ye3t_basis(configuration(general_descriptor, directory=tmp_path))
