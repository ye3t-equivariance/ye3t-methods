"""Native metadata reuse preserves complete artifact integrity checks."""
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from test_tagged_cauchy_general_workflow import general_descriptor
from ye3t_methods.atomistic import native_model_cache
from ye3t_methods.atomistic.tagged_cauchy_image import TaggedCauchyImageLinearModel
from ye3t_methods.atomistic.tagged_cauchy_native import _TaggedCauchyNativeRuntime, _bundled_native_library_path


def test_file_digest_reuses_unchanged_file_and_detects_replacement(tmp_path, monkeypatch):
    path = tmp_path / "model.json"
    path.write_bytes(b"first")
    native_model_cache._FILE_DIGESTS.clear()
    original = Path.open
    reads = []

    def counted(self, *args, **kwargs):
        if self == path:
            reads.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted)
    first = native_model_cache._file_digest(path)
    assert native_model_cache._file_digest(path) == first
    assert len(reads) == 1
    path.write_bytes(b"other")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
    assert native_model_cache._file_digest(path) != first
    for index in range(20):
        extra = tmp_path / str(index)
        extra.write_bytes(bytes([index]))
        native_model_cache._file_digest(extra)
    assert len(native_model_cache._FILE_DIGESTS) == 16


def test_native_file_metadata_avoids_python_proof_expansion(general_descriptor, tmp_path, monkeypatch):
    library = os.environ.get("YE3T_TAGGED_C_API_LIBRARY") or _bundled_native_library_path()
    if not library or not hasattr(ctypes.CDLL(library), "ye3t_tagged_species_count"):
        pytest.skip("requires the native tagged metadata C ABI")
    evaluator = general_descriptor.metadata["tagged_cauchy_image_evaluator"]
    model = TaggedCauchyImageLinearModel(evaluator,
        {name: np.zeros(evaluator.feature_count) for name in evaluator.species_order},
        {name: 0. for name in evaluator.species_order})
    path = tmp_path / "model.json"
    model.export_lammps(path)

    def forbidden(*args, **kwargs):
        raise AssertionError("Native file metadata must not decode the complete JSON proof in Python")

    monkeypatch.setattr(json, "loads", forbidden)
    runtime = _TaggedCauchyNativeRuntime(path, library_path=library)
    try:
        assert runtime.type_map == evaluator.type_map
        assert runtime.feature_count == evaluator.feature_count
        assert runtime.cutoff == evaluator.cutoff
        atoms = Atoms("HOH", positions=[[0., 0., 0.], [1., .2, .1], [.3, 1.1, -.2]])
        assert runtime.evaluate_atoms(atoms, features_only=True).shape == (3, evaluator.feature_count)
    finally:
        runtime.close()


def test_native_loader_hashes_unconsumed_offline_proof(general_descriptor, tmp_path):
    library = os.environ.get("YE3T_TAGGED_C_API_LIBRARY") or _bundled_native_library_path()
    if not library:
        pytest.skip("requires optional built tagged C ABI library")
    evaluator = general_descriptor.metadata["tagged_cauchy_image_evaluator"]
    model = TaggedCauchyImageLinearModel(evaluator,
        {name: np.zeros(evaluator.feature_count) for name in evaluator.species_order},
        {name: 0. for name in evaluator.species_order})
    path = tmp_path / "model.json"
    model.export_lammps(path)
    original = json.loads(path.read_text())
    corrupted = copy.deepcopy(original)
    corrupted["compiler_artifact"]["payload"]["unused_offline_proof"] = {"tampered": True}
    payload = {key: value for key, value in corrupted.items() if key != "self_hash"}
    corrupted["self_hash"] = hashlib.sha256(json.dumps(payload, sort_keys=True,
        separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    path.write_text(json.dumps(corrupted, sort_keys=True, indent=2) + "\n")
    with pytest.raises(RuntimeError, match="compiler artifact self-hash mismatch"):
        _TaggedCauchyNativeRuntime(path, library_path=library)
