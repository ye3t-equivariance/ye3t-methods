"""Persistent descriptor cache through the configured ordinary density basis."""

import hashlib
import shutil

import numpy as np
import pytest
from ase import Atoms

from ye3t import YE3TRepresentation
from ye3t.cache.artifacts import ArtifactCacheMiss
from ye3t_methods import Basis
from ye3t_methods.config import preset_config
from ye3t_methods.ace import lammps_export
from ye3t_methods.atomistic.cache import get_shared_descriptor_build_cache
from ye3t_methods.atomistic.equivariant_calc import descriptor_sets


def _basis(directory, mode):
    assert Basis.__module__ == "ye3t_methods.linear"
    config = preset_config("density", species=["Cu"], cutoff_A=3.5)
    config["basis"]["single_factors"]["radial"] = {
        "family": "pace_chebexp_cos", "cutoff_A": 3.5, "cutoff_width_A": 0.3, "lambda": 0.8,
    }
    config["basis"]["catalogue"]["nmax_per_rank"] = {1: 2, 2: 2, 3: 2, 4: 2}
    config["basis"]["catalogue"]["source_block_partitions_by_rank"] = {
        1: [[1]], 2: [[2], [1, 1]], 3: [[3], [2, 1]], 4: [[4], [3, 1], [2, 2]],
    }
    config["representation"]["uncoupled_factor_inputs"]["l_max_per_rank"] = {
        1: 0, 2: 1, 3: 1, 4: 1,
    }
    config["runtime"].update(evaluator="torch", cache={"mode": mode, "directory": str(directory)})
    return Basis.from_config(
        config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]),
        runtime=config["runtime"],
    )


def _snapshot(directory):
    return {path.relative_to(directory): (path.stat().st_mtime_ns,
                                         hashlib.sha256(path.read_bytes()).hexdigest())
            for path in directory.rglob("*") if path.is_file()}


def _forbidden(*args, **kwargs):
    pytest.fail("A configured read-only cache replay rebuilt catalogue or coefficient data.")


@pytest.mark.fast
def test_configured_ordinary_density_cache_replay_and_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path / "global"))
    monkeypatch.setenv("YE3T_CACHE_MODE", "auto")
    atoms = Atoms("Cu4", positions=[[0, 0, 0], [1.7, 0.1, 0.2], [0.4, 1.8, 0.2], [0.3, 0.5, 2.1]])
    directory = tmp_path / "configured"
    cold = _basis(directory, "auto")
    labels = [label.as_dict() for label in cold.labels]
    assert {label["N"] for label in labels} == {1, 2, 3, 4}
    assert any(any(label["input_angular_momenta"]) for label in labels)
    expected = cold.create(atoms)
    # Canonical labels and supplied coefficient plans live in descriptor artifacts.
    assert not list(directory.glob("artifacts/ordinary_scalar_application/*.json"))
    assert list(directory.glob("artifacts/ace_descriptor_artifacts/*.json"))
    assert list(directory.glob("arrays/*.npz"))
    assert not list(directory.rglob("*.pkl"))
    baseline = _snapshot(directory)

    relocated = tmp_path / "relocated"
    shutil.copytree(directory, relocated)
    snapshots = {directory: baseline, relocated: _snapshot(relocated)}
    assert {path: record[1] for path, record in snapshots[relocated].items()} == {
        path: record[1] for path, record in baseline.items()}
    with monkeypatch.context() as guards:
        guards.setattr(descriptor_sets, "count_couplings", _forbidden)
        guards.setattr(descriptor_sets, "_compiled_scalar_coordinate_library", _forbidden)
        guards.setattr(lammps_export, "compile_ordinary_scalar_catalogue", _forbidden)
        for cache_path in (directory, relocated):
            get_shared_descriptor_build_cache().clear()
            replay = _basis(cache_path, "read_only")
            assert replay.resolution.to_dict()["runtime"]["cache"]["mode"] == "read_only"
            assert replay.resolution.to_dict()["components"] == cold.resolution.to_dict()["components"]
            assert replay.resolution.to_dict()["representation"] == cold.resolution.to_dict()["representation"]
            assert [label.as_dict() for label in replay.labels] == labels
            np.testing.assert_array_equal(replay.create(atoms), expected)
            assert _snapshot(cache_path) == snapshots[cache_path]
        with pytest.raises(ArtifactCacheMiss):
            _basis(tmp_path / "missing", "read_only").labels

    builds = []
    compile_coordinates = descriptor_sets._compiled_scalar_coordinate_library

    def record_build(*args, **kwargs):
        builds.append(1)
        return compile_coordinates(*args, **kwargs)

    monkeypatch.setattr(descriptor_sets, "_compiled_scalar_coordinate_library", record_build)
    for mode in ("off", "off", "refresh"):
        previous_builds = len(builds)
        rebuilt = _basis(directory, mode)
        assert [label.as_dict() for label in rebuilt.labels] == labels
        np.testing.assert_array_equal(rebuilt.create(atoms), expected)
        assert len(builds) > previous_builds
        if mode == "off":
            assert _snapshot(directory) == baseline
    assert _snapshot(directory) != baseline

    empty = tmp_path / "off-empty"
    assert _basis(empty, "off").labels
    assert not _snapshot(empty)
