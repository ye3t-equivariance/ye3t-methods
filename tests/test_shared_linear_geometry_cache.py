"""Geometry reuse excludes targets and preserves source and derivative identity."""
import importlib
import weakref

import numpy as np
import pytest
from ase import Atoms
from ye3t_methods.atomistic.cache.linear_regression import cached_linear_geometry_row


def test_geometry_cache_tracks_geometry_and_basis_but_not_targets(tmp_path):
    atoms = Atoms("Ni2", positions=[[0, 0, 0], [2, 0, 0]], cell=[6, 6, 6], pbc=True)
    calls = []
    def evaluate():
        calls.append(1)
        return {"energy": np.array([atoms.positions[1, 0]])}
    settings = {"directory": str(tmp_path)}
    first, hit = cached_linear_geometry_row(atoms, b"source1/forces=0", {"energy": (1,)}, evaluate, settings)
    assert not hit
    atoms.info["energy"] = 123.0
    replay, hit = cached_linear_geometry_row(atoms, b"source1/forces=0", {"energy": (1,)}, evaluate, settings)
    assert hit and len(calls) == 1
    np.testing.assert_array_equal(first["energy"], replay["energy"])
    for change in (lambda: atoms.positions.__setitem__((1, 0), 2.1),
                   lambda: atoms.set_cell([6, 6, 7]),
                   lambda: atoms.set_pbc(False),
                   lambda: atoms.set_atomic_numbers([28, 29])):
        change()
        _, hit = cached_linear_geometry_row(atoms, b"source1/forces=0", {"energy": (1,)}, evaluate, settings)
        assert not hit
    _, hit = cached_linear_geometry_row(atoms, b"source2/forces=0", {"energy": (1,)}, evaluate, settings)
    assert not hit
    with pytest.raises(FileNotFoundError, match="read-only"):
        cached_linear_geometry_row(atoms, b"source3", {"energy": (1,)}, evaluate,
                                   {**settings, "mode": "read_only"})
    with pytest.raises(ValueError, match="dimensions"):
        cached_linear_geometry_row(atoms, b"source2/forces=0", {"energy": (2,)}, evaluate, settings)


def test_disabled_cache_evaluates_every_call_and_rejects_nonfinite(tmp_path):
    atoms = Atoms("Ni")
    for value in (1., 2.):
        row, hit = cached_linear_geometry_row(atoms, b"basis", {"energy": (1,)},
            lambda: {"energy": np.array([value])}, {"mode": "off", "directory": str(tmp_path)})
        assert not hit and row["energy"][0] == value
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="values"):
        cached_linear_geometry_row(atoms, b"basis", {"energy": (1,)},
            lambda: {"energy": np.array([np.nan])}, {"mode": "off"})


def test_refresh_recomputes_and_replaces_persistent_content(tmp_path):
    atoms = Atoms('Ni')
    settings = {'directory': str(tmp_path)}
    for value, mode in ((1., 'auto'), (2., 'refresh')):
        row, hit = cached_linear_geometry_row(atoms, b'basis', {'energy': (1,)},
            lambda: {'energy': np.array([value])}, {**settings, 'mode': mode})
        assert not hit and row['energy'][0] == value
    replay, hit = cached_linear_geometry_row(atoms, b'basis', {'energy': (1,)},
        lambda: pytest.fail('read_only evaluated geometry'), {**settings, 'mode': 'read_only'})
    assert hit and replay['energy'][0] == 2.


def test_refresh_releases_validation_maps_before_replacement(tmp_path, monkeypatch):
    cache_module = importlib.import_module(cached_linear_geometry_row.__module__)
    atoms = Atoms("Ni")
    settings = {"directory": str(tmp_path)}
    cached_linear_geometry_row(atoms, b"basis", {"energy": (1,)},
        lambda: {"energy": np.array([1.])}, settings)
    final, = (tmp_path / "linear_sufficient_statistics").iterdir()
    original_load = cache_module.load_linear_sufficient_statistics
    original_replace = cache_module.os.replace
    validation_maps = []
    replacements = []

    def track_load(*args, **kwargs):
        loaded = original_load(*args, **kwargs)
        validation_maps.extend(weakref.ref(value) for value in loaded["arrays"].values())
        return loaded

    def replace_after_release(source, destination):
        if source == final:
            assert validation_maps
            assert all(reference() is None for reference in validation_maps)
            replacements.append(destination)
        return original_replace(source, destination)

    with monkeypatch.context() as guards:
        guards.setattr(cache_module, "load_linear_sufficient_statistics", track_load)
        guards.setattr(cache_module.os, "replace", replace_after_release)
        refreshed, hit = cached_linear_geometry_row(atoms, b"basis", {"energy": (1,)},
            lambda: {"energy": np.array([2.])}, {**settings, "mode": "refresh"})
    assert not hit and len(replacements) == 1
    np.testing.assert_array_equal(refreshed["energy"], [2.])
    replay, hit = cached_linear_geometry_row(atoms, b"basis", {"energy": (1,)},
        lambda: pytest.fail("Read-only replay evaluated geometry"),
        {**settings, "mode": "read_only"})
    assert hit
    np.testing.assert_array_equal(replay["energy"], [2.])
