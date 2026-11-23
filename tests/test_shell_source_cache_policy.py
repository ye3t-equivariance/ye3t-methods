"""Application shell planning forwards storage policy without changing identity."""

import shutil

import pytest

from ye3t import YE3TRepresentation
from ye3t.cache.artifacts import ArtifactCacheMiss
from ye3t.couplings import shell_filtered_radial


@pytest.mark.fast
@pytest.mark.parametrize("owner", ["ye3t_methods", "ye3t_ace"])
def test_shell_radial_cache_policy_reaches_core(owner, tmp_path, monkeypatch):
    if owner == "ye3t_ace":
        pytest.importorskip(owner)
    from importlib import import_module
    from test_shell_linear import config

    resolve = import_module(owner + ".shell_linear").resolve_shell_basis
    cfg = config(ranks=(2,), shells=2)
    representation = YE3TRepresentation.from_config(cfg["representation"])

    def resolution(mode, path):
        return resolve(cfg["basis"], representation,
                       {**cfg["runtime"], "cache": {"mode": mode, "directory": str(path)}})

    monkeypatch.setenv("YE3T_CACHE_VERIFY", "hash")
    disabled = tmp_path / "disabled"
    reference = resolution("off", disabled)
    assert not disabled.exists()
    cache = tmp_path / "cache"
    assert resolution("auto", cache) == reference
    artifacts = list(cache.glob("artifacts/shell_filtered_radial_source/*.json"))
    assert len(artifacts) == 1
    relocated = tmp_path / "relocated"
    shutil.copytree(cache, relocated)

    def forbidden(*args, **kwargs):
        pytest.fail("An application read-only shell resolver rebuilt the source plan.")

    monkeypatch.setattr(shell_filtered_radial, "_build_shell_filtered_source_plan", forbidden)
    assert resolution("read_only", relocated) == reference
    with pytest.raises(ArtifactCacheMiss):
        resolution("read_only", tmp_path / "missing")
