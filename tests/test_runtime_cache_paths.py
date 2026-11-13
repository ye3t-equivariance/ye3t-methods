"""Public linear runtime uses the shared persistent compiler cache root."""
import os

from ye3t_methods.atomistic.utils.runtime import configure_runtime_environment


def test_persistent_runtime_cache_and_explicit_overrides(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for key in ("YE3T_ACE_RUNTIME_DIR", "gne3_ace_RUNTIME_DIR", "YE3T_ACE_TMPDIR",
                "gne3_ace_TMPDIR", "TRITON_CACHE_DIR", "YE3T_ACE_FORCE_LOCAL_TMP",
                "gne3_ace_FORCE_LOCAL_TMP"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path / "persistent"))
    paths = configure_runtime_environment()
    assert paths.runtime_root == tmp_path / "persistent" / "runtime"
    assert paths.triton_cache_dir == paths.runtime_root / "triton_cache"
    for key in ("YE3T_ACE_RUNTIME_DIR", "YE3T_ACE_TMPDIR", "TRITON_CACHE_DIR"):
        monkeypatch.delenv(key)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "explicit_triton"))
    paths = configure_runtime_environment(runtime_root=tmp_path / "argument")
    assert paths.runtime_root == tmp_path / "argument"
    assert paths.triton_cache_dir == tmp_path / "explicit_triton"
