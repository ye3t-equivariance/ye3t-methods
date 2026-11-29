"""Coefficient layout stays separate from basis counting and constructor backend."""
from copy import deepcopy

import pytest

from ye3t import couplings, YE3TRepresentation
from ye3t.core import _factorized_runtime_cpp as loader
from ye3t_methods import Basis
from ye3t_methods.config import preset_config
from test_construction_policy import density_config, _basis


@pytest.mark.parametrize("layout", [None, "auto", "factorized", "expanded"])
def test_layout_planning_never_constructs_coefficients_or_probes_native(
        density_config, layout, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Layout planning constructed coefficients or probed a backend.")

    monkeypatch.setattr(couplings, "compile", forbidden)
    monkeypatch.setattr(couplings, "compile_ace_coordinate", forbidden)
    monkeypatch.setattr(loader, "_prebuilt_extension", forbidden)
    if layout is not None:
        density_config["runtime"]["construction"]["coefficient_layout"] = layout
    basis = _basis(density_config)
    assert basis.catalogue.counts()["exact_total_per_center"] == 1
    actual = basis.resolution.to_dict()["runtime"].get("construction", {})
    assert actual.get("coefficient_layout", "auto") == (layout or "auto")


def test_explicit_auto_has_same_resolution_as_omission_without_mutating_input(density_config):
    original = _basis(density_config)
    explicit = deepcopy(density_config)
    explicit["runtime"]["construction"]["coefficient_layout"] = "auto"
    before = deepcopy(explicit)
    actual = _basis(explicit)
    assert actual.resolution.to_dict() == original.resolution.to_dict()
    assert actual.resolution.sha256 == original.resolution.sha256
    assert explicit == before


@pytest.mark.parametrize("invalid", [None, True, {}, "dense", "legacy_independent"])
def test_layout_errors_name_the_accepted_choices(density_config, invalid):
    density_config["runtime"]["construction"]["coefficient_layout"] = invalid
    with pytest.raises(ValueError, match="coefficient_layout must be auto, factorized, or expanded"):
        _basis(density_config)


@pytest.mark.parametrize("layout", ["factorized", "expanded"])
def test_layout_and_constructor_backend_remain_independent(density_config, layout):
    density_config["runtime"]["construction"] = {
        "backend": "python", "coefficient_layout": layout}
    basis = _basis(density_config)
    assert basis.resolution.to_dict()["runtime"]["construction"] == {
        "backend": "python", "coefficient_layout": layout}


@pytest.mark.parametrize("kind", ["tagged", "shell_density"])
@pytest.mark.parametrize("layout", ["factorized", "expanded"])
def test_unbound_source_override_has_an_actionable_error(kind, layout):
    config = preset_config(kind, species=["Ni"], cutoff_A=2.5)
    config["runtime"]["construction"]["coefficient_layout"] = layout
    with pytest.raises(ValueError, match="coefficient_layout='auto'"):
        Basis.from_config(config["basis"],
            representation=YE3TRepresentation.from_config(config["representation"]),
            runtime=config["runtime"])


def test_auto_reaches_shell_resolver_without_changing_historical_runtime(monkeypatch):
    from ye3t_methods import shell_linear

    config = preset_config("shell_density", species=["Ni"], cutoff_A=2.5)
    config["runtime"]["construction"]["coefficient_layout"] = "auto"
    expected = deepcopy(config["runtime"])
    expected["construction"].pop("coefficient_layout")
    marker = object()
    def resolved(basis, representation, runtime):
        assert runtime == expected
        return marker
    monkeypatch.setattr(shell_linear, "resolve_shell_basis", resolved)
    from ye3t_methods.config import resolve_basis_config
    assert resolve_basis_config(config["basis"],
        YE3TRepresentation.from_config(config["representation"]), config["runtime"]) is marker


def test_public_shell_auto_keeps_the_saved_resolution(tmp_path, monkeypatch):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    config = preset_config("shell_density", species=["Ni"], cutoff_A=2.5)
    representation = YE3TRepresentation.from_config(config["representation"])
    original = Basis.from_config(config["basis"], representation=representation,
                                 runtime=config["runtime"])
    config["runtime"]["construction"]["coefficient_layout"] = "auto"
    actual = Basis.from_config(config["basis"], representation=representation,
                               runtime=config["runtime"])
    assert actual.resolution.sha256 == original.resolution.sha256


def test_current_native_report_preserves_the_historical_resolution(density_config, monkeypatch):
    def forbidden():
        raise AssertionError("Reading current capability metadata probed a native backend.")
    monkeypatch.setattr(loader, "_prebuilt_extension", forbidden)
    density_config["runtime"]["evaluator"] = "native_cpu"
    basis = _basis(density_config)
    snapshot = basis.resolution.to_dict()
    identity = basis.resolution.sha256
    current = basis.resolved
    assert snapshot["capability_report"]["basis_create_available"]
    assert not current["capability_report"]["basis_create_available"]
    assert "runtime.evaluator='torch'" in current["capability_report"]["basis_create_reason"]
    assert "create_available=False" in str(basis)
    current["capability_report"]["basis_create_available"] = True
    assert not basis.resolved["capability_report"]["basis_create_available"]
    assert basis.resolution.to_dict() == snapshot and basis.resolution.sha256 == identity
