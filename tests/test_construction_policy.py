"""Standard runtime configuration reaches ordinary scalar ACE construction."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from ye3t import YE3TRepresentation
from ye3t.core import _factorized_runtime_cpp as loader
from ye3t_methods import Basis
from ye3t_methods.ace import catalogue_selection, lammps_export
from ye3t_methods.config import preset_config
from ye3t_methods.atomistic.equivariant_calc import descriptor_sets


pytestmark = pytest.mark.fast


@pytest.fixture
def density_config():
    config = preset_config("density", species=["Ni"], cutoff_A=2.5)
    config["representation"]["ranks"] = [1]
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {1: 1}, "l_max_per_rank": {1: 0},
    }
    config["basis"]["single_factors"]["radial"] = {
        "family": "pace_chebexp_cos", "cutoff_A": 2.5,
        "cutoff_width_A": 0.01, "lambda": 0.79,
    }
    config["basis"]["catalogue"] = {
        "nmax_per_rank": {1: 1}, "source_block_partitions_by_rank": {1: [[1]]},
    }
    config["runtime"].update(evaluator="torch", cache={"mode": "off"})
    return config


def _basis(config):
    representation = YE3TRepresentation.from_config(config["representation"])
    return Basis.from_config(config["basis"], representation=representation,
                             runtime=config["runtime"])


@pytest.mark.parametrize("requested, effective", [(None, "cpp"), ("auto", "cpp"),
                                                  ("cpp", "cpp"), ("python", "python")])
def test_configured_ordinary_compiler_uses_concrete_backend(
        density_config, monkeypatch, requested, effective):
    extension = SimpleNamespace(materialize_young_angular_recipe_cpp=lambda *args: None)
    probes = []

    def probe():
        probes.append(True)
        return extension

    monkeypatch.setattr(loader, "_prebuilt_extension", probe)
    monkeypatch.delenv("YE3T_FORCE_CPP_RUNTIME_JIT", raising=False)
    if requested is not None:
        density_config["runtime"]["construction"] = {"backend": requested}
    actual_compile = descriptor_sets.compile_ace_coordinate
    received = []

    def check_request(label, **kwargs):
        from ye3t.couplings.construction_policy import resolve_construction_backend
        backend = resolve_construction_backend(kwargs["constructor_backend"], family="mixed_young_angular")
        received.append(backend)
        if effective == "cpp":
            raise RuntimeError("test constructor failure")
        return actual_compile(label, **kwargs)

    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", check_request)
    basis = _basis(density_config)
    if requested is not None:
        assert basis.resolution.to_dict()["runtime"]["construction"] == {"backend": requested}
    assert basis.resolution.capability_report["selected_evaluator"] == "torch"
    assert basis.catalogue.counts()["exact_total_per_center"] == 1
    assert not received and not probes
    if effective == "cpp":
        with pytest.raises(RuntimeError, match="test constructor failure"):
            basis._materialize_configured()
    else:
        atoms = Atoms("Ni2", positions=[[0, 0, 0], [1.25, 0, 0]])
        values = basis.create(atoms)
        assert values.shape == (2, 1)
        assert np.isfinite(values).all() and np.linalg.norm(values) > 0
    assert received == [effective]
    assert len(probes) == int(effective == "cpp")


def test_legacy_constructor_options_and_no_probe_preflight(monkeypatch):
    def unexpected_probe():
        pytest.fail("Catalogue preflight probed the extension")

    request = {
        "tensor_orders": [1], "nmax_by_tensor_order": {1: 1},
        "lmax_by_tensor_order": {1: 0},
        "channel_multiplicity_partitions_by_order": {1: [[1]]},
        "target_descriptor_counts": [1],
        "compiler": {"constructor_backend": "cpp_low_memory"},
    }
    monkeypatch.setattr(loader, "_prebuilt_extension", unexpected_probe)
    assert catalogue_selection.linear_catalogue_preflight(request)["candidate_fixed_contents"] == 1
    resolve = catalogue_selection.resolve_ordinary_scalar_catalogues
    with pytest.raises(ValueError, match="conflicts"):
        resolve(request, construction_backend="cpp")
    extension = SimpleNamespace(assemble_factorized_schedule_from_keys_cpp=lambda *args: None)
    monkeypatch.setattr(loader, "_prebuilt_extension", lambda: extension)
    monkeypatch.delenv("YE3T_FORCE_CPP_RUNTIME_JIT", raising=False)
    assert resolve(request)[0]["compiler"]["constructor_backend"] == "cpp_low_memory"
    request["compiler"] = {"coordinate_contract": "pace_frozen_exact"}
    assert resolve(request)[0]["compiler"]["constructor_backend"] == "cpp"
    with pytest.raises(ValueError, match="pace_frozen_exact requires"):
        resolve(request, construction_backend="python")


@pytest.mark.parametrize("updates, error", [
    ({"construction": {"backend": "torch"}}, "runtime.construction.backend"),
    ({"construction": {"backend": "cpp_low_memory"}}, "runtime.construction.backend"),
    ({"construction": {"implementation": "cpp"}}, "unsupported fields"),
    ({"dtype": "float32"}, "float64"),
])
def test_invalid_construction_settings(density_config, updates, error):
    density_config["runtime"].update(updates)
    with pytest.raises(ValueError, match=error):
        _basis(density_config)
