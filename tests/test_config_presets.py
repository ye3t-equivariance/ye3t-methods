"""Editable presets resolve through the public input workflow."""

import importlib
import json

import pytest

from ye3t import YE3TRepresentation


@pytest.mark.parametrize("package", ["ye3t_methods", "ye3t_ace"])
@pytest.mark.parametrize("kind", ["density", "tagged", "shell_density"])
def test_presets_resolve_and_survive_serialization(package, kind):
    if package == "ye3t_ace":
        pytest.importorskip(package)
    module = importlib.import_module(package + ".config")
    config = module.preset_config(kind, species=["Ni"], cutoff_A=4.8)
    restored = json.loads(json.dumps(config))
    representation = YE3TRepresentation.from_config(config["representation"])
    resolved = module.resolve_basis_config(config["basis"], representation, config["runtime"])
    serialized = module.resolve_basis_config(
        restored["basis"], YE3TRepresentation.from_config(restored["representation"]),
        restored["runtime"])
    assert resolved.sha256 == serialized.sha256
    if package == "ye3t_ace" and kind == "tagged":
        assert not resolved.capability_report["basis_create_available"]
        assert "ye3t_methods.Basis" in resolved.capability_report["basis_create_reason"]
    else:
        assert resolved.capability_report["basis_create_available"]
    assert tuple(representation.ranks) == (1, 2, 3, 4)


def test_multispecies_preset_edits_do_not_alias_defaults():
    from ye3t_methods.config import preset_config, resolve_basis_config

    config = preset_config("tagged", species=["Ni", "Cu"], cutoff_A=4.8)
    original = preset_config("tagged", species=["Ni", "Cu"], cutoff_A=4.8)
    config["basis"]["single_factors"]["radial"]["bonds"]["Ni-Cu"]["cutoff_A"] = 4.1
    config["basis"]["catalogue"]["nmax_per_rank"][2] = 3
    config["representation"]["uncoupled_factor_inputs"]["eta_max_per_rank"][4] = 1
    config["basis"]["single_factors"]["chemical"]["kind"] = "one_hot"
    rep = YE3TRepresentation.from_config(config["representation"])
    result = resolve_basis_config(config["basis"], rep, config["runtime"]).to_dict()
    component = result["components"][0]
    assert component["nmax_per_rank"]["2"] == 3
    assert component["eta_max_per_rank"]["4"] == 1
    pairs = component["single_factors"]["radial"]["pair_parameters"]
    assert pairs["Cu-Ni"]["cutoff_A"] == pairs["Ni-Cu"]["cutoff_A"] == 4.1
    assert pairs["Ni-Ni"]["cutoff_A"] == 4.8
    assert original["basis"]["catalogue"]["nmax_per_rank"][2] == 2
    assert original["basis"]["single_factors"]["radial"]["bonds"]["Ni-Cu"]["cutoff_A"] == 4.8


@pytest.mark.parametrize("package", ["ye3t_methods", "ye3t_ace"])
def test_rank_aligned_lists_and_rank_maps_have_one_resolved_meaning(package):
    from copy import deepcopy
    if package == "ye3t_ace":
        pytest.importorskip(package)
    module = importlib.import_module(package + ".config")
    mapping = module.preset_config("tagged", species=["Cu", "Ni"], cutoff_A=4.8)
    sequence = deepcopy(mapping)
    sequence["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": [1, 2, 2, 2], "l_max_per_rank": [0, 2, 1, 1]}
    sequence["basis"]["catalogue"]["nmax_per_rank"] = [3, 2, 1, 1]
    left = module.resolve_basis_config(mapping["basis"],
        YE3TRepresentation.from_config(mapping["representation"]), mapping["runtime"])
    right = module.resolve_basis_config(sequence["basis"],
        YE3TRepresentation.from_config(sequence["representation"]), sequence["runtime"])
    assert left.sha256 == right.sha256
    sequence["basis"]["catalogue"]["nmax_per_rank"] = [3, 2]
    with pytest.raises(ValueError, match="each of ranks"):
        module.resolve_basis_config(sequence["basis"],
            YE3TRepresentation.from_config(sequence["representation"]), sequence["runtime"])


def test_preset_consumers_share_identical_input_semantics():
    from ye3t_methods.config import preset_config
    ace_preset_config = pytest.importorskip("ye3t_ace.config").preset_config
    assert ace_preset_config is not preset_config

    for kind in ("density", "tagged", "shell_density"):
        assert preset_config(kind, species=["Cu", "Ni"], cutoff_A=5.0) == ace_preset_config(
            kind, species=["Cu", "Ni"], cutoff_A=5.0)


@pytest.mark.parametrize("kwargs", [
    {"kind": "unknown", "species": ["Ni"], "cutoff_A": 5.0},
    {"kind": "tagged", "species": ["Ni", "Ni"], "cutoff_A": 5.0},
    {"kind": "tagged", "species": ["Ni"], "cutoff_A": float("inf")},
])
def test_preset_rejects_invalid_physical_inputs(kwargs):
    from ye3t_methods.config import preset_config

    with pytest.raises(ValueError):
        preset_config(**kwargs)


@pytest.mark.parametrize("kind", ["density", "tagged", "shell_density"])
def test_presets_evaluate_the_same_rank_four_basis_across_consumers(kind):
    import numpy as np
    from ase import Atoms
    from ye3t_methods import Basis
    from ye3t_methods.config import preset_config
    ACEBasis = pytest.importorskip("ye3t_ace.linear").Basis
    assert ACEBasis is not Basis

    config = preset_config(kind, species=["Ni"], cutoff_A=4.8)
    rep = YE3TRepresentation.from_config(config["representation"])
    atoms = Atoms("Ni4", positions=[[.1, .2, .3], [1.7, .3, .5],
                                   [.4, 1.8, .1], [.5, .2, 2.1]])
    methods = Basis.from_config(config["basis"], representation=rep, runtime=config["runtime"])
    ace = ACEBasis.from_config(config["basis"], representation=rep, runtime=config["runtime"])
    values = methods.create(atoms)
    if kind == "tagged":
        with pytest.raises(RuntimeError, match="ye3t_methods.Basis"):
            ace.create(atoms)
        with pytest.raises(NotImplementedError, match="ye3t_methods.Basis"):
            ace.catalogue.plan()
        with pytest.raises(NotImplementedError, match="ye3t_methods.Basis"):
            ace.cauchy_compiler_request()
        assert values.shape == (4, len(methods.labels))
        assert any(label.as_dict()["N"] == 4 for label in methods.labels)
        return
    np.testing.assert_allclose(ace.create(atoms), values, atol=2e-11, rtol=2e-11)
    assert values.shape == (4, len(methods.labels))
    assert len(ace.labels) == len(methods.labels)
    assert any(label.as_dict()["N"] == 4 for label in methods.labels)


@pytest.mark.parametrize("kind", ["tagged", "shell_density"])
def test_pair_source_inputs_reach_both_consumer_evaluators(kind):
    from copy import deepcopy
    import numpy as np
    from ye3t_methods import Basis
    from test_linear_pair_config import config as pair_config, atoms_fixture
    from test_shell_linear import config as shell_config
    ACEBasis = pytest.importorskip("ye3t_ace.linear").Basis
    assert ACEBasis is not Basis

    config = pair_config() if kind == "tagged" else shell_config(ranks=(2, 4), shells=2)
    if kind == "shell_density":
        config["basis"]["single_factors"]["species"] = ["H", "O"]
        config["basis"]["single_factors"]["radial"]["bonds"] = {
            "H-H": {"cutoff_A": 2.0}, "H-O": {"cutoff_A": 3.2}, "O-O": {"cutoff_A": 2.8}}
        config["basis"]["catalogue"].update(max_source_blocks=1)
        config["basis"]["catalogue"].pop("ranks")
        config["basis"]["catalogue"].pop("lmax_per_rank")
    config["runtime"]["evaluator"] = "torch"
    rep = YE3TRepresentation.from_config(config["representation"])
    atoms = atoms_fixture()
    methods = Basis.from_config(config["basis"], representation=rep, runtime=config["runtime"])
    ace = ACEBasis.from_config(config["basis"], representation=rep, runtime=config["runtime"])
    expected, gradient = methods.create(atoms, derivatives="summed")
    actual, ace_gradient = ace.create(atoms, derivatives="summed")
    np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-11)
    np.testing.assert_allclose(ace_gradient, gradient, rtol=3e-10, atol=3e-10)
    uniform_config = deepcopy(config)
    uniform_config["basis"]["single_factors"]["radial"].pop("bonds")
    uniform = ACEBasis.from_config(uniform_config["basis"], representation=rep,
                                  runtime=uniform_config["runtime"])
    assert not np.allclose(uniform.create(atoms), actual)


@pytest.mark.parametrize("package", ["ye3t_methods", "ye3t_ace"])
def test_shell_fit_cache_separates_changed_pair_cutoffs(package, tmp_path):
    from copy import deepcopy
    import numpy as np
    from test_shell_linear import config as shell_config
    from test_linear_pair_config import atoms_fixture

    if package == "ye3t_ace":
        pytest.importorskip(package)
    public = importlib.import_module(package + ".linear")
    shell = importlib.import_module(package + ".shell_linear")
    config = shell_config(ranks=(2, 4), shells=2)
    config["basis"]["single_factors"]["species"] = ["H", "O"]
    config["basis"]["catalogue"]["max_source_blocks"] = 1
    config["runtime"]["cache"] = {"mode": "auto", "directory": str(tmp_path)}
    radial = config["basis"]["single_factors"]["radial"]
    radial["bonds"] = {"H-H": {"cutoff_A": 2.0}, "H-O": {"cutoff_A": 3.2},
                       "O-O": {"cutoff_A": 2.8}}
    atoms = atoms_fixture()
    atoms.info["energy"] = 1.0
    rep = YE3TRepresentation.from_config(config["representation"])

    def fit(cfg):
        basis = public.Basis.from_config(cfg["basis"], representation=rep, runtime=cfg["runtime"])
        model = public.LinearModel(basis, reference_energies={"H": 0.0, "O": 0.0})
        shell.fit_shell_model(model, [atoms], 1e-6, "ridge", {},
                              (1.0, 0.0, 0.0), ("energy", "forces", "stress"), False)
        return model

    first = fit(config)
    assert first._fitted["fit_metadata"]["geometry_cache"] == {"hits": 0, "computed": 1}
    repeated = fit(config)
    assert repeated._fitted["fit_metadata"]["geometry_cache"] == {"hits": 1, "computed": 0}
    changed = deepcopy(config)
    changed["basis"]["single_factors"]["radial"]["bonds"]["H-H"]["cutoff_A"] = 2.7
    updated = fit(changed)
    assert updated.basis.cutoff == first.basis.cutoff
    assert updated._fitted["fit_metadata"]["geometry_cache"] == {"hits": 0, "computed": 1}
    assert not np.allclose(updated._fitted["beta"], first._fitted["beta"])
