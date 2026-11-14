"""Pair-dependent physical inputs and evaluator-independent scalar fitting."""
from copy import deepcopy
import json

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.stress import voigt_6_to_full_3x3_stress

from ye3t import YE3TRepresentation
from ye3t_methods import Basis, LinearModel
from ye3t_methods.config import _radial_config
from ye3t_methods.linear import _prepared_training_structures
from ye3t_methods.linear_fitting import _scalar_geometry_row


def config(kind="tagged", evaluator="torch"):
    return {
        "metadata": {"schema": "ye3t_config_v1", "name": "pair_test"},
        "basis": {
            "single_factors": {"species": ["O", "H"], "chemical": {"kind": "explicit"},
                "radial": {"family": "shifted_jacobi", "cutoff_A": 3.,
                    "bonds": {"H-H": {"cutoff_A": 2.}, "H-O": {"cutoff_A": 3.4}}}},
            "tensor_product": ({"kind": "density"} if kind == "density" else
                {"kind": "tagged", "tag_counts_per_rank": {1: [0], 2: [2], 3: [2], 4: [2]}}),
            "catalogue": {"nmax_per_rank": {1: 1, 2: 1, 3: 1, 4: 1},
                "source_block_partitions_by_rank": {1: [[1]], 2: [[2]], 3: [[2, 1]], 4: [[2, 2]]}}},
        "representation": {"group": "O3", "ranks": [1, 2, 3, 4],
            "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
            "factorization": "cauchy", "subspace": "full",
            "uncoupled_factor_inputs": {"eta_max_per_rank": {1: 1, 2: 2, 3: 2, 4: 2},
                "l_max_per_rank": {1: 0, 2: 1, 3: 1, 4: 1}},
            "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}}},
        "runtime": {"evaluator": evaluator, "neighbors": "ase", "device": "cpu",
                    "dtype": "float64", "cache": {"mode": "off"}},
        "model": {"kind": "linear", "fit": {"solver": "ridge", "objective": "physical_mse",
            "coefficient_penalty": "training_normalized", "alpha": 1e-8,
            "weights": {"energy": .1, "forces": 1., "stress": 1.}},
            "reference_energy": {"fit_E0": False, "per_species_E0_eV": {"H": 0., "O": 0.}}},
        "targets": {"energy": "energy", "forces": "forces", "stress": "stress"},
        "validation": {"checks": []},
    }


def build(cfg):
    return Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]),
                             runtime=cfg["runtime"])


def atoms_fixture():
    # Three occurrences per species keep the two-tag fitting fixture populated
    # for both central species, including same-species retained tag pairs.
    return Atoms("HOHOHO", positions=[[.1,.3,.2], [1.3,.6,.5], [.4,1.8,.7], [2.3,1.3,2.1],
                                      [1.1,.9,1.2], [.5,1.2,1.6]],
                 cell=[[5.1,.2,.1], [.1,5.3,.4], [.3,.1,5.2]], pbc=True)


def test_inherited_limits_and_pair_resolution_are_serializable():
    cfg = config()
    basis = build(cfg)
    assert basis.resolution.to_dict() == build(json.loads(json.dumps(cfg))).resolution.to_dict()
    component = basis.resolution.to_dict()["components"][0]
    assert component["ranks"] == [1, 2, 3, 4]
    assert component["lmax_per_rank"] == {"1": 0, "2": 1, "3": 1, "4": 1}
    table = component["single_factors"]["radial"]["pair_parameters"]
    assert table["O-H"]["cutoff_A"] == table["H-O"]["cutoff_A"] == 3.4
    assert table["O-O"]["cutoff_A"] == 3.
    assert basis.cutoff == 3.4
    cfg["basis"]["single_factors"]["radial"] = {"family": "shifted_jacobi", "cutoff_A": 3.4}
    assert basis.cauchy_compiler_request() == build(cfg).cauchy_compiler_request()
    cfg["basis"]["catalogue"]["lmax_per_rank"] = {1: 1, 2: 1, 3: 1, 4: 1}
    with pytest.raises(ValueError, match="exceeds representation"):
        build(cfg)


def test_pair_parameters_validate_defaults_and_directed_overrides():
    radial = {"family": "pace_chebexp_cos", "cutoff_A": 4., "cutoff_width_A": .3, "lambda": 1.,
              "directed_bonds": {"O-H": {"cutoff_A": 3., "lambda": 2.}}}
    result = _radial_config(radial, ["O", "H"])["pair_parameters"]
    assert result["O-H"]["lambda"] == 2.
    assert result["H-O"]["lambda"] == 1.
    assert result["O-H"]["cutoff_width_A"] == .3
    for key, value in (("X-H", {"cutoff_A": 3.}), ("O-H", {"lambda": -1.}),
                       ("O-H", {"cutoff_A": .2}), ("O-H", {"lambdda": 2.})):
        bad = deepcopy(radial)
        bad["directed_bonds"] = {key: value}
        with pytest.raises(ValueError):
            _radial_config(bad, ["O", "H"])
    full = {"family": "shifted_jacobi", "bonds": {
        "O-O": {"cutoff_A": 3.}, "H-H": {"cutoff_A": 2.}, "H-O": {"cutoff_A": 2.5}}}
    assert _radial_config(full, ["O", "H"])["cutoff_A"] == 3.
    full["bonds"]["O-H"] = {"cutoff_A": 2.6}
    with pytest.raises(ValueError, match="Conflicting"):
        _radial_config(full, ["O", "H"])


@pytest.mark.parametrize("kind", ["tagged", "density"])
def test_pair_rows_native_torch_strain_and_saved_models(kind, tmp_path):
    cfg = config(kind)
    basis = build(cfg)
    atoms = atoms_fixture()
    basis.create(atoms)
    row = _scalar_geometry_row(basis, atoms, True, True)
    assert basis._descriptor.metadata["tagged_cauchy_image_evaluator"].source_plan["pair_cutoffs_A"]["H-O"] == 3.4
    native_cfg = deepcopy(cfg)
    native_cfg["runtime"]["evaluator"] = "native_cpu"
    native = build(native_cfg)
    np.testing.assert_allclose(native.create(atoms), basis.create(atoms), atol=3e-12, rtol=3e-12)
    native_row = _scalar_geometry_row(native, atoms, True, True)
    for key in row:
        np.testing.assert_allclose(row[key], native_row[key], atol=3e-11, rtol=3e-11)
    uniform_cfg = deepcopy(cfg)
    uniform_cfg["basis"]["single_factors"]["radial"] = {"family": "shifted_jacobi", "cutoff_A": 3.4}
    assert not np.allclose(build(uniform_cfg).create(atoms), basis.create(atoms))
    step = 1e-5
    for component, (i, j) in enumerate(((0,0), (1,1), (2,2), (1,2), (0,2), (0,1))):
        deformation = np.zeros((3, 3))
        deformation[i, j] = 1. if i == j else .5
        deformation[j, i] = deformation[i, j]
        plus, minus = atoms.copy(), atoms.copy()
        plus.set_cell(atoms.cell.array @ (np.eye(3)+step*deformation), scale_atoms=True)
        minus.set_cell(atoms.cell.array @ (np.eye(3)-step*deformation), scale_atoms=True)
        finite = (_scalar_geometry_row(basis, plus, False, False)["energy"]
                  - _scalar_geometry_row(basis, minus, False, False)["energy"])/(2*step*atoms.get_volume())
        np.testing.assert_allclose(row["stress"][component], finite, atol=3e-9, rtol=3e-6)
    beta = np.random.default_rng(24).normal(size=row["energy"].size)
    frames, matrices = [], []
    for seed in range(3):
        frame = atoms.copy()
        frame.rattle(stdev=.03, seed=seed)
        design = _scalar_geometry_row(basis, frame, True, True)
        values = {"energy": float(design["energy"] @ beta),
                  "forces": (design["forces"] @ beta).reshape(-1, 3), "stress": design["stress"] @ beta}
        frame.calc = SinglePointCalculator(frame, **values)
        frames.append(frame)
        matrix = frame.copy()
        matrix.info["energy"] = values["energy"]
        matrix.arrays["forces"] = values["forces"]
        matrix.info["stress"] = voigt_6_to_full_3x3_stress(values["stress"])
        matrices.append(matrix)
    fitted = LinearModel(basis).fit(frames, config=cfg)
    matrix_fit = LinearModel(build(cfg)).fit(matrices, config=cfg)
    native_fit = LinearModel(native).fit(matrices, config=native_cfg)
    path = fitted.write(tmp_path / f"{kind}.json")
    fitted.export_lammps(tmp_path / f"{kind}.lammps.json")
    for model in (fitted, matrix_fit, native_fit, LinearModel.read(path)):
        probe = atoms.copy()
        probe.calc = model.ase_calculator(evaluator="torch", neighbors="ase")
        actual = [probe.get_potential_energy(), probe.get_forces(), probe.get_stress()]
        if model is fitted:
            expected = actual
        else:
            for left, right in zip(actual, expected):
                np.testing.assert_allclose(left, right, rtol=3e-8, atol=3e-9)
        probe.calc = model.ase_calculator(evaluator="native_cpu", neighbors="ase")
        for left, right in zip([probe.get_potential_energy(), probe.get_forces(), probe.get_stress()], actual):
            np.testing.assert_allclose(left, right, rtol=3e-10, atol=3e-10)


def test_unused_stress_and_invalid_stress_inputs():
    atoms = atoms_fixture()
    atoms.info.update(energy=0., stress=np.ones((2, 2)))
    atoms.arrays["forces"] = np.zeros((len(atoms), 3))
    _prepared_training_structures([atoms], "energy", "forces", "stress", 1., 0.)
    with pytest.raises(ValueError, match="Voigt"):
        _prepared_training_structures([atoms], "energy", "forces", "stress", 1., 1.)
    atoms.info["stress"] = np.eye(3)
    atoms.info["stress"][0, 1] = .1
    with pytest.raises(ValueError, match="nonsymmetric"):
        _prepared_training_structures([atoms], "energy", "forces", "stress", 1., 1.)


def test_torch_fitting_and_reload_without_native_libraries(monkeypatch, tmp_path):
    import ye3t.runtime.execution_plan as runtime
    import ye3t_methods.atomistic.tagged_cauchy_native as native

    monkeypatch.setattr(runtime, "native_execution_plan_capabilities", lambda: {"cpu": False, "cuda": False})
    def forbidden(*args, **kwargs):
        raise AssertionError("Explicit Torch evaluation requested the native tagged runtime")
    monkeypatch.setattr(native, "_TaggedCauchyNativeRuntime", forbidden)
    cfg = config()
    atoms = atoms_fixture()
    atoms.calc = SinglePointCalculator(atoms, energy=-1., forces=np.zeros((len(atoms), 3)), stress=np.zeros(6))
    model = LinearModel(build(cfg)).fit([atoms], config=cfg)
    restored = LinearModel.read(model.write(tmp_path / "torch.json"))
    probe = atoms.copy()
    probe.calc = restored.ase_calculator(evaluator="torch", neighbors="ase")
    assert np.isfinite(probe.get_potential_energy())
    assert np.isfinite(probe.get_forces()).all()
    assert np.isfinite(probe.get_stress()).all()


def test_pace_pair_hyperparameters_reach_values_and_derivatives():
    cfg = config("density")
    radial = {"family": "pace_chebexp_cos", "cutoff_A": 3.5, "cutoff_width_A": .2, "lambda": .8,
        "directed_bonds": {"H-O": {"cutoff_A": 3.2, "cutoff_width_A": .4, "lambda": 1.3},
                           "O-H": {"cutoff_A": 2.8, "lambda": .6}}}
    cfg["basis"]["single_factors"]["radial"] = radial
    basis = build(cfg)
    atoms = atoms_fixture()
    values = basis.create(atoms)
    site = basis._descriptor.ace_descriptor.calculator.evaluator.site_basis.cfg
    # Density keeps the configured O,H order; tagged uses lexical order.
    assert list(site.rc) == [3.5, 2.8, 3.2, 3.5]
    assert list(site.lmbda) == [.8, .6, 1.3, .8]
    assert list(site.pace_cutoff_width) == [.2, .2, .4, .2]
    uniform = deepcopy(cfg)
    uniform["basis"]["single_factors"]["radial"].pop("directed_bonds")
    assert not np.allclose(values, build(uniform).create(atoms))
    rows = _scalar_geometry_row(basis, atoms, True, True)
    plus, minus = atoms.copy(), atoms.copy()
    step = 1e-5
    plus.positions[0, 1] += step
    minus.positions[0, 1] -= step
    finite = -(basis.create(plus).sum(0)-basis.create(minus).sum(0))/(2*step)
    np.testing.assert_allclose(rows["forces"][1], finite, atol=2e-8, rtol=3e-5)


def test_shell_pair_cutoffs_shared_windows_and_reload(tmp_path):
    from test_shell_linear import config as shell_config
    cfg = shell_config(ranks=(2, 4), shells=2)
    cfg["basis"]["single_factors"]["species"] = ["H", "O"]
    cfg["basis"]["single_factors"]["radial"]["bonds"] = {
        "H-H": {"cutoff_A": 2.}, "H-O": {"cutoff_A": 3.2}, "O-O": {"cutoff_A": 2.8}}
    cfg["basis"]["catalogue"].update(max_source_blocks=1)
    cfg["basis"]["catalogue"].pop("ranks")
    cfg["basis"]["catalogue"].pop("lmax_per_rank")
    cfg["model"]["fit"].update(objective="physical_mse", coefficient_penalty="training_normalized", alpha=1e-6)
    cfg["model"]["reference_energy"] = {"fit_E0": False, "per_species_E0_eV": {"H": 0., "O": 0.}}
    cfg["validation"]["checks"] = []
    atoms = atoms_fixture()
    basis = build(cfg)
    values = basis.create(atoms)
    np.testing.assert_allclose(basis._descriptor.pair_cutoffs.numpy(), [[2., 3.2], [3.2, 2.8]])
    reference_cfg = deepcopy(cfg)
    reference_cfg["runtime"]["evaluator"] = "torch"
    reference = build(reference_cfg)
    np.testing.assert_allclose(values, reference.create(atoms), atol=2e-11, rtol=2e-11)
    rows = _scalar_geometry_row(basis, atoms, True, True)
    expected = _scalar_geometry_row(reference, atoms, True, True)
    for key in rows:
        np.testing.assert_allclose(rows[key], expected[key], atol=2e-9, rtol=2e-9)
    beta = np.random.default_rng(31).normal(size=rows["energy"].size)
    atoms.calc = SinglePointCalculator(atoms, energy=float(rows["energy"] @ beta),
        forces=(rows["forces"] @ beta).reshape(-1, 3), stress=rows["stress"] @ beta)
    model = LinearModel(basis).fit([atoms], config=cfg)
    restored = LinearModel.read(model.write(tmp_path / "shell.ye3t.json"))
    for current in (model, restored):
        probe = atoms.copy()
        probe.calc = current.ase_calculator(evaluator="torch")
        result = (probe.get_potential_energy(), probe.get_forces(), probe.get_stress())
        if current is model:
            expected = result
        else:
            for left, right in zip(result, expected):
                np.testing.assert_allclose(left, right, atol=2e-10, rtol=2e-10)


def test_covariant_pair_parameters_survive_saved_property_plan(tmp_path):
    cfg = config("density")
    cfg["basis"]["catalogue"]["source_block_partitions_by_rank"] = {
        1: [[1]], 2: [[1, 1]], 3: [[3]], 4: [[3, 1]]}
    cfg["basis"]["single_factors"]["radial"] = {
        "family": "pace_chebexp_cos", "cutoff_A": 3.5,
        "cutoff_width_A": .2, "lambda": .8,
        "bonds": {"H-O": {"cutoff_A": 2.8, "lambda": 1.2}}}
    cfg["representation"]["parent"].update(L=1, parity="odd")
    cfg["representation"]["uncoupled_factor_inputs"]["l_max_per_rank"][1] = 1
    cfg["model"] = {"kind": "linear", "output": {"scope": "per_atom"},
                    "fit": {"solver": "ridge", "alpha": 1e-8}}
    cfg["targets"] = {"per_atom": {"key": "vectors", "input": "real_tesseral", "units": "arbitrary"}}
    basis = build(cfg)
    atoms = atoms_fixture()
    rows = basis.create(atoms)
    atoms.arrays["vectors"] = np.einsum("nfm,f->nm", rows, np.linspace(.1, .3, len(basis.labels)))
    model = LinearModel(basis).fit([atoms], config=cfg)
    path = model.write(tmp_path / "vectors.ye3t.json")
    document = json.loads(path.read_text())
    assert document["native_property_plan"]["source"]["pair_cutoffs_A"] == {
        "H-H": 3.5, "H-O": 2.8, "O-H": 2.8, "O-O": 3.5}
    np.testing.assert_allclose(LinearModel.read(path).predict(atoms)["mean_real_tesseral"],
                               model.predict(atoms)["mean_real_tesseral"], atol=1e-12, rtol=1e-12)
