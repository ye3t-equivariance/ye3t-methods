"""Actual weighted rows, portable linear estimators, and custom extxyz fields."""
from copy import deepcopy

import numpy as np
import pytest
from ase.io import read, write

from ye3t import YE3TRepresentation
from ye3t_methods import Basis, LinearModel
from ye3t_methods.linear_fitting import _scalar_geometry_row
from test_shell_linear import config as shell_config, atoms_fixture
from test_shared_physical_linear_fit import tagged_config


def fitting_data(tmp_path, fit_offsets=False, config=None):
    cfg = shell_config() if config is None else deepcopy(config)
    cfg["runtime"]["cache"] = {"mode": "off"}
    cfg["model"] = {"kind": "linear", "fit": {
        "solver": "external", "objective": "physical_mse",
        "weights": {"energy": .3, "forces": .7, "stress": .2},
        "solver_options": {"max_design_bytes": 8 * 1024**2}},
        "reference_energy": {"per_species_E0_eV": {"Ni": -2.1}, "fit_E0": fit_offsets}}
    cfg["targets"] = {"energy": "dft_energy", "forces": "dft_forces", "stress": "dft_stress"}
    cfg["validation"] = {"checks": ["round_trip"]}
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    rng = np.random.default_rng(28)
    beta = rng.normal(scale=.01, size=len(basis.labels))
    frames = []
    for index in range(6):
        atoms = atoms_fixture()
        atoms.positions += rng.normal(scale=.04, size=atoms.positions.shape)
        row = _scalar_geometry_row(basis, atoms, True, True)
        residual = float(row["energy"] @ beta)
        atoms.info["dft_energy"] = residual - 2.1 * len(atoms)
        atoms.arrays["dft_forces"] = (row["forces"] @ beta).reshape(-1, 3)
        atoms.info["dft_stress"] = row["stress"] @ beta
        frames.append(atoms)
    dataset = tmp_path / "custom_targets.extxyz"
    write(dataset, frames)
    frames = read(dataset, index=":")
    blocks, targets = [], []
    for atoms in frames:
        row = _scalar_geometry_row(basis, atoms, True, True)
        for kind, weight in cfg["model"]["fit"]["weights"].items():
            design = row[kind].reshape(-1, len(beta))
            target = (np.array([atoms.info["dft_energy"] + 2.1 * len(atoms)]) if kind == "energy" else
                      atoms.arrays["dft_forces"].reshape(-1) if kind == "forces" else atoms.info["dft_stress"])
            if kind == "energy":
                design, target = design / len(atoms), target / len(atoms)
            if fit_offsets:
                design = np.column_stack((design, np.ones(len(target)) if kind == "energy" else np.zeros(len(target))))
            scale = np.sqrt(weight / len(target) / 6)
            blocks.append(design * scale)
            targets.append(target * scale)
    return cfg, basis, frames, np.vstack(blocks), np.concatenate(targets)


@pytest.mark.parametrize("fit_offsets", [False, True])
def test_external_ridge_uses_actual_physical_rows_and_saves_coefficients(tmp_path, fit_offsets):
    Ridge = pytest.importorskip("sklearn.linear_model").Ridge
    cfg, basis, frames, design, target = fitting_data(tmp_path, fit_offsets)
    regressor = Ridge(alpha=.03, fit_intercept=False, solver="svd")
    expected = Ridge(alpha=.03, fit_intercept=False, solver="svd").fit(design, target)
    model = LinearModel(basis).fit(frames, config=cfg, regressor=regressor)
    width = len(basis.labels)
    np.testing.assert_allclose(model._fitted["beta"], expected.coef_[:width], rtol=2e-11, atol=1e-12)
    np.testing.assert_allclose(model.reference_energies["Ni"], -2.1 + (expected.coef_[-1] if fit_offsets else 0), atol=1e-12)
    metadata = model._fitted["fit_metadata"]
    assert metadata["external_regressor"]["serialized_state"] == "coefficients_only"
    assert metadata["design_allocation"]["rows"] == len(target)
    assert metadata["design_allocation"]["actual_X_y_bytes"] == (design.size + target.size) * 8
    restored = LinearModel.read(model.write(tmp_path / "external.ye3t.json"))
    for fitted in (model, restored):
        probe = frames[0].copy()
        probe.calc = fitted.ase_calculator(evaluator="auto", neighbors="ase")
        if fitted is model:
            energy, forces, stress = probe.get_potential_energy(), probe.get_forces(), probe.get_stress()
        else:
            np.testing.assert_allclose(probe.get_potential_energy(), energy, atol=1e-12)
            np.testing.assert_allclose(probe.get_forces(), forces, atol=1e-12)
            np.testing.assert_allclose(probe.get_stress(), stress, atol=1e-12)


def test_external_lasso_preserves_actual_sample_count(tmp_path):
    Lasso = pytest.importorskip("sklearn.linear_model").Lasso
    cfg, basis, frames, design, target = fitting_data(tmp_path)
    options = {"alpha": 1e-6, "fit_intercept": False, "max_iter": 10000, "tol": 1e-9}
    expected = Lasso(**options).fit(design, target)
    model = LinearModel(basis).fit(frames, config=cfg, regressor=Lasso(**options))
    np.testing.assert_allclose(model._fitted["beta"], expected.coef_, rtol=2e-9, atol=1e-12)


@pytest.mark.parametrize("fit_offsets", [False, True])
def test_external_tagged_ridge_matches_weighted_oracle_and_round_trip(tmp_path, fit_offsets):
    Ridge = pytest.importorskip("sklearn.linear_model").Ridge
    cfg, basis, frames, design, target = fitting_data(
        tmp_path, fit_offsets, config=tagged_config(),
    )
    assert basis.source == "tagged_cauchy_image"
    assert {label.as_dict()["N"] for label in basis.labels} == {2, 4}
    assert cfg["representation"]["intermediates"]["young_kappa"] == "symmetric_only"
    alpha = .03
    # Independent augmented least-squares oracle in the actual weighted
    # compiler coordinates, including any fitted E0 correction column.
    augmented = np.vstack((design, np.sqrt(alpha) * np.eye(design.shape[1])))
    expected = np.linalg.lstsq(
        augmented, np.r_[target, np.zeros(design.shape[1])], rcond=None,
    )[0]
    model = LinearModel(basis).fit(
        frames, config=cfg, regressor=Ridge(alpha=alpha, fit_intercept=False, solver="svd"),
    )
    width = len(basis.labels)
    np.testing.assert_allclose(model._fitted.beta_by_species["Ni"], expected[:width], rtol=2e-11, atol=1e-12)
    np.testing.assert_allclose(model.reference_energies["Ni"], -2.1 + (expected[-1] if fit_offsets else 0), atol=1e-12)
    assert model._fitted.fit_metadata["external_regressor"]["serialized_state"] == "coefficients_only"
    assert model._fitted.fit_metadata["design_allocation"]["rows"] == len(target)

    restored = LinearModel.read(model.write(tmp_path / "external_tagged.ye3t.json"))
    rows = _scalar_geometry_row(basis, frames[0], True, True)
    expected_energy = rows["energy"] @ expected[:width] + model.reference_energies["Ni"] * len(frames[0])
    for fitted in (model, restored):
        atoms = frames[0].copy()
        atoms.calc = fitted.ase_calculator(evaluator="torch", neighbors="auto")
        np.testing.assert_allclose(atoms.get_potential_energy(), expected_energy, rtol=2e-11, atol=1e-12)
        np.testing.assert_allclose(atoms.get_forces(), (rows["forces"] @ expected[:width]).reshape(-1, 3), rtol=2e-11, atol=1e-12)
        np.testing.assert_allclose(atoms.get_stress(), rows["stress"] @ expected[:width], rtol=2e-11, atol=1e-12)


def test_external_limit_rejects_before_estimator_fit(tmp_path):
    Ridge = pytest.importorskip("sklearn.linear_model").Ridge
    cfg, basis, frames, _, _ = fitting_data(tmp_path)
    cfg["model"]["fit"]["solver_options"]["max_design_bytes"] = 8
    regressor = Ridge(fit_intercept=False)
    with pytest.raises(MemoryError, match="X and y"):
        LinearModel(basis).fit(frames, config=cfg, regressor=regressor)
    assert not hasattr(regressor, "coef_")


@pytest.mark.parametrize("change", [
    {"alpha": .1}, {"coefficient_penalty": "training_normalized"},
    {"cross_validation": {"folds": 2, "seed": 1, "alphas": [.1]}},
])
def test_external_rejects_ignored_builtin_penalty_settings(tmp_path, change):
    Ridge = pytest.importorskip("sklearn.linear_model").Ridge
    cfg, basis, frames, _, _ = fitting_data(tmp_path)
    cfg["model"]["fit"].update(deepcopy(change))
    with pytest.raises(ValueError):
        LinearModel(basis).fit(frames, config=cfg, regressor=Ridge(fit_intercept=False))


def test_external_estimator_errors_preserve_previous_fit(tmp_path):
    Ridge = pytest.importorskip("sklearn.linear_model").Ridge
    cfg, basis, frames, _, _ = fitting_data(tmp_path)
    model = LinearModel(basis).fit(frames, config=cfg, regressor=Ridge(fit_intercept=False))
    previous = model._fitted
    with pytest.raises(ValueError, match="fit_intercept=False"):
        model.fit(frames, config=cfg, regressor=Ridge())
    assert model._fitted is previous

    class Nonlinear:
        def get_params(self, deep=False):
            return {"fit_intercept": False}

        def fit(self, design, target):
            return self

        def predict(self, design):
            return np.zeros(len(design))

    with pytest.raises(ValueError, match="no coef_"):
        model.fit(frames, config=cfg, regressor=Nonlinear())
    assert model._fitted is previous

    class WrongPrediction(Nonlinear):
        def fit(self, design, target):
            self.coef_ = np.zeros(design.shape[1])
            return self

        def predict(self, design):
            return np.ones(len(design))

    with pytest.raises(ValueError, match="predict\\(X\\)"):
        model.fit(frames, config=cfg, regressor=WrongPrediction())
    assert model._fitted is previous
