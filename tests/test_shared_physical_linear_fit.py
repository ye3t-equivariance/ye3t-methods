"""Physical ridge, training-only folds, and deployed scalar source agreement."""
import numpy as np
import pytest
from ase.calculators.singlepoint import SinglePointCalculator
from ye3t import YE3TRepresentation
from ye3t_methods.linear import Basis, LinearModel
from ye3t_methods.linear_fitting import _solve_physical_ridge, _fold_assignments, _scalar_geometry_row
from test_shell_linear import config as shell_config, atoms_fixture


def test_scaled_solver_preserves_raw_ridge_metric():
    rng = np.random.default_rng(82)
    x = rng.normal(size=(70, 7))*np.geomspace(1e-4, 1e4, 7)
    x = np.column_stack((x, np.ones(len(x))))
    y = rng.normal(size=len(x))
    alpha = .02
    factor = np.empty((0, x.shape[1]+1))
    for indices in np.array_split(np.arange(len(x)), 9):
        factor = np.linalg.qr(np.vstack((factor, np.column_stack((x[indices], y[indices])))), mode="r")
    beta, scale = _solve_physical_ridge(factor, len(x), 7, alpha)
    regularizer = np.sqrt(alpha)*np.column_stack((np.eye(7), np.zeros(7)))
    expected = np.linalg.lstsq(np.vstack((x/np.sqrt(len(x)), regularizer)),
                               np.r_[y/np.sqrt(len(x)), np.zeros(7)], rcond=None)[0]
    np.testing.assert_allclose(beta, expected, rtol=2e-8, atol=2e-10)
    np.testing.assert_allclose(scale, np.sqrt(np.mean(x*x, axis=0)))


def test_training_normalized_penalty_handles_tiny_columns_and_offsets():
    rng = np.random.default_rng(412)
    z = rng.normal(size=(97, 7))
    magnitudes = np.geomspace(1e-18, 1e3, 7)
    x = np.column_stack((z*magnitudes, np.ones(len(z))))
    y = z@rng.normal(size=7)+4.2
    alpha = .03
    reference_scales = np.linalg.norm(x[:, :7], axis=0)/np.sqrt(len(x))
    factor = np.linalg.qr(np.column_stack((x, y)), mode="r")
    beta, scales = _solve_physical_ridge(factor, len(x), 7, alpha, reference_scales)
    # Solve independently in moderate-scale coordinates. The constant offset
    # has no ridge row and every physical coefficient is mapped back to x.
    transform = np.r_[magnitudes, 1.]
    design = x/transform
    penalty = np.column_stack((np.diag(reference_scales/magnitudes), np.zeros(7)))
    expected = np.linalg.lstsq(np.vstack((design/np.sqrt(len(x)), np.sqrt(alpha)*penalty)),
                               np.r_[y/np.sqrt(len(x)), np.zeros(7)], rcond=None)[0]
    np.testing.assert_allclose(beta*transform, expected, rtol=2e-11, atol=2e-12)
    np.testing.assert_allclose(scales[:7], reference_scales, rtol=2e-14, atol=0)


def test_exactly_unobserved_column_keeps_coordinate_with_zero_coefficient():
    x = np.column_stack((np.arange(8.), np.zeros(8), np.ones(8)))
    y = 2*x[:, 0]+3
    factor = np.linalg.qr(np.column_stack((x, y)), mode="r")
    beta, _ = _solve_physical_ridge(factor, len(x), 2, .1, [np.linalg.norm(x[:, 0])/np.sqrt(8), 0.])
    assert beta.shape == (3,) and beta[1] == 0.
    expected = np.linalg.solve(x[:, [0, 2]].T@x[:, [0, 2]]/8+np.diag([.1*np.mean(x[:, 0]**2), 0]),
                               x[:, [0, 2]].T@y/8)
    np.testing.assert_allclose(beta[[0, 2]], expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("scales", [[1.], [-1., 1.], [float("nan"), 1.]])
def test_invalid_penalty_scales_fail(scales):
    with pytest.raises(ValueError, match="penalty scales"):
        _solve_physical_ridge(np.eye(3), 4, 2, .1, scales)


@pytest.mark.parametrize("settings", [
    {"coefficient_penalty": "unknown"},
    {"coefficient_penalty": "raw", "normalization_weights": {"energy": .1}},
    {"coefficient_penalty": "training_normalized", "normalization_weights": {"forces": 0.}},
    {"coefficient_penalty": "training_normalized", "normalization_weights": {"energy": -1.}},
])
def test_invalid_penalty_config_fails_before_fitting(settings):
    from ye3t_methods.config import resolve_linear_fit_config
    cfg = shell_config()
    cfg["model"]["fit"].update(objective="physical_mse", **settings)
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    with pytest.raises(ValueError):
        resolve_linear_fit_config(cfg, basis)


def test_single_rank_tagged_selection_reaches_compiler_and_runtime():
    cfg = tagged_config()
    cfg["representation"]["ranks"] = [4]
    for values in cfg["representation"]["uncoupled_factor_inputs"].values():
        values.pop(2)
    cfg["basis"]["catalogue"]["ranks"] = [4]
    for key, values in cfg["basis"]["catalogue"].items():
        if key != "ranks":
            values.pop(2)
    cfg["basis"]["tensor_product"]["tag_counts_per_rank"].pop(2)
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    assert basis.cauchy_compiler_request()["catalogue"]["intermediate_selection"]["young_kappa"] == "symmetric_only"
    atoms = atoms_fixture()
    values = basis.create(atoms)
    assert values.shape == (len(atoms), len(basis.labels)) and len(basis.labels) > 1
    atoms.positions *= -1
    np.testing.assert_allclose(basis.create(atoms), values, atol=1e-12, rtol=2e-10)


def test_fold_assignments_use_training_labels_and_seed_only():
    frames = [atoms_fixture() for _ in range(11)]
    for i, frame in enumerate(frames):
        frame.info.update(group=str(i % 2), energy=float(i))
    settings = {"folds": 3, "seed": 71, "group_key": "group"}
    first, count = _fold_assignments(frames, settings)
    for frame in frames:
        frame.info["energy"] *= 1000
    second, _ = _fold_assignments(frames, settings)
    np.testing.assert_array_equal(first, second)
    assert set(first) == set(range(count))
    assert max(np.bincount(first))-min(np.bincount(first)) <= 1


@pytest.mark.parametrize("alpha", [1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
def test_qr_ridge_keeps_all_columns_for_dependent_observations(alpha):
    rng = np.random.default_rng(812)
    first = rng.normal(size=71)
    x = np.column_stack((first, first, np.ones(len(first))))
    y = 1.3*first-.2+rng.normal(scale=.03, size=len(first))
    factor = np.empty((0, 4))
    for indices in np.array_split(np.arange(len(x)), 8):
        factor = np.linalg.qr(np.vstack((factor, np.column_stack((x[indices], y[indices])))), mode="r")
    beta, scale = _solve_physical_ridge(factor, len(x), 2, alpha)
    # Independent two-variable minimizer: for a fixed sum of the identical
    # columns' coefficients, the ridge penalty is minimized by equal halves.
    reduced = x[:, [0, 2]]
    expected = np.linalg.solve(reduced.T@reduced/len(x)+np.diag([alpha/2, 0]), reduced.T@y/len(x))
    oracle = np.array([expected[0]/2, expected[0]/2, expected[1]])
    assert beta.shape == (3,) and scale.shape == (3,)
    np.testing.assert_allclose(x@beta, x@oracle, rtol=2e-11, atol=2e-11)
    loss = lambda values: np.mean((x@values-y)**2)+alpha*(values[:2]@values[:2])
    np.testing.assert_allclose(loss(beta), loss(oracle), rtol=2e-10, atol=2e-14)


@pytest.mark.parametrize("source", ["shell", "tagged", "density"])
@pytest.mark.parametrize("coefficient_penalty", ["raw", "training_normalized"])
def test_configured_shared_fit_cross_validation_and_saved_ase(source, coefficient_penalty, tmp_path):
    cfg = tagged_config() if source == "tagged" else shell_config()
    if source == "density":
        cfg["basis"]["tensor_product"] = {"kind": "density"}
        cfg["basis"]["single_factors"]["radial"] = {
            "family": "pace_chebexp_cos", "cutoff_A": 3.6, "cutoff_width_A": .01, "lambda": .8}
        cfg["basis"]["catalogue"].pop("max_source_blocks")
        cfg["basis"]["catalogue"]["source_block_partitions_by_rank"] = {n: [[n]] for n in (1, 2, 3, 4)}
        cfg["runtime"]["neighbors"] = "auto"
    cfg["runtime"]["cache"] = {"directory": str(tmp_path / "rows"), "mode": "auto"}
    cfg["model"] = {"kind": "linear", "fit": {"solver": "ridge", "objective": "physical_mse",
        "alpha": 1e-8, "weights": {"energy": .1, "forces": 1.},
        "cross_validation": {"folds": 3, "seed": 82, "alphas": [1e-8, 1e-6]}},
        "reference_energy": {"per_species_E0_eV": {"Ni": 0.}, "fit_E0": True}}
    cfg["targets"] = {"energy": "energy", "forces": "forces"}
    cfg["model"]["fit"]["coefficient_penalty"] = coefficient_penalty
    if coefficient_penalty == "training_normalized":
        cfg["model"]["fit"]["normalization_weights"] = {"energy": .1, "forces": 1., "stress": 0.}
        cfg["model"]["fit"]["weights"] = {"energy": .05, "forces": .7}
    cfg["validation"] = {"checks": ["force_fd", "round_trip"]}
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    rng = np.random.default_rng(72)
    coefficients = rng.normal(size=len(basis.labels))*.01
    frames = []
    reference_squared_norms = []
    for i in range(12):
        atoms = atoms_fixture()
        atoms.positions += rng.normal(scale=.08, size=atoms.positions.shape)
        rows = _scalar_geometry_row(basis, atoms, True, False)
        reference_squared_norms.append(.1*(rows["energy"]/len(atoms))**2
                                        + np.mean(rows["forces"]**2, axis=0))
        atoms.calc = SinglePointCalculator(atoms, energy=rows["energy"]@coefficients-2.1*len(atoms),
                                            forces=(rows["forces"]@coefficients).reshape(-1, 3))
        frames.append(atoms)
    model = LinearModel(basis).fit(frames, config=cfg)
    metadata = model._fitted["fit_metadata"] if source == "shell" else model._fitted.fit_metadata
    assert metadata["objective"] == "physical_mse"
    assert metadata["coordinate_penalty_metric"] == ("training_normalized_diagonal"
        if coefficient_penalty == "training_normalized" else "euclidean_in_saved_compiler_coordinates")
    assert len(metadata["cross_validation"]["trials"]) == 2
    assert len(metadata["cross_validation"]["fold_indices"]) == len(frames)
    if coefficient_penalty == "training_normalized":
        reference_squared_norms = np.array(reference_squared_norms)
        np.testing.assert_allclose(metadata["coefficient_penalty_scales"],
                                   np.sqrt(reference_squared_norms.mean(axis=0)), rtol=2e-12, atol=0)
        folds = np.array(metadata["cross_validation"]["fold_indices"])
        for held, scale in enumerate(metadata["cross_validation"]["training_penalty_scales"]):
            np.testing.assert_allclose(scale, np.sqrt(reference_squared_norms[folds != held].mean(axis=0)),
                                       rtol=2e-12, atol=0)
    atoms = frames[0].copy()
    atoms.calc = model.ase_calculator(evaluator="auto" if source == "shell" else "torch")
    np.testing.assert_allclose(atoms.get_forces(), frames[0].get_forces(), rtol=1e-4, atol=2e-5)
    np.testing.assert_allclose(atoms.get_potential_energy(), frames[0].get_potential_energy(), atol=2e-5)


def tagged_config():
    return {
        "metadata": {"schema": "ye3t_config_v1", "name": "selected_tagged"},
        "representation": {
            "group": "O3", "ranks": [2, 4], "factorization": "cauchy", "subspace": "full",
            "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
            "uncoupled_factor_inputs": {"eta_count_per_rank": {2: 2, 4: 2},
                                       "l_max_per_rank": {2: 1, 4: 1}},
            "intermediates": {"young_kappa": "symmetric_only", "block_rotation": {"policy": "all_valid"}}},
        "basis": {
            "single_factors": {"species": ["Ni"], "chemical": {"kind": "explicit"},
                               "radial": {"family": "shifted_jacobi", "cutoff_A": 4.6}},
            "tensor_product": {"kind": "tagged", "tag_counts_per_rank": {2: [2], 4: [2]}},
            "catalogue": {"ranks": [2, 4], "nmax_per_rank": {2: 2, 4: 2},
                          "lmax_per_rank": {2: 1, 4: 1},
                          "source_block_partitions_by_rank": {2: [[2]], 4: [[2, 2]]},
                          "angular_patterns_by_rank": {2: [[1, 1]], 4: [[1, 1, 1, 1]]}}},
        "runtime": {"evaluator": "auto", "neighbors": "auto", "device": "cpu", "dtype": "float64"},
        "model": {}, "targets": {}, "validation": {}}


def _weighted_shell_frames(basis, count=8, seed=91):
    """Labelled Ni4 frames from fixed coefficients plus noise; frame 1 has no stress."""
    rng = np.random.default_rng(seed)
    coefficients = rng.normal(size=len(basis.labels))*.01
    frames, rows = [], []
    for index in range(count):
        atoms = atoms_fixture()
        atoms.positions += rng.normal(scale=.08, size=atoms.positions.shape)
        row = _scalar_geometry_row(basis, atoms, True, True)
        atoms.info["energy"] = float(row["energy"]@coefficients+rng.normal(scale=1e-3))
        atoms.arrays["forces"] = (row["forces"]@coefficients+rng.normal(scale=1e-3, size=3*len(atoms))).reshape(-1, 3)
        if index != 1:
            atoms.info["stress"] = row["stress"]@coefficients+rng.normal(scale=1e-4, size=6)
        atoms.info.update(wE=float(rng.uniform(.2, 3.)), wF=float(rng.uniform(.2, 3.)),
                          wS=0. if index == 1 else float(rng.uniform(.2, 3.)))
        frames.append(atoms)
        rows.append(row)
    return frames, rows


def _weighted_config(weight_keys=None):
    cfg = shell_config()
    cfg["model"]["fit"] = {"solver": "ridge", "objective": "physical_mse", "alpha": 1e-6,
                           "weights": {"energy": .1, "forces": 1., "stress": .5}}
    if weight_keys is not None:
        cfg["model"]["fit"]["weight_keys"] = weight_keys
    cfg["model"]["reference_energy"] = {"per_species_E0_eV": {"Ni": 0.}, "fit_E0": False}
    cfg["validation"] = {"checks": []}
    return cfg


def test_weight_keys_match_weighted_ridge_oracle_and_skip_unweighted_stress(tmp_path):
    cfg = _weighted_config({"energy": "wE", "forces": "wF", "stress": "wS"})
    cfg["runtime"]["cache"] = {"directory": str(tmp_path / "rows"), "mode": "auto"}
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    frames, rows = _weighted_shell_frames(basis)
    model = LinearModel(basis).fit(frames, config=cfg)
    beta = np.asarray(model._fitted["beta"]).reshape(-1)
    # Independent oracle: (1/S) sum_s [wE (dE/N)^2 + wF mean dF^2 + wS mean dsigma^2] + alpha |beta|^2.
    design, target = [], []
    for atoms, row in zip(frames, rows):
        n = len(atoms)
        blocks = (("energy", .1*atoms.info["wE"], row["energy"].reshape(1, -1)/n, [atoms.info["energy"]/n]),
                  ("forces", atoms.info["wF"], row["forces"], atoms.arrays["forces"].reshape(-1)),
                  ("stress", .5*atoms.info["wS"], row["stress"], atoms.info.get("stress", np.zeros(6))))
        for _, weight, x, y in blocks:
            if weight:
                design.append(np.sqrt(weight/len(x))*x)
                target.append(np.sqrt(weight/len(x))*np.asarray(y, float))
    x = np.vstack(design)/np.sqrt(len(frames))
    y = np.concatenate(target)/np.sqrt(len(frames))
    width = x.shape[1]
    oracle = np.linalg.lstsq(np.vstack((x, np.sqrt(1e-6)*np.eye(width))), np.r_[y, np.zeros(width)], rcond=None)[0]
    np.testing.assert_allclose(beta, oracle, rtol=1e-7, atol=1e-9)
    metadata = model._fitted["fit_metadata"]
    assert metadata["weight_keys"] == {"energy": "wE", "forces": "wF", "stress": "wS"}
    assert metadata["weighted_structure_counts"] == {"energy": 8, "forces": 8, "stress": 7}
    # The stress-free frame is scored only for energy and forces in skip mode.
    with pytest.raises(RuntimeError, match="no calculator"):
        model.score(frames, config=cfg)
    scores = model.score(frames, config=cfg, missing_targets="skip")
    assert scores["stress_structure_count"] == 7 and scores["energy_structure_count"] == 8


def test_unit_weight_factors_reproduce_unweighted_fit_and_require_positive_stress_labels(tmp_path):
    plain = _weighted_config()
    keyed = _weighted_config({"energy": "one", "forces": "one", "stress": "one"})
    for cfg in (plain, keyed):
        cfg["runtime"]["cache"] = {"directory": str(tmp_path / "rows"), "mode": "auto"}
    basis = Basis.from_config(plain["basis"], representation=YE3TRepresentation.from_config(plain["representation"]), runtime=plain["runtime"])
    frames, _ = _weighted_shell_frames(basis)
    frames = [frame for index, frame in enumerate(frames) if index != 1]
    for frame in frames:
        frame.info["one"] = 1.
    first = np.asarray(LinearModel(basis).fit(frames, config=plain)._fitted["beta"])
    basis = Basis.from_config(keyed["basis"], representation=YE3TRepresentation.from_config(keyed["representation"]), runtime=keyed["runtime"])
    second = np.asarray(LinearModel(basis).fit(frames, config=keyed)._fitted["beta"])
    np.testing.assert_array_equal(first, second)
    missing = [frame.copy() for frame in frames]
    del missing[0].info["stress"]
    with pytest.raises(ValueError, match="lacks precomputed 'stress'"):
        LinearModel(basis).fit(missing, config=keyed)
    del missing[1].info["one"]
    missing[0].info["one"] = 1.
    with pytest.raises(ValueError, match="lacks weight factor"):
        LinearModel(basis).fit(missing, config=keyed)


@pytest.mark.parametrize("fit_update", [
    {"objective": "source_default", "weight_keys": {"energy": "w"}},
    {"weight_keys": {"virial": "w"}},
    {"weight_keys": {"energy": ""}},
    {"weight_keys": {}},
    {"weights": {"energy": .1, "forces": 1., "stress": 0.}, "weight_keys": {"stress": "w"}},
])
def test_invalid_weight_keys_fail_before_fitting(fit_update):
    from ye3t_methods.config import resolve_linear_fit_config
    cfg = _weighted_config()
    cfg["model"]["fit"].update(fit_update)
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    with pytest.raises(ValueError):
        resolve_linear_fit_config(cfg, basis)


def test_runtime_content_guard_is_configurable_without_changing_basis_identity():
    # The fixed-content guard belongs to density/tagged catalogue previews.
    cfg = tagged_config()
    representation = YE3TRepresentation.from_config(cfg["representation"])
    default = Basis.from_config(cfg["basis"], representation=representation, runtime=cfg["runtime"])
    guarded = Basis.from_config(cfg["basis"], representation=representation,
                                runtime={**cfg["runtime"], "resource_limits": {"maximum_fixed_contents": 1}})
    assert guarded.resolution.sha256 == default.resolution.sha256
    with pytest.raises(MemoryError, match="maximum_fixed_contents=1"):
        guarded.catalogue.counts()
    assert guarded.catalogue.counts(maximum_fixed_contents=4096) == default.catalogue.counts()
    for value in (0, 2.5, "8"):
        with pytest.raises(ValueError, match="resource_limits"):
            Basis.from_config(cfg["basis"], representation=representation,
                              runtime={**cfg["runtime"], "resource_limits": {"maximum_fixed_contents": value}})
