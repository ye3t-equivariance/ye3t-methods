"""Compiler-owned profile selection through the existing public Basis workflow."""

from importlib import import_module
import os

from ase import Atoms
import numpy as np
import pytest

from ye3t import YE3TRepresentation, couplings


def _inputs(profile):
    representation = YE3TRepresentation.from_config({
        "group": "O3", "ranks": [4],
        "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
        "factorization": "cauchy", "subspace": "full",
        "uncoupled_factor_inputs": {"eta_max_per_rank": {4: 1}, "l_max_per_rank": {4: 0}},
        "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}},
    })
    basis = {
        "single_factors": {"species": ["Ni"], "chemical": {"kind": "explicit"},
            "radial": {"family": "shifted_jacobi", "bonds": {"Ni-Ni": {"cutoff_A": 4.5}}}},
        "tensor_product": {"kind": "tagged", "source_profile": profile, "tag_counts_per_rank": {4: [2]}},
        "catalogue": {"ranks": [4], "nmax_per_rank": {4: 1}, "lmax_per_rank": {4: 0},
                      "source_block_partitions_by_rank": {4: [[4]]}},
    }
    runtime = {"evaluator": "reference", "neighbors": "auto", "device": "cpu", "dtype": "float64",
               "cache": {"mode": "off"}}
    return representation, basis, runtime


@pytest.mark.parametrize("profile, expected", [("A", 1), ("B", 4)])
def test_methods_preview_and_profile_artifact_forwarding(profile, expected, monkeypatch):
    from ye3t_methods import Basis
    representation, config, runtime = _inputs(profile)
    def forbidden(*args, **kwargs):
        raise AssertionError("Public preview compiled coefficients")
    with monkeypatch.context() as patch:
        patch.setattr(couplings, "compile", forbidden)
        basis = Basis.from_config(config, representation=representation, runtime=runtime)
        preview = basis.catalogue.counts()
        request = basis.cauchy_compiler_request()
    assert preview["exact_total_per_center"] == expected
    assert preview["by_component"]["main"]["independent_inventory"]["source_profile"] == profile
    assert request["catalogue"].get("source_profile", "B") == profile


@pytest.mark.parametrize("owner", ["ye3t_methods", "ye3t_ace"])
def test_profile_a_values_exact_absence_and_position_derivatives(owner, monkeypatch, tmp_path):
    pytest.importorskip(owner)
    Basis = import_module(owner+".linear").Basis
    representation, config, runtime = _inputs("A")
    if owner == "ye3t_ace":
        # Experimental ACE's legacy radial parser uses a global cutoff.
        # Its source profile and coefficient inventory must still be propagated.
        config["single_factors"]["radial"] = {"family": "shifted_jacobi", "cutoff_A": 4.5}
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    basis = Basis.from_config(config, representation=representation, runtime=runtime)
    atoms = Atoms("Ni5", positions=((0, 0, 0), (1.2, 0.1, 0.2), (-0.2, 1.4, 0.3),
                                   (0.1, -0.2, 1.7), (1.0, 1.1, 0.8)))
    values, derivative = basis.create(atoms, derivatives=True)
    assert values.shape == (5, 1) and np.linalg.norm(values) > 0
    step = 2e-5
    shifted = []
    for sign in (-1, 1):
        perturbed = atoms.copy()
        perturbed.positions[1, 0] += sign*step
        shifted.append(basis.create(perturbed))
    np.testing.assert_allclose(derivative[:, :, 1, 0], (shifted[1]-shifted[0])/(2*step),
                               rtol=2e-5, atol=2e-8)
    absent, absent_derivative = basis.create(atoms[:4], derivatives=True)
    assert np.count_nonzero(absent) == np.count_nonzero(absent_derivative) == 0
    artifact = basis._descriptor.metadata["tagged_cauchy_image_compiled"]
    loaded = type(artifact).from_dict(artifact.to_dict(), compiler_validation="integrity")
    def forbidden(*args, **kwargs):
        raise AssertionError("An explicit compiled artifact must not replan or recompile")
    with monkeypatch.context() as patch:
        patch.setattr(couplings, "count", forbidden)
        patch.setattr(couplings, "compile", forbidden)
        rebound = Basis.from_config(config, representation=representation, runtime=runtime,
                                    compiled_cauchy_artifact=loaded)
        np.testing.assert_allclose(rebound.create(atoms), values, rtol=0, atol=1e-12)


@pytest.mark.parametrize("owner", ["ye3t_methods", "ye3t_ace"])
@pytest.mark.parametrize("name, alias", [("inclusive_moments", "B"), ("distinct_occurrences", "A")])
def test_descriptive_profile_names_preserve_existing_requests(owner, name, alias):
    Basis = import_module(owner+".linear").Basis
    representation, config, runtime = _inputs(name)
    if owner == "ye3t_ace":
        config["single_factors"]["radial"] = {"family": "shifted_jacobi", "cutoff_A": 4.5}
    named = Basis.from_config(config, representation=representation, runtime=runtime)
    config["tensor_product"]["source_profile"] = alias
    old = Basis.from_config(config, representation=representation, runtime=runtime)
    assert named.cauchy_compiler_request() == old.cauchy_compiler_request()
    assert named.catalogue.counts() == old.catalogue.counts()


def test_profile_a_is_not_silently_used_for_ordinary_density():
    from ye3t_methods import Basis
    representation, config, runtime = _inputs("A")
    config["tensor_product"] = {"kind": "density", "source_profile": "A"}
    with pytest.raises(ValueError, match="ordinary density stays inclusive"):
        Basis.from_config(config, representation=representation, runtime=runtime)


@pytest.mark.parametrize("owner", ["ye3t_methods", "ye3t_ace"])
def test_source_cache_uses_compiler_inventory_and_warm_reuse(owner, monkeypatch, tmp_path):
    pytest.importorskip(owner)
    linear = import_module(owner+".linear")
    monkeypatch.setattr(linear, "default_linear_cache_directory", lambda: tmp_path)
    monkeypatch.setenv("YE3T_CACHE_MODE", "auto")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path/"core"))
    representation, config, runtime = _inputs("A")
    runtime["cache"]["mode"] = "auto"
    if owner == "ye3t_ace":
        config["single_factors"]["radial"] = {"family": "shifted_jacobi", "cutoff_A": 4.5}
    basis = linear.Basis.from_config(config, representation=representation, runtime=runtime)
    request = basis.cauchy_compiler_request()
    report = couplings.count(request)
    cache_dir = tmp_path/"compiler"/"tagged_cauchy_image"
    cache_dir.mkdir(parents=True)
    # Request-only entries cannot identify the planner's coordinate convention.
    # Such an old filename must never override the current inventory.
    (cache_dir/(request["request_hash"]+".json")).write_text("old request-only cache")
    atoms = Atoms("Ni5", positions=((0, 0, 0), (1.2, 0.1, 0.2), (-0.2, 1.4, 0.3),
                                   (0.1, -0.2, 1.7), (1.0, 1.1, 0.8)))
    expected = basis.create(atoms)
    assert (cache_dir/(report.convention_hash+".json")).is_file()

    def forbidden(*args, **kwargs):
        raise AssertionError("Warm application cache rebuilt coupling coefficients")
    monkeypatch.setattr(couplings, "compile", forbidden)
    warm = linear.Basis.from_config(config, representation=representation, runtime=runtime)
    np.testing.assert_allclose(warm.create(atoms), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("owner", ["ye3t_methods", "ye3t_ace"])
@pytest.mark.parametrize("profile", ["A", "B", "B_mixed"])
def test_profiles_native_values_derivatives_and_saved_model(owner, profile, monkeypatch, tmp_path):
    pytest.importorskip(owner)
    library = os.environ.get("YE3T_TAGGED_C_API_LIBRARY")
    if not library or not os.path.isfile(library):
        pytest.skip("requires YE3T_TAGGED_C_API_LIBRARY pointing to the compiled native library")
    linear = import_module(owner + ".linear")
    module = import_module(owner + (".atomistic" if owner == "ye3t_methods" else "")
                           + ".tagged_cauchy_image")
    representation, config, runtime = _inputs("B" if profile == "B_mixed" else profile)
    if profile == "B_mixed":
        representation = YE3TRepresentation.from_config({
            "group": "O3", "ranks": [4],
            "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
            "factorization": "cauchy", "subspace": "full",
            "uncoupled_factor_inputs": {"eta_max_per_rank": {4: 2}, "l_max_per_rank": {4: 1}},
            "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}},
        })
        config["catalogue"].update({"nmax_per_rank": {4: 2}, "lmax_per_rank": {4: 1},
            "source_block_partitions_by_rank": {4: [[2, 2]]},
            "angular_patterns_by_rank": {4: [[1, 1, 1, 1]]}})
    if owner == "ye3t_ace":
        config["single_factors"]["radial"] = {"family": "shifted_jacobi", "cutoff_A": 4.5}
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path / "cache"))
    basis = linear.Basis.from_config(config, representation=representation, runtime=runtime)
    if profile == "B_mixed":
        initial = basis.catalogue.counts()["by_component"]["main"]
        assert initial["coefficient_materialization_performed"] is False
        basis.catalogue.plan().resolve_physical_image()
        inventory = basis.catalogue.counts()["by_component"]["main"]["independent_inventory"]
        assert inventory["rule"] == "exact_source_image_ldl_v1"
    atoms = Atoms("Ni5", positions=((0, 0, 0), (1.2, 0.1, 0.2), (-0.2, 1.4, 0.3),
                                   (0.1, -0.2, 1.7), (1.0, 1.1, 0.8)),
                  cell=((10, 0, 0), (0.4, 11, 0), (0.3, 0.2, 12)), pbc=True)
    values = basis.create(atoms)
    evaluator = basis._descriptor.metadata["tagged_cauchy_image_evaluator"]
    beta = 0.31 + 0.17 * np.arange(values.shape[1])
    model = linear.LinearModel(basis)
    model._fitted = module.TaggedCauchyImageLinearModel(evaluator, {"Ni": beta}, {"Ni": 0.0})
    saved = model.write(tmp_path / (profile + ".ye3t.json"))
    restored = linear.LinearModel.read(saved)
    assert [label.as_dict() for label in restored.labels] == [
        label.as_dict() for label in model.labels]

    reference = model.ase_calculator(evaluator="torch")
    native = restored.ase_calculator(evaluator="native_cpu", native_library=library)
    try:
        for displacement in (0.0, 0.13):
            expected, actual = atoms.copy(), atoms.copy()
            expected.positions[1, 0] += displacement
            actual.positions[1, 0] += displacement
            expected.calc, actual.calc = reference, native
            np.testing.assert_allclose(actual.get_potential_energy(), expected.get_potential_energy(),
                                       rtol=0, atol=1e-9)
            np.testing.assert_allclose(actual.get_forces(), expected.get_forces(), rtol=0, atol=1e-8)
            np.testing.assert_allclose(actual.get_stress(), expected.get_stress(), rtol=0, atol=1e-8)
            np.testing.assert_allclose(native.native_runtime.evaluate_atoms(
                actual, return_features=True)[4], basis.create(expected), rtol=0, atol=1e-8)
        # Strict native execution above must provide its actual loaded runtime.
        assert native.native_runtime.library is not None
        atoms.calc = native
        forces, stress = atoms.get_forces(), atoms.get_stress()
        assert np.linalg.norm(forces) > 1e-6 and np.linalg.norm(stress) > 1e-8
        step = 2e-5
        energies = []
        for sign in (-1, 1):
            moved = atoms.copy()
            moved.positions[1, 0] += sign * step
            moved.calc = native
            energies.append(moved.get_potential_energy())
        np.testing.assert_allclose(forces[1, 0], -(energies[1] - energies[0]) / (2 * step),
                                   rtol=2e-5, atol=2e-8)
        for index, (left, right) in enumerate(((0, 0), (1, 1), (2, 2),
                                              (1, 2), (0, 2), (0, 1))):
            energies = []
            for sign in (-1, 1):
                strain = np.zeros((3, 3))
                strain[left, right] = strain[right, left] = sign * step
                moved = atoms.copy()
                moved.set_cell(np.asarray(atoms.cell) @ (np.eye(3) + strain), scale_atoms=True)
                moved.calc = native
                energies.append(moved.get_potential_energy())
            divisor = 2 * step * atoms.get_volume() * (1 if left == right else 2)
            np.testing.assert_allclose(stress[index], (energies[1] - energies[0]) / divisor,
                                       rtol=2e-5, atol=2e-8)
        # A requires four distinct occurrences; this B selection requires two.
        absent = atoms[:4 if profile == "A" else 2]
        absent.calc = native
        assert absent.get_potential_energy() == 0.0
        assert np.count_nonzero(absent.get_forces()) == np.count_nonzero(absent.get_stress()) == 0
        assert np.count_nonzero(native.native_runtime.evaluate_atoms(
            absent, return_features=True)[4]) == 0
    finally:
        native.native_runtime.close()
