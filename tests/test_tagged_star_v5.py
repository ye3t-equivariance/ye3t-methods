"""Explicit occurrence identities and compiler-backed tagged V5 workflows."""

import numpy as np
import pytest
from ase import Atoms

from ye3t_methods import Basis, LinearModel
from ye3t import YE3TRepresentation
from ye3t_methods.config import preset_config
from ye3t_methods.tagged_star import binding_rows


def test_bindings_preserve_periodic_image_identity():
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[2, 2, 2], pbc=True)
    edges = np.array([[0, 0], [0, 0]])
    shifts = np.array([[1, 0, 0], [-1, 0, 0]])
    rows = binding_rows(atoms, {2: {0: ((0, (1, 0, 0)), (0, (-1, 0, 0)))}}, 2, edges, shifts)
    assert rows["centers"].tolist() == [0]
    assert rows["tag_edges"].tolist() == [[0, 1]]
    with pytest.raises(ValueError, match="distinct atom-image"):
        binding_rows(atoms, {2: {0: ((0, (1, 0, 0)), (0, (1, 0, 0)))}}, 2, edges, shifts)
    with pytest.raises(ValueError, match="absent"):
        binding_rows(atoms, {1: {0: ((0, (0, 1, 0)),)}}, 1, edges, shifts)
    atoms.pbc = False
    with pytest.raises(ValueError, match="nonperiodic"):
        binding_rows(atoms, {1: {0: ((0, (1, 0, 0)),)}}, 1, edges, shifts)


def configuration(mode):
    config = preset_config("tagged", species=["H"], cutoff_A=3.)
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {rank: 1 for rank in range(1, 5)},
        "l_max_per_rank": {rank: 0 for rank in range(1, 5)}}
    config["basis"]["catalogue"] = {
        "nmax_per_rank": {rank: 1 for rank in range(1, 5)},
        "source_block_partitions_by_rank": {rank: [[rank]] for rank in range(1, 5)}}
    config["basis"]["tensor_product"] = {"kind": "tagged", "tag_realization": mode,
        "background_policy": "inclusive", "pooling_normalization": "ordered",
        "tag_counts_per_rank": {rank: [1] for rank in range(1, 5)}}
    config["runtime"].update(evaluator="reference", cache={"mode": "off"})
    return config


@pytest.mark.parametrize("mode", ["retained", "pooled_distinct", "pooled_all_assignments"])
def test_v5_request_routes_all_scalar_modes(mode):
    config = configuration(mode)
    config["basis"]["tensor_product"].pop("background_policy")
    config["basis"]["tensor_product"].pop("pooling_normalization")
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    request = basis.cauchy_compiler_request()
    assert request["family"] == "tagged_cauchy_carriers"
    assert request["source_realization"]["tag_realization"] == mode
    assert request["source_realization"]["background_policy"] == "inclusive"
    assert request["source_realization"]["pooling_normalization"] == "ordered"


def test_v5_retained_values_derivatives_and_scalar_roundtrip(tmp_path, monkeypatch):
    config = configuration("retained")
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, 0.2, 0], [-0.4, 1.1, 0]], cell=[6, 6, 6], pbc=True)
    bindings = {1: {0: ((1, (0, 0, 0)),), 1: ((0, (0, 0, 0)),), 2: ((0, (0, 0, 0)),)}}
    values, derivative = basis.create(atoms, bindings=bindings, derivatives=True)
    displaced = atoms.copy()
    displaced.positions[1, 0] += 1e-6
    np.testing.assert_allclose((basis.create(displaced, bindings=bindings)-values)/1e-6,
                               derivative[..., 1, 0], rtol=2e-5, atol=2e-5)
    frames = []
    beta = np.arange(values.shape[1], dtype=float) + .2
    from ye3t_methods.tagged_star import design
    stress_design = design(basis, atoms, bindings, stress=True)["stress"]
    deformed = atoms.copy()
    deformation = np.eye(3)
    deformation[0, 1] += 1e-6
    deformed.positions[:] = atoms.positions @ deformation
    deformed.cell[:] = np.asarray(atoms.cell) @ deformation
    finite_stress = ((basis.create(deformed, bindings=bindings).sum(0) - values.sum(0)) @ beta) / (1e-6 * atoms.get_volume())
    np.testing.assert_allclose(stress_design[5] @ beta, finite_stress, rtol=2e-5, atol=2e-6)
    for scale in (1., 1.03, 1.07):
        frame = atoms.copy()
        frame.positions *= scale
        row, jacobian = basis.create(frame, bindings=bindings, derivatives="summed")
        frame.info["energy"] = float(row.sum(0) @ beta)
        frame.arrays["forces"] = -np.einsum("faj,f->aj", jacobian, beta)
        frame.info["stress"] = design(basis, frame, bindings, stress=True)["stress"] @ beta
        frames.append(frame)
    model = LinearModel(basis).fit(frames, bindings=[bindings]*len(frames), regularization=1e-12, stress_weight=.5)
    predicted = model.predict(atoms, bindings=bindings)
    export_path = tmp_path / "unsupported_v5_lammps.json"
    with pytest.raises(ValueError, match="no qualified native LAMMPS exporter"):
        model.export_lammps(export_path)
    assert not export_path.exists()
    np.testing.assert_allclose(predicted["energy"], frames[0].info["energy"], atol=1e-7)
    config["model"] = {"kind": "linear", "output": {"scope": "total_energy"},
        "fit": {"solver": "ridge", "alpha": 1e-12, "objective": "physical_mse",
                "weights": {"energy": 1., "forces": 1., "stress": .5}},
        "reference_energy": {"per_species_E0_eV": {"H": 0.}, "fit_E0": False}}
    config["targets"] = {"energy": "energy", "forces": "forces", "stress": "stress"}
    config["validation"] = {"checks": ["force_fd", "round_trip"]}
    configured = LinearModel(basis).fit(frames, bindings=[bindings]*len(frames), config=config)
    np.testing.assert_allclose(configured.predict(atoms, bindings=bindings)["forces"], predicted["forces"], atol=1e-7)
    assert configured._fitted["fit_metadata"]["configured_validation"]["results"]["round_trip"]["passed"]
    saved = model.write(tmp_path / "v5.ye3t.json")
    from ye3t import couplings
    def forbid_reconstruction(*args, **kwargs):
        raise AssertionError("Saved V5 replay must not reconstruct coefficients.")
    monkeypatch.setattr(couplings, "compile", forbid_reconstruction)
    restored = LinearModel.read(saved)
    replay = restored.predict(atoms, bindings=bindings)
    np.testing.assert_array_equal(replay["forces"], predicted["forces"])
    np.testing.assert_array_equal(replay["stress"], predicted["stress"])


def test_v5_one_tag_pooling_maps_explicit_retained_sum_through_compiler_lift():
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, .2, 0], [-.4, 1.1, 0]])
    bases = {}
    for mode in ("retained", "pooled_distinct", "pooled_all_assignments"):
        config = configuration(mode)
        bases[mode] = Basis.from_config(config["basis"],
            representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    reference = np.zeros_like(bases["pooled_distinct"].create(atoms))
    for center in range(len(atoms)):
        for atom in range(len(atoms)):
            if center != atom:
                reference += bases["retained"].create(atoms, bindings={1: {center: ((atom, (0, 0, 0)),)}})
    for mode in ("pooled_distinct", "pooled_all_assignments"):
        actual = bases[mode].create(atoms)
        mapped = reference.copy()
        compiled = bases[mode]._tagged_star_compiled["catalogues"][0]["compiled"]
        for block in compiled["source_blocks"]:
            lift = block["source_lift"]
            assert lift["section_domain"] == "complete_compatible_role_occupation_space"
            for descriptor in block["inventory"]:
                start, stop = descriptor["component_slice"]
                mapped[:, start:stop] *= lift["section_normalization"]
        np.testing.assert_allclose(actual, mapped, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="do not accept"):
        bases["pooled_all_assignments"].create(atoms, bindings={1: {0: ((1, (0, 0, 0)),)}})
    with pytest.raises(ValueError, match="one mapping per structure"):
        bases["retained"].create_many([atoms, atoms], bindings=[{}])


def test_v5_so3_preserves_odd_scalar_and_complete_tag_components():
    config = configuration("retained")
    config["representation"].update(group="SO3", ranks=[3],
        parent={"young_lambda": "(N)", "L": 0},
        source_sectors={"young_lambda": "all", "L": [0]},
        uncoupled_factor_inputs={"eta_max_per_rank": {3: 1}, "l_max_per_rank": {3: 1}})
    config["basis"]["catalogue"] = {"nmax_per_rank": {3: 1}, "source_block_partitions_by_rank": {3: [[3]]}}
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {3: [3]}
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    atoms = Atoms("H4", positions=[[0, 0, 0], [1, .1, 0], [.1, 1.1, 0], [0, .2, 1.2]])
    bindings = {3: {0: ((1, (0, 0, 0)), (2, (0, 0, 0)), (3, (0, 0, 0)))}}
    values = basis.create(atoms, bindings=bindings)
    compiled = basis._tagged_star_compiled["catalogues"][0]["compiled"]
    assert values.shape == (len(atoms), compiled["component_count"])
    assert np.isfinite(values).all()
    assert not values[1:].any()
    labels = [feature.as_dict()["compiler_descriptor"]["label"] for feature in basis.labels]
    assert all(label["target_parity"] is None for label in labels)
    assert any(label["source_component_parity"] == -1 for label in labels)
    assert any(len(label["tag_partition"]) > 1 for label in labels)
    from ye3t_methods.tagged_star import design
    with pytest.raises(ValueError, match="trivial tag Young"):
        design(basis, atoms, bindings)


def test_v5_explicit_full_contents_remain_center_specific():
    config = configuration("retained")
    config["representation"]["ranks"] = [4]
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {4: 1}, "l_max_per_rank": {4: 0}}
    factors = config["basis"]["single_factors"]
    factors["species"] = ["H", "He"]
    factors["radial"]["bonds"] = {"H-H": {"cutoff_A": 3.},
        "H-He": {"cutoff_A": 3.}, "He-He": {"cutoff_A": 3.}}
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {4: [1]}
    config["basis"]["catalogue"] = {"nmax_per_rank": {4: 1},
        "source_block_partitions_by_rank": {4: [[4]]}, "generated_ranks": [],
        "explicit_labels": [{"center": center, "chemical": [neighbor]*4,
                             "radial": [0]*4, "angular": [0]*4, "tag_counts": [1]}
                            for center, neighbor in (("H", "H"), ("He", "He"))]}
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    atoms = Atoms(["H", "He", "H", "He"], positions=[[0, 0, 0], [.5, .2, 0], [1, 0, 0], [.5, 1, 0]])
    bindings = {1: {0: ((2, (0, 0, 0)),), 2: ((0, (0, 0, 0)),),
                    1: ((3, (0, 0, 0)),), 3: ((1, (0, 0, 0)),)}}
    values = basis.create(atoms, bindings=bindings)
    assert values.shape == (len(atoms), 2)
    for index, feature in enumerate(basis.labels):
        center = feature.as_dict()["central_species"]
        active = np.asarray(atoms.get_chemical_symbols()) == center
        assert not values[~active, index].any()
        assert values[active, index].any()


def test_v5_unresolved_distinct_image_never_resolves_implicitly(monkeypatch):
    config = configuration("pooled_distinct")
    config["representation"]["ranks"] = [4]
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {4: 1}, "l_max_per_rank": {4: 2}}
    config["basis"]["catalogue"] = {"nmax_per_rank": {4: 1},
        "source_block_partitions_by_rank": {4: [[2, 2]]},
        "angular_patterns_by_rank": {4: [[1, 1, 2, 2]]}}
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {4: [2]}
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    plan = basis.catalogue.plan()
    def forbidden(*args, **kwargs):
        raise AssertionError("Normal materialization must not discover a source image.")
    monkeypatch.setattr(type(plan), "resolve_physical_image", forbidden)
    assert plan.preflight_counts()["count"] is None
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, .2, 0], [-.4, 1.1, 0]])
    with pytest.raises(NotImplementedError, match="unresolved"):
        basis.create(atoms)


def test_v5_native_primitive_geometry_and_position_derivatives():
    from ye3t.runtime.execution_plan import native_execution_plan_capabilities
    if not native_execution_plan_capabilities()["cpu"]:
        pytest.skip("requires the optional Core native CPU extension")
    config = configuration("retained")
    representation = YE3TRepresentation.from_config(config["representation"])
    reference = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
    native = Basis.from_config(config["basis"], representation=representation,
                              runtime=dict(config["runtime"], evaluator="native_cpu"))
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, .2, 0], [-.4, 1.1, 0]])
    bindings = {1: {0: ((1, (0, 0, 0)),), 1: ((0, (0, 0, 0)),), 2: ((0, (0, 0, 0)),)}}
    expected = reference.create(atoms, bindings=bindings, derivatives="summed")
    actual = native.create(atoms, bindings=bindings, derivatives="summed")
    assert native.backend == "native_cpu"
    for left, right in zip(actual, expected):
        np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)


def test_v5_zero_tags_require_no_binding():
    config = configuration("retained")
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {rank: [0] for rank in range(1, 5)}
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, .2, 0], [-.4, 1.1, 0]])
    values = basis.create(atoms)
    assert values.shape == (3, 4)
    assert np.isfinite(values).all()


def test_v5_retained_periodic_images_of_one_atom_are_distinct_arguments():
    config = configuration("retained")
    config["representation"]["ranks"] = [2]
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: 1}, "l_max_per_rank": {2: 0}}
    config["basis"]["catalogue"] = {"nmax_per_rank": {2: 1}, "source_block_partitions_by_rank": {2: [[2]]}}
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {2: [2]}
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[2, 2, 2], pbc=True)
    bindings = {2: {0: ((0, (1, 0, 0)), (0, (-1, 0, 0)))}}
    values, derivative = basis.create(atoms, bindings=bindings, derivatives=True)
    assert values.shape == (1, 1)
    assert values[0, 0] != 0
    np.testing.assert_array_equal(derivative, 0.)


def test_v5_nonzero_angular_output_keeps_explicit_input_patterns():
    config = configuration("retained")
    config["representation"].update(ranks=[2],
        parent={"young_lambda": "(N)", "L": 1, "parity": "odd"},
        source_sectors={"young_lambda": "all", "L": [1]},
        uncoupled_factor_inputs={"eta_max_per_rank": {2: 1}, "l_max_per_rank": {2: 1}})
    config["basis"]["catalogue"] = {"nmax_per_rank": {2: 1},
        "source_block_partitions_by_rank": {2: [[1, 1]]}, "angular_patterns_by_rank": {2: [[0, 1]]}}
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {2: [1]}
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, .2, 0], [-.4, 1.1, 0]])
    values = basis.create(atoms, bindings={1: {0: ((1, (0, 0, 0)),)}})
    assert values.shape[1] == 3 * len(basis.labels)
    for feature in basis.labels:
        label = feature.as_dict()["compiler_descriptor"]["label"]
        assert label["target_L"] == 1
        assert label["target_parity"] == -1


@pytest.mark.parametrize("location", ["external", "embedded"])
def test_v5_reference_artifact_cannot_enter_normal_basis(location, tmp_path):
    import json
    from ye3t.couplings.tagged_star import compile_star as compile_reference_star
    from ye3t.couplings import validate_tagged_cauchy_carriers
    config = configuration("retained")
    representation = YE3TRepresentation.from_config(config["representation"])
    basis = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
    reference = compile_reference_star(basis.cauchy_compiler_request(), reference_only=True)
    assert validate_tagged_cauchy_carriers(reference)
    if location == "external":
        supplied = Basis.from_config(config["basis"], representation=representation,
                                    runtime=config["runtime"], compiled_plan=reference)
        with pytest.raises(ValueError, match="reference-only"):
            supplied.create(Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]))
    else:
        path = tmp_path / "reference.ye3t.json"
        path.write_text(json.dumps({"schema": "ye3t_methods_tagged_star_model_v5",
            "construction": basis._construction,
            "compiled": {"schema": "ye3t_methods_tagged_star_centers_v5",
                         "catalogues": [{"center": None, "compiled": reference}]},
            "reference_energies": {}, "fitted": {"kind": "tagged_star_scalar_v5",
                "beta": [0.] * reference["multiplet_count"]}}))
        with pytest.raises(ValueError, match="reference-only"):
            LinearModel.read(path)


def test_v5_auto_native_dispatch_and_lightweight_reference_fallback(monkeypatch):
    from ye3t.runtime import execution_plan
    config = configuration("pooled_distinct")
    config["representation"]["ranks"] = [2]
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: 1}, "l_max_per_rank": {2: 0}}
    config["basis"]["catalogue"] = {"nmax_per_rank": {2: 1}, "source_block_partitions_by_rank": {2: [[2]]}}
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {2: [2]}
    config["runtime"]["evaluator"] = "auto"
    representation = YE3TRepresentation.from_config(config["representation"])
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, .2, 0], [-.4, 1.1, 0]])
    installed_native = execution_plan._prebuilt_extension() is not None
    automatic = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
    expected = automatic.create(atoms)
    assert automatic.backend == ("native_cpu" if installed_native else "reference")
    assert any(block["effective_tag_count"] == 2 for center, block in automatic._tagged_star_blocks)
    if installed_native:
        def forbid_tuples(*args, **kwargs):
            raise AssertionError("Eligible V5 auto distinct pooling must use the native partition sum.")
        for runtime in automatic._tagged_star_runtimes:
            monkeypatch.setattr(runtime, "_tuples", forbid_tuples)
        np.testing.assert_array_equal(automatic.create(atoms), expected)
    with monkeypatch.context() as patch:
        def forbidden(*args, **kwargs):
            raise AssertionError("Count-only planning must not inspect or JIT the runtime.")
        patch.setattr(execution_plan, "_prebuilt_extension", forbidden)
        unresolved_runtime = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
        assert unresolved_runtime.resolution.capability_report["selected_evaluator"] == "auto"
        assert unresolved_runtime.cauchy_compiler_request()["source_realization"]["tag_realization"] == "pooled_distinct"
    monkeypatch.setattr(execution_plan, "_prebuilt_extension", lambda: None)
    def forbid_jit(*args, **kwargs):
        raise AssertionError("V5 auto must not initialize JIT or change the environment.")
    monkeypatch.setattr(execution_plan, "_load_extension", forbid_jit)
    fallback = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
    np.testing.assert_allclose(fallback.create(atoms), expected, rtol=1e-12, atol=1e-12)
    assert fallback.backend == "reference"
    strict = Basis.from_config(config["basis"], representation=representation,
                              runtime=dict(config["runtime"], evaluator="native_cpu"))
    with pytest.raises(RuntimeError, match="requires the installed Core native runtime"):
        strict.create(atoms)


@pytest.mark.parametrize("selected", [False, True])
def test_v5_summed_species_force_rows_avoid_center_jacobian(selected, monkeypatch):
    import torch
    from ye3t_methods.tagged_star import design
    from ye3t_methods.atomistic.tagged_cauchy_carriers import _TaggedCauchyOccurrenceSource
    config = configuration("retained")
    config["representation"]["ranks"] = [2]
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: 2}, "l_max_per_rank": {2: 0}}
    factors = config["basis"]["single_factors"]
    factors["species"] = ["H", "He"]
    factors["radial"]["bonds"] = {"H-H": {"cutoff_A": 3.},
        "H-He": {"cutoff_A": 3.}, "He-He": {"cutoff_A": 3.}}
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {2: [1]}
    config["basis"]["catalogue"] = {"nmax_per_rank": {2: 1},
        "source_block_partitions_by_rank": {2: [[2], [1, 1]]}}
    if selected:
        config["basis"]["catalogue"].update(generated_ranks=[], explicit_labels=[
            {"center": species, "chemical": [species]*2, "radial": [0]*2,
             "angular": [0]*2, "tag_counts": [1]} for species in ("H", "He")])
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    atoms = Atoms(["H", "He", "H", "He"], positions=[[0, 0, 0], [.7, .1, 0], [1.2, .2, .1], [.4, 1.1, .2]])
    bindings = {1: {0: ((2, (0, 0, 0)),), 2: ((0, (0, 0, 0)),),
                    1: ((3, (0, 0, 0)),), 3: ((1, (0, 0, 0)),)}}
    calls, primitive_calls = [], []
    original_grad = torch.autograd.grad
    def gradient(*args, **kwargs):
        calls.append(1)
        return original_grad(*args, **kwargs)
    original_primitive = _TaggedCauchyOccurrenceSource.evaluate_primitive_channels
    def primitive(*args, **kwargs):
        primitive_calls.append(1)
        return original_primitive(*args, **kwargs)
    monkeypatch.setattr(torch.autograd, "grad", gradient)
    monkeypatch.setattr(_TaggedCauchyOccurrenceSource, "evaluate_primitive_channels", staticmethod(primitive))
    values, full = basis.create(atoms, bindings=bindings, derivatives=True)
    width = len(basis.labels)
    assert len(calls) == len(atoms)*width and len(primitive_calls) == 1
    calls.clear()
    primitive_calls.clear()
    summed_values, summed = basis.create(atoms, bindings=bindings, derivatives="summed")
    assert len(calls) == width and len(primitive_calls) == 1
    np.testing.assert_array_equal(summed_values, values)
    np.testing.assert_allclose(summed, full.sum(0), rtol=1e-12, atol=1e-12)
    calls.clear()
    primitive_calls.clear()
    rows = design(basis, atoms, bindings, forces=True)
    masks = ([np.ones(len(atoms), dtype=bool)] if selected else
             [np.asarray(atoms.get_chemical_symbols()) == species for species in basis.elements])
    assert len(calls) == len(masks)*width and len(primitive_calls) == 1
    expected = np.concatenate([-full[mask].sum(0).reshape(width, -1).T for mask in masks], axis=1)
    np.testing.assert_allclose(rows["forces"], expected, rtol=1e-12, atol=1e-12)
    beta = np.linspace(-.02, .03, rows["energy"].size)
    energies = []
    for sign in (-1, 1):
        moved = atoms.copy()
        moved.positions[1, 0] += sign*1e-6
        energies.append(float(design(basis, moved, bindings)["energy"] @ beta))
    np.testing.assert_allclose((rows["forces"] @ beta).reshape(len(atoms), 3)[1, 0],
                               -(energies[1]-energies[0])/2e-6, rtol=2e-7, atol=2e-7)
