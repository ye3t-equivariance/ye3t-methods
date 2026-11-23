"""Root-specific explicit inputs through the installed public linear workflow."""

from copy import deepcopy
import json

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from ye3t import YE3TRepresentation, couplings
from ye3t_methods import Basis, LinearModel
from ye3t_methods.config import preset_config


@pytest.fixture(autouse=True, params=["ye3t_methods", "ye3t_ace"])
def consumer(request, monkeypatch):
    import importlib
    import os
    package = pytest.importorskip(request.param + ".linear")
    config_module = importlib.import_module(request.param + ".config")
    monkeypatch.setattr(request.module, "Basis", package.Basis)
    monkeypatch.setattr(request.module, "LinearModel", package.LinearModel)
    monkeypatch.setattr(request.module, "preset_config", config_module.preset_config)
    if request.param == "ye3t_ace" and not os.environ.get("YE3T_TAGGED_C_API_LIBRARY"):
        # Exercise the same supported C ABI with an explicitly supplied library;
        # the experimental ACE installation may omit the optional native build.
        native = importlib.import_module(request.param + ".tagged_cauchy_native")
        if native._bundled_native_library_path() is None:
            from ye3t_methods.atomistic.tagged_cauchy_native import _bundled_native_library_path
            library = _bundled_native_library_path()
            if library:
                monkeypatch.setenv("YE3T_TAGGED_C_API_LIBRARY", library)


def selected_config():
    config = preset_config("density", species=["H", "O"], cutoff_A=4.0)
    config["representation"]["uncoupled_factor_inputs"]["l_max_per_rank"] = {rank: 0 for rank in range(1, 5)}
    config["basis"]["catalogue"].update(
        nmax_per_rank={rank: 1 for rank in range(1, 5)},
        source_block_partitions_by_rank={rank: [[rank]] for rank in range(1, 5)},
        generated_ranks=[1, 2],
        explicit_labels=[{"center": "O", "chemical": ["H"] * 4,
                          "radial": [0] * 4, "angular": [0] * 4}])
    config["runtime"].update(evaluator="torch", cache={"mode": "off"})
    config["model"]["reference_energy"]["fit_E0"] = False
    return config


def build(config):
    return Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])


@pytest.mark.parametrize("feature_limit", [None, "all"])
def test_cached_tagged_request_reuses_inventory_and_adopts_legacy_name(tmp_path, monkeypatch, feature_limit):
    import importlib
    import ye3t.couplings as couplings
    import ye3t.couplings.tagged_artifact_cache as artifact_cache
    import ye3t.couplings.tagged_cauchy_general as general

    package = Basis.__module__.split(".")[0]
    prefix = package + (".atomistic" if package == "ye3t_methods" else "")
    descriptors = importlib.import_module(package + ".ace.descriptors").YE3TDescriptors
    representation = importlib.import_module(prefix + ".representations").YE3TRepresentation
    catalogue = {
        "nmax_per_rank": {1: 1, 2: 1}, "lmax_per_rank": {1: 0, 2: 0},
        "source_block_partitions_by_rank": {1: [[1]], 2: [[2]]},
        "tag_counts_by_rank": {1: [0], 2: [0, 1, 2]},
    }
    if feature_limit is not None:
        catalogue["max_features_per_rank"] = feature_limit
    config = {"representation": representation.tagged_cauchy_image(),
              "elements": ["H"], "backend": "auto", "tagged_cauchy_image": {
                  "catalogue": catalogue, "cutoff_A": 2., "compiled_cache_dir": tmp_path,
                  "compiler_validation": "certificate"}}
    first = descriptors.ye3t_basis(config)
    compiled = first.metadata["tagged_cauchy_image_compiled"]
    request = couplings.tagged_cauchy_image_request(catalogue=catalogue, species=("H",))
    legacy_request = tmp_path / (request["request_hash"] + ".json")
    alias = tmp_path / (request["request_hash"] + ".ref")
    payload = tmp_path / (compiled.plan.report.convention_hash + ".json")
    assert tuple(tmp_path.glob("*.json")) == (payload,)
    assert json.loads(alias.read_text())["artifact_hash"] == compiled.self_hash

    # A convention-keyed payload without the new reference is a supported
    # legacy layout. Resolve it without relocating its coefficient file.
    alias.unlink()
    migrated = descriptors.ye3t_basis(config)
    assert migrated.metadata["tagged_cauchy_image_compiled"].self_hash == compiled.self_hash
    assert alias.is_file() and payload.is_file() and not legacy_request.exists()

    def no_rebuild(*args, **kwargs):
        raise AssertionError("cache hit reconstructed its inventory or coefficients")

    monkeypatch.setattr(general, "_general_count", no_rebuild)
    monkeypatch.setattr(couplings, "compile", no_rebuild)
    monkeypatch.setattr(artifact_cache, "compile_tagged_cauchy_image", no_rebuild)
    cached = descriptors.ye3t_basis(config)
    assert cached.metadata["tagged_cauchy_image_compiled"].self_hash == compiled.self_hash

    # A real old request-key payload is also sufficient for count-free
    # adoption, and must leave one authoritative coefficient file behind.
    payload.replace(legacy_request)
    alias.unlink()
    adopted = descriptors.ye3t_basis(config)
    assert adopted.metadata["tagged_cauchy_image_compiled"].self_hash == compiled.self_hash
    assert tuple(tmp_path.glob("*.json")) == (payload,)
    assert alias.is_file() and not legacy_request.exists()
    atoms = Atoms("HH", positions=[[0, 0, 0], [.8, .2, .1]])
    np.testing.assert_array_equal(cached.create(atoms), first.create(atoms))
    np.testing.assert_array_equal(adopted.create(atoms), first.create(atoms))


def geometry():
    return Atoms("OHHOH", positions=[[0, 0, 0], [.8, .2, .1], [-.2, .9, 0],
                                     [1.5, 1.4, .3], [1.6, .3, 1.1]], cell=[8]*3, pbc=True)


def test_generated_union_root_binding_and_canonical_duplicates():
    config = selected_config()
    config["basis"]["catalogue"]["explicit_labels"] *= 2
    basis = build(config)
    preview = basis.catalogue.counts()["by_component"]["main"]
    assert preview["by_center"] == {"H": 4, "O": 5}
    assert preview["all_centers"] == 9
    assert len(basis.labels) == 9
    assert [label.as_dict() for label in basis.labels] == [label.as_dict() for label in build(json.loads(json.dumps(config))).labels]
    values, jacobian = basis.create(geometry(), derivatives=True)
    symbols = np.asarray(geometry().get_chemical_symbols())
    for index, label in enumerate(basis.labels):
        absent = symbols != label.as_dict()["central_species"]
        assert np.count_nonzero(values[absent, index]) == 0
        assert np.count_nonzero(jacobian[absent, index]) == 0
    step = 1e-5
    plus, minus = geometry(), geometry()
    plus.positions[1, 0] += step
    minus.positions[1, 0] -= step
    np.testing.assert_allclose((basis.create(plus)-basis.create(minus))/(2*step), jacobian[:, :, 1, 0], rtol=2e-7, atol=2e-8)
    _, summed = basis.create(geometry(), derivatives="summed")
    np.testing.assert_allclose(summed, jacobian.sum(axis=0), rtol=1e-14, atol=1e-14)


def test_explicit_only_empty_root_and_compiler_intermediates():
    config = selected_config()
    config["basis"]["catalogue"]["generated_ranks"] = []
    basis = build(config)
    assert basis.catalogue.counts()["by_component"]["main"]["by_center"] == {"H": 0, "O": 1}
    suggestions = basis.catalogue.intermediates(center="O")["main"]
    assert suggestions["labels"]
    assert all(row["tensor_order"] == 4 for row in suggestions["labels"])
    assert len(basis.labels) == 1
    assert np.count_nonzero(basis.create(geometry())[np.asarray(geometry().get_chemical_symbols()) == "H"]) == 0


def test_explicit_chemical_indices_refer_to_the_users_species_order():
    config = selected_config()
    config["basis"]["single_factors"]["species"] = ["O", "H"]
    config["basis"]["catalogue"].update(generated_ranks=[], explicit_labels=[{
        "center": 0, "chemical": [1]*4, "radial": [0]*4, "angular": [0]*4}])
    basis = build(config)
    assert basis.catalogue.counts()["by_component"]["main"]["by_center"] == {"H": 0, "O": 1}
    assert basis.labels[0].as_dict()["central_species"] == "O"


def test_root_selected_combined_components_reject_before_wrong_fitting_columns():
    config = selected_config()
    component = {"tensor_product": config["basis"].pop("tensor_product"),
                 "catalogue": config["basis"].pop("catalogue")}
    config["basis"]["components"] = {"first": component, "second": deepcopy(component)}
    with pytest.raises(NotImplementedError, match="selected readout integration"):
        build(config)


def test_explicit_shell_rejects_inadmissible_content_before_materialization(monkeypatch):
    config = preset_config("shell_density", species=["Ni"], cutoff_A=4.)
    config["basis"]["catalogue"]["explicit_labels"] = [{
        "center": "Ni", "chemical": ["Ni", "Ni"], "radial": [0, 0], "angular": [0, 2]}]
    monkeypatch.setattr(couplings, "count", lambda *a, **k: pytest.fail("validation allocated coordinates"))
    monkeypatch.setattr(couplings, "compile", lambda *a, **k: pytest.fail("validation compiled coefficients"))
    with pytest.raises(ValueError, match="no admissible coupling path"):
        build(config)


@pytest.mark.parametrize("backend", ["torch", "native_cpu"])
def test_selected_fit_round_trip_and_export(tmp_path, backend):
    config = selected_config()
    config["runtime"]["evaluator"] = backend
    config["targets"]["stress"] = "stress"
    config["model"]["fit"]["weights"]["stress"] = .2
    basis = build(config)
    weights = np.linspace(-.1, .2, len(basis.labels))
    frames = []
    design_rows = []
    for shift in (0., .03, -.04):
        atoms = geometry()
        atoms.positions[1, 1] += shift
        values, jacobian = basis.create(atoms, derivatives="summed")
        stress_rows = []
        for a, b in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
            strain = np.zeros((3, 3))
            strain[a, b] += .5
            strain[b, a] += .5
            plus, minus = atoms.copy(), atoms.copy()
            plus.set_cell(atoms.cell @ (np.eye(3) + 1e-6*strain), scale_atoms=True)
            minus.set_cell(atoms.cell @ (np.eye(3) - 1e-6*strain), scale_atoms=True)
            stress_rows.append((basis.create(plus).sum(0)-basis.create(minus).sum(0))
                               / (2e-6*atoms.get_volume()))
        design = {"energy": values.sum(axis=0, keepdims=True),
                  "forces": -jacobian.transpose(1, 2, 0).reshape(-1, len(weights)),
                  "stress": np.asarray(stress_rows)}
        atoms.calc = SinglePointCalculator(atoms, energy=float(values.sum(axis=0)@weights),
            forces=-np.einsum("f,fij->ij", weights, jacobian), stress=design["stress"]@weights)
        frames.append(atoms)
        design_rows.append(design)
    # Independent dense reference for the configured training-normalized ridge.
    # Its energy/force rows come from public descriptor derivatives and its
    # stress rows from finite strain. Nonzero alpha does not interpolate targets.
    weighted = []
    for atoms, design in zip(frames, design_rows):
        for kind, rows in design.items():
            rows = rows / len(atoms) if kind == "energy" else rows
            weighted.append(rows * np.sqrt(config["model"]["fit"]["weights"][kind]
                                           / (len(rows)*len(frames))))
    x = np.vstack(weighted)
    scales = np.linalg.norm(x, axis=0)
    scales = np.where(scales > 0, scales, 1.)
    augmented = np.vstack((x/scales, np.sqrt(config["model"]["fit"]["alpha"])*np.eye(len(weights))))
    target = np.concatenate((x@weights, np.zeros(len(weights))))
    reference_weights = np.linalg.lstsq(augmented, target, rcond=None)[0]/scales
    model = LinearModel(basis).fit(frames, config=config)
    saved = model.write(tmp_path / "selected.ye3t.json")
    restored = LinearModel.read(saved)
    np.testing.assert_allclose(restored.basis.create(frames[0]), basis.create(frames[0]), rtol=1e-13, atol=1e-13)
    assert [row.as_dict() for row in restored.basis.labels] == [row.as_dict() for row in basis.labels]
    for atoms, design in zip(frames, design_rows):
        left, right = atoms.copy(), atoms.copy()
        left.calc, right.calc = model.ase_calculator(evaluator=backend), restored.ase_calculator(evaluator=backend)
        np.testing.assert_allclose(left.get_potential_energy(), right.get_potential_energy(), rtol=0, atol=1e-10)
        np.testing.assert_allclose(left.get_forces(), right.get_forces(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(left.get_stress(), right.get_stress(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(right.get_potential_energy(), (design["energy"]@reference_weights)[0], rtol=0, atol=1e-5)
        np.testing.assert_allclose(right.get_forces(), (design["forces"]@reference_weights).reshape(-1, 3), rtol=0, atol=1e-5)
        np.testing.assert_allclose(right.get_stress(), design["stress"]@reference_weights, rtol=0, atol=1e-7)
        tensor = atoms.copy()
        tensor.calc = restored.ase_calculator(evaluator="torch")
        np.testing.assert_allclose(right.get_potential_energy(), tensor.get_potential_energy(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(right.get_forces(), tensor.get_forces(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(right.get_stress(), tensor.get_stress(), rtol=1e-10, atol=1e-10)
    assert model.export_lammps(tmp_path / "export.ye3t.json").exists()


def test_shell_explicit_union_counts_derivatives_and_round_trip(tmp_path, monkeypatch):
    config = preset_config("shell_density", species=["H", "O"], cutoff_A=4.)
    selection = selected_config()
    config["representation"] = selection["representation"]
    config["basis"]["catalogue"] = selection["basis"]["catalogue"]
    config["runtime"].update(evaluator="torch", cache={"mode": "off"})
    config["model"]["reference_energy"]["fit_E0"] = False
    with monkeypatch.context() as patch:
        patch.setenv("YE3T_CACHE_MODE", "off")
        patch.setattr(couplings, "count", lambda *a, **k: pytest.fail("screening allocated coordinates"))
        patch.setattr(couplings, "compile", lambda *a, **k: pytest.fail("screening compiled coefficients"))
        basis = build(config)
        preview = basis.catalogue.counts()
        assert preview["label_allocations"] == 0
        assert preview["status"] == "exact"
        assert not preview["coefficient_materialization_performed"]
    component, = basis.catalogue.plan().to_dict()["request"]["components"]
    counts = {group["center"]: couplings.count(group["request"])["multiplet_count"]
              for group in component["groups"]}
    assert preview["count"] == preview["component_count"] == sum(counts.values())
    assert counts["O"] > counts["H"]
    root_labels = list(basis.catalogue.plan().iter_labels())
    assert [row["center"] for row in root_labels] == [center for center in ("H", "O")
                                                       for _ in range(counts[center])]
    suggestions = basis.catalogue.intermediates(center="O")["shell_density"]
    assert len(suggestions["labels"]) == counts["O"]
    assert not suggestions["coefficient_materialization_performed"]
    values, jacobian = basis.create(geometry(), derivatives="summed")
    assert values.shape[1] == len(basis.labels) == sum(counts.values())
    assert [label.identity for label in basis.labels] == [row["center"] + ":" + row["label"]["coordinate_id"]
                                                          for row in root_labels]
    for index, label in enumerate(basis.labels):
        absent = np.asarray(geometry().get_chemical_symbols()) != label.as_dict()["central_species"]
        assert np.count_nonzero(values[absent, index]) == 0
    weights = np.linspace(-.1, .2, len(basis.labels))
    atoms = geometry()
    atoms.calc = SinglePointCalculator(atoms, energy=float(values.sum(0)@weights),
        forces=-np.einsum("f,fij->ij", weights, jacobian))
    model = LinearModel(basis).fit([atoms], config=config)
    restored = LinearModel.read(model.write(tmp_path / "shell.ye3t.json"))
    np.testing.assert_allclose(restored.basis.create(atoms), values, rtol=1e-12, atol=1e-12)


def test_explicit_mixed_angular_tagged_content_preserves_nontrivial_intermediates():
    config = selected_config()
    config["basis"]["tensor_product"] = {"kind": "tagged", "source_profile": "inclusive_moments",
        "tag_counts_per_rank": {1: [1], 2: [2], 3: [2], 4: [2]}}
    config["representation"]["uncoupled_factor_inputs"]["l_max_per_rank"][4] = 1
    config["basis"]["catalogue"].update(generated_ranks=[1], explicit_labels=[{
        "center": "O", "chemical": ["H"] * 4, "radial": [0, 0, 1, 1],
        "angular": [1, 1, 1, 1], "tag_counts": [2]}])
    basis = build(config)
    first = basis.catalogue.counts()["by_component"]["main"]
    assert first["coefficient_materialization_performed"] is False
    basis.catalogue.plan().resolve_physical_image()
    preview = basis.catalogue.counts()["by_component"]["main"]
    assert preview["by_center"]["H"] == 2
    assert preview["by_center"]["O"] > 2
    labels = basis.catalogue.intermediates(center="O")["main"]["labels"]
    assert any((1, 1) in tuple(map(tuple, row["label"]["block_kappas"])) for row in labels)
    values, gradients = basis.create(geometry(), derivatives="summed")
    assert values.shape[1] == sum(preview["by_center"].values())
    assert np.isfinite(values).all() and np.isfinite(gradients).all()


@pytest.mark.parametrize("source_profile, rank", [("inclusive_moments", 2), ("distinct_occurrences", 4)])
def test_root_selected_tagged_native_support_and_reload(tmp_path, source_profile, rank):
    config = selected_config()
    config["basis"]["single_factors"]["radial"]["bonds"]["H-O"]["cutoff_A"] = 1.2
    config["basis"]["tensor_product"] = {"kind": "tagged", "source_profile": source_profile,
        "tag_counts_per_rank": {1: [0], 2: [2], 3: [2], 4: [2]}}
    config["basis"]["catalogue"].update(generated_ranks=[], explicit_labels=[{
        "center": "O", "chemical": ["H"]*rank, "radial": [0]*rank, "angular": [0]*rank,
        "tag_counts": [2]}])
    basis = build(config)
    assert len(basis.labels) == 1
    populated = Atoms("O"+"H"*rank,
        positions=[[0, 0, 0], [.6, .1, 0], [-.7, 0, .1], [.1, .8, .2], [-.2, -.7, .1]][:rank+1],
        cell=[8]*3, pbc=True)
    values, jacobian = basis.create(populated, derivatives="summed")
    assert values[0, 0] != 0
    populated.calc = SinglePointCalculator(populated, energy=float(values.sum()), forces=-jacobian[0])
    model = LinearModel(basis).fit([populated], config=config)
    restored = LinearModel.read(model.write(tmp_path / "tag_support.json"))
    for supported in (True, False):
        atoms = populated.copy()
        if not supported:
            atoms.positions[2] = [-1.3, 0, .1]  # Inside global cutoff, outside O-H cutoff.
        answers = []
        for backend in ("torch", "native_cpu"):
            atoms.calc = restored.ase_calculator(evaluator=backend)
            answer = (atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
            answers.append(answer)
            if supported:
                assert abs(answer[0]) > 1e-4
            else:
                for value in answer:
                    assert np.count_nonzero(value) == 0
        for actual, expected in zip(answers[1], answers[0]):
            np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize("reverse_species", [False, True])
def test_root_conversion_preserves_exact_tagged_support(tmp_path, reverse_species):
    config = selected_config()
    config["basis"]["tensor_product"] = {"kind": "tagged", "source_profile": "inclusive_moments",
        "tag_counts_per_rank": {1: [0], 2: [0, 2], 3: [2], 4: [2]}}
    config["basis"]["catalogue"].update(
        nmax_per_rank={1: 5, 2: 1, 3: 1, 4: 1}, generated_ranks=[1],
        explicit_labels=[
            {"center": "H", "chemical": ["H"]*2, "radial": [0]*2,
             "angular": [0]*2, "tag_counts": [0]},
            {"center": "O", "chemical": ["H"]*2, "radial": [0]*2,
             "angular": [0]*2, "tag_counts": [2]}])
    config["basis"]["single_factors"]["radial"]["bonds"]["H-O"]["cutoff_A"] = 1.2
    if reverse_species:
        config["basis"]["single_factors"]["species"] = ["O", "H"]
    basis = build(config)
    labels = basis.labels
    selected = [index for index, column in enumerate(basis._center_selection["columns"])
                if len(column["terms"]) > 1]
    assert len(selected) == 1
    index = selected[0]
    populated = Atoms("OHH", positions=[[0, 0, 0], [.6, .1, 0], [-.7, 0, .1]], cell=[8]*3, pbc=True)
    empty = populated.copy()
    empty.positions[2] = [-1.3, 0, .1]
    import importlib
    package = Basis.__module__.split(".")[0]
    fitting = importlib.import_module(package + ".linear_fitting")
    selection = importlib.import_module(package + ".basis_selection")
    tagged = importlib.import_module(package + (".atomistic" if package == "ye3t_methods" else "") + ".tagged_cauchy_image")
    for atoms in (empty, populated):
        values, jacobian = basis.create(atoms, derivatives="summed")
        rows = fitting._scalar_geometry_row(basis, atoms, True, True)
        np.testing.assert_allclose(rows["energy"], values.sum(axis=0), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(rows["forces"], -jacobian.reshape(len(labels), -1).T, rtol=1e-13, atol=1e-13)
        if atoms is empty:
            assert np.count_nonzero(values[:, index]) == 0
            assert np.count_nonzero(jacobian[index]) == 0
            for row in rows.values():
                assert np.count_nonzero(row[..., index]) == 0
        else:
            assert values[0, index] != 0
            for row, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
                strain = np.zeros((3, 3))
                strain[a, b] += .5
                strain[b, a] += .5
                plus, minus = atoms.copy(), atoms.copy()
                plus.set_cell(atoms.cell @ (np.eye(3) + 1e-6*strain), scale_atoms=True)
                minus.set_cell(atoms.cell @ (np.eye(3) - 1e-6*strain), scale_atoms=True)
                expected = (basis.create(plus).sum(0)-basis.create(minus).sum(0))/(2e-6*atoms.get_volume())
                np.testing.assert_allclose(rows["stress"][row], expected, rtol=2e-7, atol=1e-9)

    weights = np.zeros(len(labels))
    weights[index] = 1.3
    evaluator = basis._descriptor.metadata["tagged_cauchy_image_evaluator"]
    folded = selection.selected_runtime_weights(basis, weights)
    model = tagged.TaggedCauchyImageLinearModel(evaluator,
        {name: folded[i] for i, name in enumerate(basis.elements)}, dict.fromkeys(basis.elements, 0.0))
    model._set_support_groups(selection.selected_support_groups(basis, weights))
    tagged.export_tagged_cauchy_image_model(tmp_path / "mapped.json", model)
    restored = tagged.load_tagged_cauchy_image_model(tmp_path / "mapped.json")
    assert restored.support_groups
    for atoms in (empty, populated):
        values, jacobian = basis.create(atoms, derivatives="summed")
        for backend in ("reference", "native_polynomial", "native_cpu"):
            for policy in (("direct", "auto") if backend == "native_cpu" else ("direct",)):
                atoms.calc = restored.ase_calculator(backend=backend, execution_policy=policy)
                energy, forces, stress = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
                if atoms is empty:
                    assert energy == 0.0
                    assert np.count_nonzero(forces) == np.count_nonzero(stress) == 0
                else:
                    np.testing.assert_allclose(energy, values.sum(axis=0) @ weights, rtol=2e-10, atol=2e-10)
                    np.testing.assert_allclose(forces, -np.einsum("f,fad->ad", weights, jacobian), rtol=2e-10, atol=2e-10)
                    expected_stress = fitting._scalar_geometry_row(basis, atoms, False, True)["stress"] @ weights
                    np.testing.assert_allclose(stress, expected_stress, rtol=2e-10, atol=2e-10)

    # Two distinct periodic images of the same H atom supply two occurrences.
    periodic = Atoms("OH", positions=[[0, 0, 0], [.6, .1, 0]], cell=[1.8, 8, 8], pbc=True)
    periodic.positions[1, 0] = .8
    assert basis.create(periodic)[0, index] != 0
    for backend in ("reference", "native_cpu"):
        periodic.calc = restored.ase_calculator(backend=backend)
        np.testing.assert_allclose(periodic.get_potential_energy(), basis.create(periodic).sum(0) @ weights,
                                   rtol=2e-10, atol=2e-10)

    cache = importlib.import_module(package + (".atomistic" if package == "ye3t_methods" else "") + ".native_model_cache")
    restored.evaluator.native_cache_mode = "auto"
    first_text, _ = cache.prepared_tagged_model(restored)
    original = tagged._jsonable(restored.support_groups)
    changed = deepcopy(original)
    changed[0]["alternatives"][0][0] += 1
    restored._set_support_groups(changed)
    second_text, _ = cache.prepared_tagged_model(restored)
    assert first_text != second_text  # Same folded beta, different support.
    restored._set_support_groups(original)
    bad = deepcopy(original)
    bad[0]["alternatives"][0][0] = -1
    with pytest.raises(ValueError, match="nonnegative integer"):
        restored._set_support_groups(bad)

    # A zero all-supported coefficient can still be live when a group is absent.
    # Exercise both native execution policies so readout pruning cannot discard it.
    union_values = basis._runtime_basis.create(empty)
    live = int(np.argmax(np.abs(union_values[0])))
    assert abs(union_values[0, live]) > 1e-8
    requirements = [0] * len(evaluator.species_order)
    requirements[evaluator.species_order.index("H")] = 2
    center = evaluator.species_order.index("O")
    restored._set_support_groups([
        {"center_index": center, "alternatives": [[0] * len(requirements)],
         "terms": [[live, 1.0]]},
        {"center_index": center, "alternatives": [requirements],
         "terms": [[live, -1.0]]},
    ])
    assert all(np.count_nonzero(row) == 0 for row in restored.beta_by_species.values())
    for policy in ("direct", "auto"):
        empty.calc = restored.ase_calculator(backend="native_cpu", execution_policy=policy)
        np.testing.assert_allclose(empty.get_potential_energy(), union_values[0, live], rtol=2e-10, atol=2e-10)
        populated.calc = restored.ase_calculator(backend="native_cpu", execution_policy=policy)
        assert populated.get_potential_energy() == 0.0
    restored._set_support_groups(original)

    # Training normalization sees an exactly unobserved column and leaves its
    # fitted weight zero. A save/load retains the source mask and root labels.
    empty.calc = SinglePointCalculator(empty, energy=.3, forces=np.zeros((3, 3)))
    fitted = LinearModel(basis).fit([empty], config=config)
    loaded = LinearModel.read(fitted.write(tmp_path / "fit.json"))
    assert loaded._fitted.fit_metadata["selected_coefficients"][index] == 0.0
    np.testing.assert_array_equal(loaded.basis.create(empty)[:, index], np.zeros(3))
