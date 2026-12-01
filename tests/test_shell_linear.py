"""The canonical shell image through public scalar fitting and saved ASE models."""

from copy import deepcopy
import json
import hashlib

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ye3t import YE3TRepresentation, couplings
from ye3t_methods import Basis, LinearModel
from ye3t_methods.shell_linear import shell_geometry


def config(ranks=(1, 2, 3, 4), shells=3):
    return {
        "metadata": {"schema": "ye3t_config_v1", "name": "shell_linear_test"},
        "representation": {"group": "O3", "ranks": list(ranks), "factorization": "cauchy", "subspace": "full",
            "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
            "uncoupled_factor_inputs": {"eta_count_per_rank": {n: 1 for n in ranks}, "l_max_per_rank": {n: 1 for n in ranks}},
            "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}}},
        "basis": {"single_factors": {"species": ["Ni"], "chemical": {"kind": "explicit"},
            "radial": {"family": "shell_filtered_chebyshev_c2_v1", "cutoff_A": 3.6,
                "shells": {"kind": "softmax_gaussian", "centers": [0.3, 0.55, 0.8] if shells == 3 else [0.4, 0.8], "width": 0.2},
                "orthogonalization": {"scope": "joint_source", "factorization": "cholesky"}}},
            "tensor_product": {"kind": "shell_density"},
            "catalogue": {"ranks": list(ranks), "nmax_per_rank": {n: 1 for n in ranks},
                "lmax_per_rank": {n: 1 for n in ranks}, "max_source_blocks": 2}},
        "runtime": {"device": "cpu", "dtype": "float64", "evaluator": "auto", "neighbors": "ase"},
        "model": {"kind": "linear", "fit": {"solver": "ridge", "alpha": 1e-12,
            "weights": {"energy": 0.1, "forces": 1.0, "stress": 1.0}},
            "reference_energy": {"per_species_E0_eV": {"Ni": 0.0}, "fit_E0": True}},
        "targets": {"energy": "energy", "forces": "forces", "stress": "stress"},
        "validation": {"checks": ["force_fd", "round_trip"]}}


def basis_from(cfg):
    return Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])


def atoms_fixture():
    return Atoms("Ni4", positions=[[.2,.3,.4], [1.6,.5,.2], [.4,1.9,.7], [.6,.4,2.2]], cell=[4.1,4.3,4.5], pbc=True)


def test_shell_distinct_eta_and_retained_limits_reach_compiler():
    cfg = config(ranks=(2, 4))
    cfg["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: 1, 4: 1},
        "retained_max_per_rank": {2: 1, 4: 2},
        "l_max_per_rank": {2: 1, 4: 1},
    }
    cfg["basis"]["catalogue"]["nmax_per_rank"] = {2: 2, 4: 2}
    basis = basis_from(cfg)
    catalogue = basis.cauchy_compiler_request()["catalogue"]
    assert catalogue["eta_max_per_rank"] == {"2": 1, "4": 1}
    assert catalogue["retained_max_per_rank"] == {"2": 1, "4": 2}
    assert catalogue["nmax_per_rank"] == {"2": 2, "4": 2}
    assert couplings.count(basis.cauchy_compiler_request())["multiplet_count"] > 0


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)



@pytest.mark.parametrize("shells", [2, 3])
@pytest.mark.parametrize("rank", [2, 4])
def test_fixed_background_physical_binding_and_mixed_scalar_derivatives(shells, rank):
    from itertools import combinations
    cfg = config(ranks=(rank,), shells=shells)
    radial = cfg["basis"]["single_factors"]["radial"]
    radial["shells"]["kind"] = "gaussian"
    radial["include_background"] = True
    weights = [[int(role in active) for role in range(shells)] + [rank//2]
               for active in combinations(range(shells), rank//2)]
    cfg["basis"]["catalogue"].update(
        max_source_blocks=1,
        source_contents_by_rank={rank: [{"block_sizes": [rank], "channels": [
            {"neighbor_species": "Ni", "radial_channel": 0, "l": 1}]}]},
        shell_occupancies_by_rank={rank: weights})
    basis = basis_from(cfg)
    report = couplings.count(basis.cauchy_compiler_request())
    assert report["multiplet_count"] == report["physical_image_rank"] > 0
    atoms = atoms_fixture()
    rows = shell_geometry(basis, atoms, True, True)
    label = basis.labels[0].as_dict()["compiler_label"]
    assert tuple(label["shell_partition"]) == (shells,)
    assert tuple(label["fixed_role_indices"]) == (shells,)
    assert label["role_dimension"] == shells+1
    if rank == 4:
        assert any(tuple(row.as_dict()["compiler_label"]["block_kappas"][0]) != (4,) for row in basis.labels)
    assert np.linalg.norm(rows["values"]) > 0
    step = 1e-5
    plus, minus = atoms.copy(), atoms.copy()
    plus.positions[1, 2] += step
    minus.positions[1, 2] -= step
    finite = -(shell_geometry(basis, plus)["energy"] -
               shell_geometry(basis, minus)["energy"])/(2*step)
    np.testing.assert_allclose(rows["forces"][5], finite, rtol=3e-6, atol=2e-9)
    moved = atoms.copy()
    rotation = np.linalg.qr(np.random.default_rng(72).normal(size=(3,3)))[0]
    moved.positions = atoms.positions@rotation
    moved.set_cell(atoms.cell.array@rotation)
    np.testing.assert_allclose(basis.create(moved), rows["values"], rtol=3e-10, atol=1e-12)
    moved.positions *= -1
    moved.set_cell(-moved.cell.array)
    np.testing.assert_allclose(basis.create(moved), rows["values"], rtol=3e-10, atol=1e-12)
    order = [2,0,3,1]
    np.testing.assert_allclose(basis.create(atoms[order]), rows["values"][order], rtol=3e-10, atol=1e-12)


def test_explicit_shell_contents_through_basis_and_position_derivatives():
    cfg = config(ranks=(4,), shells=2)
    cfg["basis"]["catalogue"].update(
        source_contents_by_rank={4: [{"block_sizes": [2, 2], "channels": [
            {"neighbor_species": "Ni", "radial_channel": 0, "l": 0},
            {"neighbor_species": "Ni", "radial_channel": 0, "l": 1}]}]},
        shell_occupancies_by_rank={4: [[2, 2]]})
    basis = basis_from(cfg)
    report = couplings.count(basis.cauchy_compiler_request())
    assert report["multiplet_count"] == report["physical_image_rank"] > 0
    for record in report["selected_records"]:
        coupling = record["request"]["coupling_request"]
        assert tuple(coupling["block_sizes"]) == (2, 2)
        assert sorted(channel["l"] for channel in coupling["channels"]) == [0, 1]
    atoms = atoms_fixture()
    rows = shell_geometry(basis, atoms, True, False)
    assert rows["values"].shape == (len(atoms), report["multiplet_count"])
    step = 1e-5
    plus, minus = atoms.copy(), atoms.copy()
    plus.positions[1, 2] += step
    minus.positions[1, 2] -= step
    finite = -(shell_geometry(basis, plus)["energy"] -
               shell_geometry(basis, minus)["energy"]) / (2*step)
    np.testing.assert_allclose(rows["forces"][5], finite, rtol=2e-6, atol=2e-9)


def test_planning_is_coefficient_free_and_retains_paired_types(monkeypatch):
    cfg = config()
    with monkeypatch.context() as patch:
        patch.setenv("YE3T_CACHE_MODE", "off")
        patch.setattr(couplings, "compile", lambda *a, **k: pytest.fail("count compiled coefficients"))
        patch.setattr(couplings, "count", lambda *a, **k: pytest.fail("screening allocated coordinates"))
        basis = basis_from(cfg)
        preview = basis.catalogue.counts()
        assert preview["label_allocations"] == 0
        assert not preview["source_image_resolution_performed"]
        assert preview["status"] == "exact"
        assert preview["source_domain"] == "arbitrary_finite_coordination_on_the_open_radial_angular_domain"
        source_plan = basis.cauchy_compiler_request()["catalogue"]["source_family_plan"]
        assert preview["source_independence_evidence"] == source_plan["plan_hash"]
    count = couplings.count(basis.cauchy_compiler_request())
    assert count["physical_image_rank"] == count["multiplet_count"] > 4
    assert preview["physical_multiplet_count"] == count["physical_image_rank"]
    values = basis.create(atoms_fixture())
    assert values.shape == (4, count["multiplet_count"])
    assert any(any(tuple(k) != (sum(k),) for k in row.as_dict()["compiler_label"]["block_kappas"]) for row in basis.labels)


def test_shell_construction_backend_policy_is_deferred_to_build(monkeypatch):
    from ye3t_methods import shell_linear
    from ye3t_methods.config import resolve_basis_config

    cfg = config(ranks=(2,), shells=2)
    cfg["runtime"].update(construction={"backend": "cpp"},
                          resource_limits={"maximum_fixed_contents": 1})
    probes = []

    def resolve_backend(requested, *, family):
        probes.append((requested, family))
        raise RuntimeError("unavailable test constructor")

    monkeypatch.setattr(shell_linear, "resolve_construction_backend", resolve_backend)
    rep = YE3TRepresentation.from_config(cfg["representation"])
    resolution = resolve_basis_config(cfg["basis"], rep, cfg["runtime"])
    basis = basis_from(cfg)
    assert basis.resolution.sha256 == resolution.sha256
    screening = basis.catalogue.counts()
    expected = basis.catalogue.plan().preflight_counts(limits={"maximum_fixed_contents": 1})
    for key in ("status", "count", "upper_bound", "reason"):
        assert screening[key] == expected[key]
    assert probes == []
    with pytest.raises(RuntimeError, match="unavailable test constructor"):
        basis.create(atoms_fixture())
    assert probes == [("cpp", "shell")]


def test_auto_shell_evaluation_without_native_matches_torch_and_keeps_native_strict(monkeypatch):
    from ye3t.runtime import execution_plan

    calls = []

    def unavailable():
        calls.append(True)
        return None

    def forbidden_native():
        raise RuntimeError("native evaluator unavailable in this fixture")

    monkeypatch.setattr(execution_plan, "_prebuilt_extension", unavailable)
    monkeypatch.setattr(execution_plan, "_load_extension", forbidden_native)
    cfg = config()
    cfg["runtime"]["construction"] = {"backend": "python"}
    automatic = basis_from(cfg)
    counts = automatic.catalogue.counts()
    assert not calls and counts["label_allocations"] == 0
    actual = automatic.create(atoms_fixture())
    actual_rows = shell_geometry(automatic, atoms_fixture(), derivatives=True, stress=True)
    assert automatic.backend == "torch" and calls == [True]
    cfg["runtime"]["evaluator"] = "torch"
    reference = basis_from(cfg)
    np.testing.assert_array_equal(actual, reference.create(atoms_fixture()))
    expected_rows = shell_geometry(reference, atoms_fixture(), derivatives=True, stress=True)
    for key in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(actual_rows[key], expected_rows[key])
    cfg["runtime"]["evaluator"] = "native"
    with pytest.raises(RuntimeError, match="native evaluator unavailable"):
        basis_from(cfg).create(atoms_fixture())


def test_shell_linear_fit_reload_forces_stress_and_ase(tmp_path, monkeypatch):
    cfg = config()
    cfg["runtime"]["compiled_cache_dir"] = str(tmp_path / "cache")
    cfg["runtime"]["cache"] = {"directory": str(tmp_path / "rows"), "mode": "auto"}
    basis = basis_from(cfg)
    rng = np.random.default_rng(17)
    beta = rng.normal(size=len(basis.labels)) * 0.03
    frames = []
    for index in range(12):
        atoms = atoms_fixture()
        atoms.positions += rng.normal(scale=.1, size=(4,3))
        atoms.set_cell(atoms.cell * (0.95 + .01*index), scale_atoms=True)
        rows = shell_geometry(basis, atoms, True, True)
        atoms.calc = SinglePointCalculator(atoms, energy=float(rows["energy"]@beta)-1.3*len(atoms),
            forces=(rows["forces"]@beta).reshape(-1,3), stress=rows["stress"]@beta)
        frames.append(atoms)
    model = LinearModel(basis).fit(frames, config=cfg)
    assert model._fitted["fit_metadata"]["geometry_cache"] == {"hits": 0, "computed": len(frames)}
    def inference_only(*args, **kwargs):
        if kwargs.get("coefficients") is None:
            pytest.fail("Cached shell refit recomputed design rows")
        return shell_geometry(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr("ye3t_methods.shell_linear.shell_geometry", inference_only)
        replay = LinearModel(basis).fit(frames, config=cfg)
    np.testing.assert_array_equal(replay._fitted["beta"], model._fitted["beta"])
    assert replay._fitted["fit_metadata"]["geometry_cache"] == {"hits": len(frames), "computed": 0}
    check = frames[-1].copy()
    check.calc = model.ase_calculator()
    np.testing.assert_allclose(check.get_forces(), frames[-1].get_forces(), atol=2e-7)
    np.testing.assert_allclose(check.get_stress(), frames[-1].get_stress(), atol=2e-8)
    np.testing.assert_allclose(check.get_potential_energy(), frames[-1].get_potential_energy(), atol=2e-7)
    path = model.write(tmp_path / "model.ye3t.json")
    assert str(tmp_path) not in json.loads(path.read_text())["construction"]["runtime"].values()
    assert str(tmp_path) not in json.dumps(json.loads(path.read_text())["construction"]["runtime"])
    moved = tmp_path / "relocated" / path.name
    moved.parent.mkdir()
    path.rename(moved)
    restored = LinearModel.read(moved)
    native = json.loads(restored.export_lammps(tmp_path / "native.json").read_text())
    assert native["source_kind"] == "shell_density"
    assert native["coordinate_ids"] == [label.identity for label in restored.labels]
    np.testing.assert_array_equal(native["beta"][0], restored._fitted["beta"])
    copy = check.copy()
    copy.calc = restored.ase_calculator()
    np.testing.assert_allclose(copy.get_forces(), check.get_forces(), atol=1e-12)
    np.testing.assert_allclose(copy.get_stress(), check.get_stress(), atol=1e-12)
    from ase.md.verlet import VelocityVerlet
    from ase import units
    VelocityVerlet(copy, timestep=.1*units.fs).run(3)
    assert np.isfinite(copy.get_potential_energy())
    changed = json.loads(moved.read_text())
    changed["beta"][0] += 1
    moved.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="hash"):
        LinearModel.read(moved)
    changed = json.loads(moved.read_text())
    changed["compiled_catalogue"]["self_hash"] = "0" * 64
    body = {k: v for k, v in changed.items() if k != "self_hash"}
    changed["self_hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    moved.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="canonical construction"):
        LinearModel.read(moved)


def test_streamed_shell_model_json_releases_each_source():
    import weakref
    from collections.abc import Sequence
    from ye3t_methods.shell_linear import _bytes, _json_chunks, _model_hash, _catalogue_content_hash

    class Payload(dict):
        pass

    class Sources(Sequence):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            if index >= len(self):
                raise IndexError(index)
            assert all(reference() is None for reference in references)
            payload = Payload(index=index, values=[index, index + 1])
            payload["self_hash"] = _model_hash(payload)
            references.append(weakref.ref(payload))
            return payload

    references = []
    streamed = {"sources": Sources(), "name": "portable"}
    eager = {"sources": [{"index": i, "values": [i, i + 1]} for i in range(3)],
             "name": "portable"}
    for source in eager["sources"]:
        source["self_hash"] = _model_hash(source)
    assert b"".join(_json_chunks(streamed)) == _bytes(eager)
    assert all(reference() is None for reference in references)
    assert _model_hash(streamed) == hashlib.sha256(_bytes(eager)).hexdigest()
    assert all(reference() is None for reference in references)
    streamed["self_hash"] = _model_hash(streamed)
    eager["self_hash"] = _model_hash(eager)
    assert _catalogue_content_hash(streamed) == _catalogue_content_hash(eager)
    assert all(reference() is None for reference in references)


def test_streamed_shell_model_json_preserves_existing_format(tmp_path, monkeypatch):
    from ye3t_methods.shell_linear import _bytes, _json_chunks, _model_hash, materialize_shell_basis
    from ye3t.couplings.tagged_cauchy_carriers import _CachedSourceSequence
    monkeypatch.setenv("YE3T_CACHE_MODE", "auto")
    cfg = config(ranks=(2, 3, 4), shells=2)
    cfg["runtime"]["compiled_cache_dir"] = str(tmp_path / "sources")
    basis = basis_from(cfg)
    assert len(basis.labels) == couplings.count(basis.cauchy_compiler_request())["multiplet_count"]
    assert basis._shell_compiled is None
    materialize_shell_basis(basis, catalogue=True)
    streamed = basis._shell_compiled
    assert isinstance(streamed["sources"], _CachedSourceSequence)
    eager = {**streamed, "sources": list(streamed["sources"])}
    assert b"".join(_json_chunks(streamed)) == _bytes(eager)
    assert _model_hash(streamed) == hashlib.sha256(_bytes(eager)).hexdigest()
    metadata = {"ranks": {1: "first", 8: "eighth"}, "name": "shell \u03bb", "finite": 0.125}
    assert b"".join(_json_chunks(metadata)) == _bytes(metadata)
    vectors = {"indices": list(range(9000)), "coefficients": [i/7 for i in range(9000)]}
    chunks = list(_json_chunks(vectors))
    assert b"".join(chunks) == _bytes(vectors)
    assert max(map(len, chunks)) < 100000
    with pytest.raises(ValueError):
        _model_hash({"invalid": float("nan")})


def test_shell_runtime_reuses_compiler_graph_before_exact_export(tmp_path, monkeypatch):
    from ye3t.couplings import tagged_cauchy_carriers as core
    from ye3t_methods.shell_linear import materialize_shell_basis

    monkeypatch.setenv("YE3T_CACHE_MODE", "auto")
    monkeypatch.setenv("YE3T_CACHE_VERIFY", "hash")
    cfg = config(ranks=(2, 3, 4), shells=3)
    cfg["runtime"]["compiled_cache_dir"] = str(tmp_path/"sources")
    basis = basis_from(cfg)
    atoms = atoms_fixture()
    expected = shell_geometry(basis, atoms, True, True)
    labels = [label.identity for label in basis.labels]
    assert basis._shell_compiled is None
    with monkeypatch.context() as warm:
        warm.setattr(core, "_compile_catalogue",
                     lambda *a, **k: pytest.fail("warm runtime rebuilt exact sources"))
        restored = basis_from(cfg)
        actual = shell_geometry(restored, atoms, True, True)
        assert restored._shell_compiler_hash == basis._shell_compiler_hash
        assert [label.identity for label in restored.labels] == labels
        for name in ("values", "energy", "forces", "stress"):
            np.testing.assert_array_equal(actual[name], expected[name])
        moved = atoms.copy()
        moved.positions[1, 0] += .05
        np.testing.assert_array_equal(restored.create(moved), basis.create(moved))
        assert not np.array_equal(restored.create(moved), expected["values"])
    materialize_shell_basis(restored, catalogue=True)
    assert json.loads(json.dumps(restored._shell_compiled["request"])) == json.loads(json.dumps(basis._resolved["request"]))
    # Changed source bytes invalidate the graph before a new runtime is built.
    path, _ = restored._shell_compiled["sources"].entries[0]
    payload = json.loads(path.read_text())
    payload["self_hash"] = "0"*64
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        materialize_shell_basis(basis_from(cfg), catalogue=True)


def legacy_model_payload(model, path):
    from ye3t_methods.shell_linear import materialize_shell_basis, _json_chunks, _model_hash
    payload = json.loads(path.read_text())
    materialize_shell_basis(model.basis, catalogue=True)
    payload["compiled_catalogue"] = json.loads(b"".join(_json_chunks(model.basis._shell_compiled)))
    payload["schema"] = "ye3t_methods_shell_linear_v1"
    payload["compiler_sha256"] = payload["compiled_catalogue"]["self_hash"]
    payload["self_hash"] = _model_hash({key: value for key, value in payload.items() if key != "self_hash"})
    return payload


def test_shell_reader_releases_saved_maps_before_canonical_reconstruction(tmp_path, monkeypatch):
    import weakref
    from ye3t_methods import shell_linear

    class Catalogue(dict):
        pass

    cfg = config(ranks=(2, 3, 4), shells=2)
    model = LinearModel(basis_from(cfg), reference_energies={"Ni": -.5})
    model._fitted = {"beta": np.linspace(-.01, .01, len(model.labels)), "fit_metadata": {}}
    path = model.write(tmp_path/"memory.ye3t.json")
    payload = legacy_model_payload(model, path)
    payload["compiled_catalogue"] = Catalogue(payload["compiled_catalogue"])
    reference = weakref.ref(payload["compiled_catalogue"])
    original = shell_linear.materialize_shell_basis
    calls = []

    def checked(basis, **kwargs):
        assert reference() is None
        calls.append(kwargs.get("catalogue", False))
        return original(basis, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shell_linear, "materialize_shell_basis", checked)
        restored = shell_linear.read_shell_model(payload)
    assert True in calls
    assert reference() is None
    atoms = atoms_fixture()
    atoms.calc = model.ase_calculator()
    expected_energy, expected_forces = atoms.get_potential_energy(), atoms.get_forces()
    copied = atoms.copy()
    copied.calc = restored.ase_calculator()
    np.testing.assert_array_equal(copied.get_forces(), expected_forces)
    assert copied.get_potential_energy() == expected_energy


def test_shell_model_without_original_cache_and_reference_storage(tmp_path, monkeypatch):
    from ye3t_methods.shell_linear import _model_hash
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path/"original_cache"))
    monkeypatch.setenv("YE3T_CACHE_MODE", "auto")
    cfg = config(ranks=(2, 3, 4), shells=2)
    model = LinearModel(basis_from(cfg), reference_energies={"Ni": -1.})
    model._fitted = {"beta": np.linspace(-.01, .01, len(model.labels)),
                     "fit_metadata": {"target": "manufactured_portability"}}
    path = model.write(tmp_path/"portable.ye3t.json")
    atoms = atoms_fixture()
    atoms.calc = model.ase_calculator()
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    payload = legacy_model_payload(model, path)

    def rehash():
        catalogue = payload["compiled_catalogue"]
        for source in catalogue["sources"]:
            source["self_hash"] = _model_hash({key: value for key, value in source.items() if key != "self_hash"})
        catalogue["self_hash"] = _model_hash({key: value for key, value in catalogue.items() if key != "self_hash"})
        payload["compiler_sha256"] = catalogue["self_hash"]
        payload["self_hash"] = _model_hash({key: value for key, value in payload.items() if key != "self_hash"})
        path.write_text(json.dumps(payload))

    # A different upstream reference-table representation changes provenance
    # hashes while preserving every exact physical coefficient and label.
    payload["compiled_catalogue"]["sources"][0]["coupling_hash"] = "f"*64
    rehash()
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path/"empty_cache"))
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    restored = LinearModel.read(path)
    copied = atoms.copy()
    copied.calc = restored.ase_calculator()
    np.testing.assert_allclose(copied.get_potential_energy(), energy, atol=1e-12, rtol=0)
    np.testing.assert_allclose(copied.get_forces(), forces, atol=1e-12, rtol=0)
    assert not (tmp_path/"empty_cache").exists()
    source = payload["compiled_catalogue"]["sources"][0]
    terms = (source["factorized_schedule"]["output_map"] if "factorized_schedule" in source
             else source["descriptors"][0]["real_terms_by_component"][0]["terms"])
    assert terms
    terms.pop()
    rehash()
    with pytest.raises(ValueError, match="canonical construction"):
        LinearModel.read(path)


def test_shell_linear_rows_symmetry_and_finite_differences(monkeypatch):
    basis = basis_from(config())
    atoms = atoms_fixture()
    reference = shell_geometry(basis, atoms, True, True)
    angle = .41
    rotation = np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
    moved = atoms.copy()
    moved.positions = atoms.positions @ rotation.T
    moved.set_cell(atoms.cell.array @ rotation.T)
    np.testing.assert_allclose(basis.create(moved), reference["values"], rtol=3e-10, atol=1e-12)
    moved.positions *= -1
    moved.set_cell(-moved.cell.array)
    np.testing.assert_allclose(basis.create(moved), reference["values"], rtol=3e-10, atol=1e-12)
    order = [2,0,3,1]
    np.testing.assert_allclose(basis.create(atoms[order]), reference["values"][order], atol=1e-12)
    h = 2e-5
    plus, minus = atoms.copy(), atoms.copy()
    plus.positions[0,1] += h
    minus.positions[0,1] -= h
    fd = -(shell_geometry(basis, plus)["energy"] - shell_geometry(basis, minus)["energy"]) / (2*h)
    np.testing.assert_allclose(reference["forces"][1], fd, rtol=2e-6, atol=2e-8)
    for axis in range(6):
        strain = np.zeros((3,3))
        i,j = ((0,0),(1,1),(2,2),(1,2),(0,2),(0,1))[axis]
        strain[i,j] = 1 if i==j else .5
        strain[j,i] = strain[i,j]
        plus, minus = atoms.copy(), atoms.copy()
        plus.set_cell(atoms.cell.array @ (np.eye(3)+h*strain), scale_atoms=True)
        minus.set_cell(atoms.cell.array @ (np.eye(3)-h*strain), scale_atoms=True)
        fd = (shell_geometry(basis, plus)["energy"]-shell_geometry(basis, minus)["energy"])/(2*h*atoms.get_volume())
        np.testing.assert_allclose(reference["stress"][axis], fd, rtol=3e-6, atol=2e-8)
    source = basis._descriptor
    original = source.geometry_values
    def permuted(*args):
        edge, density = original(*args)
        offsets, columns = 0, {}
        for channel in source.channels:
            columns[channel["radial_channel"], channel["l"]] = list(range(offsets, offsets+2*channel["l"]+1))
            offsets += 2*channel["l"]+1
        indices = []
        for channel in source.channels:
            indices.extend(columns[(channel["radial_channel"]+1)%3, channel["l"]])
        return edge[:,indices], density[:,indices]
    monkeypatch.setattr(source, "geometry_values", permuted)
    actual = shell_geometry(basis, atoms, True, True)
    for key in reference:
        np.testing.assert_allclose(actual[key], reference[key], rtol=3e-10, atol=1e-12)


def test_invalid_shell_energy_sectors_fail_before_compile():
    cfg = config()
    cfg["representation"]["source_sectors"] = {"young_lambda":"all", "L":[0], "parity":"even"}
    with pytest.raises(ValueError, match="shell-symmetric"):
        basis_from(cfg)


def test_shell_catalogue_cannot_exceed_representation_inputs():
    cfg = config()
    cfg["basis"]["catalogue"]["lmax_per_rank"][2] = 2
    with pytest.raises(ValueError, match="input capacity"):
        basis_from(cfg)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_shell_rows_match_tensor_reference(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires optional CUDA hardware")
    cfg = config()
    reference_cfg = deepcopy(cfg)
    reference_cfg["runtime"]["evaluator"] = "torch"
    reference = shell_geometry(basis_from(reference_cfg), atoms_fixture(), True, True)
    cfg["runtime"]["device"] = device
    basis = basis_from(cfg)
    actual = shell_geometry(basis, atoms_fixture(), True, True)
    for key in reference:
        np.testing.assert_allclose(actual[key], reference[key], rtol=3e-10, atol=1e-12)
    assert basis._descriptor.programs["0"].last_execution == "shared_young_cg_native"


def test_cuda_saved_shell_model_reloads_on_cpu(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires optional CUDA hardware for the saved-device fixture")
    cfg = config()
    cfg["runtime"]["device"] = "cuda"
    model = LinearModel(basis_from(cfg), reference_energies={"Ni":-1.})
    model._fitted = {"beta":np.linspace(-.01,.01,len(model.labels)), "fit_metadata":{"target":"manufactured"}}
    path = model.write(tmp_path/'cuda.ye3t.json')
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("reload required CUDA initialization"))
        restored = LinearModel.read(path)
        cpu = atoms_fixture()
        cpu.calc = restored.ase_calculator()
        force = cpu.get_forces()
    assert restored.basis.resolution.to_dict()["runtime"]["device"] == "cpu"
    gpu = atoms_fixture()
    gpu.calc = restored.ase_calculator(device="cuda")
    np.testing.assert_allclose(gpu.get_forces(), force, rtol=3e-10, atol=1e-12)
    reference = atoms_fixture()
    reference.calc = restored.ase_calculator(evaluator="torch")
    np.testing.assert_allclose(reference.get_forces(), force, rtol=3e-10, atol=1e-12)


@pytest.mark.parametrize("shells", [2, 3])
def test_native_full_jacobian_uses_analytic_rows_and_matches_torch(monkeypatch, shells):
    import ye3t_methods.linear as linear_module
    cfg = config(ranks=(2, 4), shells=shells)
    cfg["basis"]["single_factors"]["species"] = ["Ni", "Fe"]
    cfg["basis"]["catalogue"]["source_contents_by_rank"] = {
        rank: [{"block_sizes": [rank], "channels": [
            {"neighbor_species": "Ni", "radial_channel": 0, "l": 1}]}]
        for rank in (2, 4)}
    cfg["runtime"]["evaluator"] = "torch"
    reference = basis_from(cfg)
    cfg["runtime"]["evaluator"] = "native"
    native = basis_from(cfg)
    atoms = atoms_fixture()
    atoms.set_chemical_symbols(["Ni", "Fe", "Ni", "Fe"])
    isolated = Atoms("NiFe", positions=[[0, 0, 0], [8, 0, 0]], cell=[20, 20, 20])
    for frame in (atoms, isolated):
        expected = reference.create(frame, derivatives=True)
        def forbidden(*args, **kwargs):
            raise AssertionError("Native CPU full Jacobians must use analytical adjoints")
        with monkeypatch.context() as patch:
            patch.setattr(linear_module, "_edge_output_derivatives", forbidden)
            actual = native.create(frame, derivatives=True)
        for measured, target in zip(actual, expected):
            np.testing.assert_allclose(measured, target, rtol=1e-10, atol=1e-12)
        assert any(any(tuple(k) != (sum(k),) for k in label.as_dict()["compiler_label"]["block_kappas"])
                   for label in native.labels)


def test_species_offsets_and_absent_neighbors():
    cfg = config(ranks=(1, 2), shells=2)
    cfg["basis"]["single_factors"]["species"] = ["Ni", "Cu"]
    basis = basis_from(cfg)
    atoms = Atoms("NiCu", positions=[[0,0,0], [8,0,0]], cell=[20,20,20])
    rows = shell_geometry(basis, atoms, True, True)
    for value in rows.values():
        np.testing.assert_array_equal(value, np.zeros_like(value))
    atoms.positions[1,0] = 2.1
    rows = shell_geometry(basis, atoms, True, True)
    assert np.linalg.norm(rows["forces"]) > 0
    assert len(rows["energy"]) == 2*len(basis.labels)
    np.testing.assert_allclose(rows["forces"].reshape(2,3,-1).sum(0), 0, atol=1e-14)
@pytest.mark.parametrize("backend", ["torch", "native"])
@pytest.mark.parametrize("background", [False, True])
def test_public_shell_full_and_summed_jacobians(backend, background):
    cfg = config(ranks=(4,), shells=2)
    cfg["runtime"]["evaluator"] = backend
    cfg["basis"]["single_factors"]["species"] = ["Ni", "Fe"]
    cfg["basis"]["catalogue"].update(
        source_contents_by_rank={4: [{"block_sizes": [4], "channels": [
            {"neighbor_species": "Ni", "radial_channel": 0, "l": 1}]}]},
        shell_occupancies_by_rank={4: [[1, 1, 2]] if background else [[2, 2]]})
    if background:
        radial = cfg["basis"]["single_factors"]["radial"]
        radial["shells"]["kind"] = "gaussian"
        radial["include_background"] = True
    basis = basis_from(cfg)
    atoms = atoms_fixture()
    atoms.set_chemical_symbols(["Ni", "Fe", "Ni", "Fe"])
    values, full = basis.create(atoms, derivatives=True)
    with torch.no_grad():
        _, no_grad_full = basis.create(atoms, derivatives=True)
    np.testing.assert_allclose(no_grad_full, full, rtol=1e-12, atol=1e-14)
    with torch.inference_mode():
        inference_values, inference_full = basis.create(atoms, derivatives=True)
    np.testing.assert_allclose(inference_values, values, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(inference_full, full, rtol=1e-12, atol=1e-14)
    cold_basis = basis_from(cfg)
    with torch.inference_mode():
        cold_basis.create(atoms)
        cold_values, cold_full = cold_basis.create(atoms, derivatives=True)
    np.testing.assert_allclose(cold_values, values, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(cold_full, full, rtol=1e-12, atol=1e-14)
    model = LinearModel(cold_basis)
    model._fitted = {"beta": np.linspace(-.2, .3, len(basis.elements)*len(basis.labels))}
    reference = None
    for context in (torch.enable_grad, torch.no_grad, torch.inference_mode):
        probe = atoms.copy()
        probe.calc = model.ase_calculator()
        with context():
            actual = (probe.get_potential_energy(), probe.get_forces(), probe.get_stress())
        if reference is None:
            reference = actual
        else:
            for measured, expected in zip(actual, reference):
                np.testing.assert_allclose(measured, expected, rtol=1e-12, atol=1e-14)
    assert full.shape == (4, len(basis.labels), 4, 3)
    assert any(any(tuple(k) != (sum(k),) for k in label.as_dict()["compiler_label"]["block_kappas"])
               for label in basis.labels)
    np.testing.assert_allclose(values, basis.create(atoms), rtol=1e-12, atol=1e-14)
    summed_values, summed = basis.create(atoms, derivatives="summed")
    np.testing.assert_allclose(values, summed_values, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(full.sum(0), summed, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(full.sum(2), 0, atol=1e-12)
    rows = shell_geometry(basis, atoms, derivatives=True)["forces"]
    width = len(basis.labels)
    species_sum = sum(rows[:, s*width:(s+1)*width] for s in range(len(basis.elements)))
    np.testing.assert_allclose(-summed.reshape(width, -1).T, species_sum, rtol=1e-10, atol=1e-12)
    step = 1e-5
    for atom, axis in ((0, 0), (1, 2)):
        plus, minus = atoms.copy(), atoms.copy()
        plus.positions[atom, axis] += step
        minus.positions[atom, axis] -= step
        finite = (basis.create(plus)-basis.create(minus))/(2*step)
        scales = np.maximum(np.maximum(np.max(np.abs(values),axis=0)/basis.cutoff,
                                       np.max(np.abs(full[:,:,atom,axis]),axis=0)),1e-250)
        assert np.max(np.abs(finite-full[:,:,atom,axis])/scales) < 2e-5
    order = [2,0,3,1]
    permuted_values, permuted = basis.create(atoms[order], derivatives="full")
    np.testing.assert_allclose(permuted_values, values[order], rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(permuted, full[order][:,:,order], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("evaluator", ["auto", "torch", "native"])
def test_compact_execution_reload_never_compiles_coefficients(tmp_path, monkeypatch, evaluator):
    cfg = config(ranks=(2, 3, 4), shells=2)
    basis = basis_from(cfg)
    model = LinearModel(basis, reference_energies={"Ni": 0.0})
    model._fitted = {"beta": np.linspace(-.1, .1, len(basis.labels)), "fit_metadata": {"test": True}}
    atoms = atoms_fixture()
    atoms.calc = model.ase_calculator()
    expected = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress()
    path = model.write(tmp_path / "compact.ye3t.json")
    payload = json.loads(path.read_text())
    assert payload["schema"] == "ye3t_methods_shell_linear_v2"
    assert "sources" not in payload["compiled_catalogue"]
    assert basis._shell_compiled is None
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    monkeypatch.setattr(couplings, "compile", lambda *a, **k: pytest.fail("deployment compiled coefficients"))
    restored = LinearModel.read(path)
    moved = atoms.copy()
    moved.calc = restored.ase_calculator(evaluator=evaluator)
    np.testing.assert_allclose(moved.get_potential_energy(), expected[0], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(moved.get_forces(), expected[1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(moved.get_stress(), expected[2], rtol=1e-12, atol=1e-12)


def test_historical_copy_convention_reloads_without_reinterpreting_weights(tmp_path, monkeypatch):
    original = couplings.tagged_cauchy_carriers_request
    def historical(*args, **kwargs):
        if kwargs.get("catalogue") is not None:
            catalogue = dict(kwargs["catalogue"])
            catalogue["selection_policy"] = "balanced_content_tag_angular_sector_independent_coordinates_v2"
            catalogue.pop("angular_basis_backend", None)
            kwargs["catalogue"] = catalogue
        return original(*args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(couplings, "tagged_cauchy_carriers_request", historical)
        model = LinearModel(basis_from(config(ranks=(1,2,3,4), shells=2)), reference_energies={"Ni": -1.})
        model._fitted = {"beta": np.linspace(-.01,.01,len(model.labels)), "fit_metadata": {}}
        path = model.write(tmp_path/"historical.ye3t.json")
        atoms = atoms_fixture()
        atoms.calc = model.ase_calculator()
        expected = atoms.get_potential_energy(), atoms.get_forces()
    from ye3t.couplings import lifted_cauchy_scalar
    def forbidden(*args, **kwargs):
        pytest.fail("Historical saved-map reload rebuilt coefficients")
    monkeypatch.setattr(lifted_cauchy_scalar, "_build_block_template", forbidden)
    loaded = LinearModel.read(path)
    assert [label.identity for label in loaded.labels] == [label.identity for label in model.labels]
    for evaluator in ("native", "torch"):
        test = atoms.copy()
        test.calc = loaded.ase_calculator(evaluator=evaluator)
        np.testing.assert_allclose(test.get_potential_energy(), expected[0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(test.get_forces(), expected[1], atol=1e-12, rtol=0)
