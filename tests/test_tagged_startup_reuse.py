"""Loading keeps integrity checks and creates only the selected evaluator data."""
import os
import json
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_tagged_cauchy_general_workflow import general_descriptor
from test_tagged_cauchy_image_runtime import compiled_tagged_image
from ye3t_methods.atomistic.tagged_cauchy_image import (
    TaggedCauchyImageEvaluator, TaggedCauchyImageLinearModel, _validate_real_program,
)


def test_polynomial_tables_are_lazy_and_reused(general_descriptor):
    from ye3t.runtime.execution_plan import native_execution_plan_capabilities
    if not native_execution_plan_capabilities()["cpu"]:
        pytest.skip("requires optional native polynomial kernel")
    original = general_descriptor.metadata["tagged_cauchy_image_evaluator"]
    native = TaggedCauchyImageEvaluator(original.compiled, original.source_plan,
        original.program, backend="native", compiler_validation="integrity")
    reference = TaggedCauchyImageEvaluator(original.compiled, original.source_plan,
        original.program, backend="reference", compiler_validation="integrity")
    assert native._forward_table is None and native._derivative_table is None
    positions = torch.tensor([[0., 0., 0.], [1., .2, .1], [.3, 1.1, -.2]], dtype=torch.float64)
    types = [native.type_map[x] for x in ("H", "O", "H")]
    value_only = native.materialize(positions, types, derivatives=False)[2]
    assert native._forward_table is not None and native._derivative_table is None
    forward = native._forward_table
    actual = native.materialize(positions, types)
    expected = reference.materialize(positions, types)
    torch.testing.assert_close(value_only, actual[2], rtol=0, atol=0)
    torch.testing.assert_close(actual[2], expected[2], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual[3], expected[3], rtol=1e-12, atol=1e-12)
    reverse = native._derivative_table
    native.materialize(positions + torch.tensor([.02, .01, -.03]), types)
    assert native._forward_table is forward and native._derivative_table is reverse


def test_integrity_and_explicit_adjoint_diagnostics_remain_distinct(general_descriptor, monkeypatch):
    import ye3t_methods.atomistic.tagged_cauchy_image as runtime
    original = general_descriptor.metadata["tagged_cauchy_image_evaluator"]
    calls = []
    check = runtime._validate_forward_adjoint
    def counted(program):
        calls.append(True)
        return check(program)
    monkeypatch.setattr(runtime, "_validate_forward_adjoint", counted)
    runtime._validate_real_program(original.program, original.compiled, "integrity")
    assert not calls
    runtime._validate_real_program(original.program, original.compiled, "full")
    assert calls == [True]
    changed = runtime._jsonable(original.program)
    changed["terms"][0]["coefficient"] += .125
    with pytest.raises(ValueError, match="schedule hash mismatch"):
        runtime._validate_real_program(changed, original.compiled, "integrity")


def test_real_program_checks_actual_compiler_core(general_descriptor):
    original = general_descriptor.metadata["tagged_cauchy_image_evaluator"]
    payload = original.compiled.to_dict()["payload"]
    payload["real_schedule_core"]["terms"][0]["coefficient"] += .125
    with pytest.raises(ValueError, match="compiler commitment"):
        _validate_real_program(original.program, SimpleNamespace(payload=payload), "integrity")


def test_internal_binding_and_preparation_do_not_rehash_compiler(general_descriptor, monkeypatch, tmp_path):
    import ye3t.couplings.tagged_cauchy_image as core
    import ye3t_methods.atomistic.tagged_cauchy_image as runtime
    import ye3t_methods.atomistic.native_model_cache as cache
    original = general_descriptor.metadata["tagged_cauchy_image_evaluator"]
    def forbidden(*args, **kwargs):
        pytest.fail("Accepted coefficients must not be hashed again internally")
    monkeypatch.setattr(core, "_tagged_artifact_content_hash", forbidden)
    program = runtime.realify_tagged_cauchy_image(original.compiled, "integrity", _copy=False)
    source = runtime.tagged_cauchy_source_plan(original.compiled, original.cutoff, program,
        compiler_validation="integrity")
    evaluator = TaggedCauchyImageEvaluator(original.compiled, source, program,
        backend="reference", compiler_validation="integrity")
    assert evaluator.program is program
    model = TaggedCauchyImageLinearModel(evaluator,
        {name: np.zeros(evaluator.feature_count) for name in evaluator.species_order},
        {name: 0. for name in evaluator.species_order})
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    first, _ = cache.prepared_tagged_model(model)
    def no_export(*args, **kwargs):
        pytest.fail("Warm native preparation must reuse the saved numerical model")
    with monkeypatch.context() as local:
        local.setattr(runtime, "export_tagged_cauchy_image_model", no_export)
        warm, _ = cache.prepared_tagged_model(model)
    assert first == warm
    model.beta_by_species[model.species_order[0]][0] = .25
    changed, _ = cache.prepared_tagged_model(model)
    assert changed != first
    assert evaluator.program is program
    with pytest.raises(TypeError, match="read-only"):
        evaluator.source_plan["cutoff"] = 99.
    with pytest.raises(TypeError, match="read-only"):
        evaluator.program["terms"][0]["coefficient"] += 1
    for name in ("compiled", "source_plan", "program"):
        with pytest.raises(AttributeError):
            setattr(evaluator, name, {})


def test_public_tagged_label_dictionary_is_an_editable_isolated_copy(general_descriptor):
    from ye3t_methods.linear import _tagged_labels
    compiled = general_descriptor.metadata["tagged_cauchy_image_compiled"]
    payload = compiled.payload
    labels = _tagged_labels(payload["image_coordinate_provenance"], payload["tensor_order"],
                            payload["raw_labels"], payload["raw_from_image"])
    exported = labels[0].as_dict()
    exported["compiler_coordinate_provenance"]["tag_count"] = 999
    assert labels[0].as_dict()["compiler_coordinate_provenance"]["tag_count"] != 999
    assert payload["image_coordinate_provenance"][0]["tag_count"] != 999


def test_atomistic_native_route_never_packs_unused_torch_tables(general_descriptor, monkeypatch):
    from ase import Atoms
    from ye3t_methods.atomistic.tagged_cauchy_native import _TaggedCauchyNativeRuntime, _bundled_native_library_path
    library = os.environ.get("YE3T_TAGGED_C_API_LIBRARY") or _bundled_native_library_path()
    if not library:
        pytest.skip("requires optional built tagged C ABI library")
    original = general_descriptor.metadata["tagged_cauchy_image_evaluator"]
    def forbidden(*args, **kwargs):
        pytest.fail("Native atomistic evaluation must not repack tables or revalidate couplings")
    monkeypatch.setattr(TaggedCauchyImageEvaluator, "_polynomial_table", forbidden)
    evaluator = TaggedCauchyImageEvaluator(original.compiled, original.source_plan,
        original.program, backend="auto", compiler_validation="integrity")
    model = TaggedCauchyImageLinearModel(evaluator,
        {name: np.zeros(evaluator.feature_count) for name in evaluator.species_order},
        {name: 0. for name in evaluator.species_order})
    runtime = _TaggedCauchyNativeRuntime(model, library_path=library)
    atoms = Atoms("HOH", positions=[[0., 0., 0.], [1., .2, .1], [.3, 1.1, -.2]])
    reference = TaggedCauchyImageEvaluator(original.compiled, original.source_plan,
        original.program, backend="reference", compiler_validation="integrity")
    expected = reference.materialize(torch.as_tensor(atoms.positions),
        [original.type_map[name] for name in atoms.get_chemical_symbols()])[2]
    monkeypatch.setattr(type(original.compiled), "validate", forbidden)
    try:
        actual = runtime.evaluate_atoms(atoms, features_only=True)
        np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-10)
        atoms.positions[1, 0] += .03
        assert np.isfinite(runtime.evaluate_atoms(atoms, features_only=True)).all()
    finally:
        runtime.close()


def test_public_import_does_not_load_optional_fitting_library(tmp_path):
    script = tmp_path / "import_basis.py"
    script.write_text("from ye3t_methods import Basis, LinearModel\n"
                      "import sys\nassert 'sklearn' not in sys.modules\n")
    result = subprocess.run([sys.executable, str(script)], cwd=tmp_path,
        env=dict(os.environ), capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("version", [3, 4])
def test_native_tagged_file_values_without_tensor_imports(
    version, general_descriptor, compiled_tagged_image, tmp_path,
):
    from ase import Atoms
    from ye3t_methods.atomistic.tagged_cauchy_image import export_tagged_cauchy_image_model
    from ye3t_methods.atomistic.tagged_cauchy_native import _bundled_native_library_path
    from test_tagged_cauchy_image_runtime import _evaluator

    library = os.environ.get("YE3T_TAGGED_C_API_LIBRARY") or _bundled_native_library_path()
    if not library:
        pytest.skip("requires optional built tagged C ABI library")
    evaluator = (_evaluator(compiled_tagged_image) if version == 3 else
                 general_descriptor.metadata["tagged_cauchy_image_evaluator"])
    model = TaggedCauchyImageLinearModel(evaluator,
        {name: np.arange(1, evaluator.feature_count + 1, dtype=float) * .03125
         for name in evaluator.species_order},
        {name: .125 * (i + 1) for i, name in enumerate(evaluator.species_order)})
    artifact = tmp_path / "native.json"
    exported = export_tagged_cauchy_image_model(artifact, model)
    assert exported["schema"] == f"ye3t_tagged_cauchy_slice_v{version}"
    atoms = Atoms("Ta4" if version == 3 else "HOHH",
        positions=[[0., 0., 0.], [1.1, .2, -.1], [-.4, 1.3, .5], [.3, -.7, 1.5]],
        cell=[9., 9., 9.], pbc=True)
    atoms.calc = model.ase_calculator(backend="reference", neighbors="ase")
    expected = {"energy": atoms.get_potential_energy(), "forces": atoms.get_forces().tolist(),
                "stress": atoms.get_stress().tolist()}
    geometry = tmp_path / "geometry.json"
    geometry.write_text(json.dumps({"symbols": atoms.get_chemical_symbols(),
        "positions": atoms.positions.tolist(), "cell": atoms.cell.tolist(), "pbc": atoms.pbc.tolist()}))
    script = tmp_path / "native_without_tensors.py"
    script.write_text(dedent("""
        import importlib.abc
        import json
        import sys

        class NoTensorEngines(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"torch", "triton"}:
                    raise AssertionError(f"Native evaluation imported {fullname}")

        sys.meta_path.insert(0, NoTensorEngines())
        import numpy as np
        from ase import Atoms
        from ye3t_methods.atomistic.tagged_cauchy_native import _TaggedCauchyNativeRuntime
        with open(sys.argv[3]) as source:
            atoms = Atoms(**json.load(source))
        runtime = _TaggedCauchyNativeRuntime(sys.argv[1], library_path=sys.argv[2],
                                           execution_policy="direct", neighbors="ase")
        try:
            energy, forces, virial, atomic = runtime.evaluate_atoms(atoms)
            assert runtime.selected_policy == "compiled_direct"
            assert not {"torch", "triton"}.intersection(sys.modules)
            assert energy == float(np.sum(atomic))
            print(json.dumps({"energy": energy, "forces": forces.tolist(),
                "stress": (-np.asarray(virial)[[0, 1, 2, 5, 4, 3]] / atoms.get_volume()).tolist()}))
        finally:
            runtime.close()
    """))
    result = subprocess.run([sys.executable, "-B", str(script), str(artifact), str(library), str(geometry)],
                            cwd=tmp_path, env=dict(os.environ), capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    actual = json.loads(result.stdout)
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=2.e-10, atol=2.e-10)


@pytest.mark.parametrize("method", ["linear", "ridge", "lasso", "ridgecv", "ard"])
def test_optional_fitting_estimators_still_fit(method):
    pytest.importorskip("sklearn")
    from ye3t_methods.ace.linear_ace import _make_sklearn_estimator
    matrix = np.array([[1., 0.], [0., 1.], [1., 1.], [2., -1.], [-1., 2.]])
    target = matrix @ np.array([.25, -.5])
    estimator = _make_sklearn_estimator(method)
    estimator.fit(matrix, target)
    assert np.isfinite(estimator.predict(matrix)).all()
    assert estimator.fit_intercept is False
