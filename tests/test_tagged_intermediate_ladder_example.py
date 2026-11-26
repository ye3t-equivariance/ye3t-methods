"""The public retained ladder applies its selection before physical evaluation."""
import ast
from copy import deepcopy
from pathlib import Path

from ase import Atoms
import numpy as np
import pytest

from ye3t import YE3TRepresentation, couplings
from ye3t_methods import Basis


def configuration():
    path = Path(__file__).parents[1]/"examples/quickstart/tagged_intermediate_ladder.py"
    module = ast.parse(path.read_text())
    node = next(node for node in module.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "cfg_ye3t" for target in node.targets))
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope["cfg_ye3t"]


def build(config):
    return Basis.from_config(config["basis"], representation=YE3TRepresentation.from_config(config["representation"]),
        runtime=config["runtime"])


def test_precount_is_twenty_and_core_ids_match_materialized_retained_outputs(monkeypatch):
    config = configuration()
    basis = build(config)
    plan = basis.catalogue.plan()
    with monkeypatch.context() as guard:
        guard.setattr(couplings, "compile", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Count constructed coefficients")))
        strict = plan.preflight_counts()
        assert strict["count"] == strict["component_count"] == 20
        assert strict["label_allocations"] == 0
        planned = [row["label"]["coordinate_id"] for row in plan.iter_labels(kind="independent_physical")]
        core_request = plan.to_dict()["request"]["components"][0]["groups"][0]["request"]
        assert planned == [label["coordinate_id"] for label in couplings.count(core_request)["labels"]]
    atoms = Atoms("Ni4", positions=[[0, 0, 0], [1.7, .2, .1], [-.3, 1.8, .4], [.4, -.2, 2.]])
    bindings = {3: {0: ((1, (0, 0, 0)), (2, (0, 0, 0)), (3, (0, 0, 0)))}}
    values = basis.create(atoms, bindings=bindings)
    assert values.shape == (4, 20) and np.isfinite(values).all()
    assert basis.backend == "native_cpu"
    assert all(runtime.last_execution == "shared_young_cg_native" for runtime in basis._tagged_star_runtimes)
    assert values[0].any() and not values[1:].any()
    assert planned == [feature.as_dict()["compiler_descriptor"]["label"]["coordinate_id"] for feature in basis.labels]
    swapped = {3: {0: (bindings[3][0][1], bindings[3][0][0], bindings[3][0][2])}}
    np.testing.assert_allclose(basis.create(atoms, bindings=swapped), values, rtol=2e-11, atol=2e-12)
    rotation, _ = np.linalg.qr(np.array([[.2, -.7, .6], [.8, .3, -.1], [.4, .6, .8]]))
    rotation[:, 0] *= np.linalg.det(rotation)
    for transform in (rotation, -np.eye(3)):
        moved = atoms.copy()
        moved.positions[:] = atoms.positions @ transform.T
        np.testing.assert_allclose(basis.create(moved, bindings=bindings), values, rtol=3e-10, atol=3e-11)
    order = np.array([2, 0, 3, 1])
    inverse = np.argsort(order)
    remapped = {3: {int(inverse[center]): tuple((int(inverse[atom]), shift) for atom, shift in occurrences)
        for center, occurrences in bindings[3].items()}}
    np.testing.assert_allclose(basis.create(atoms[order], bindings=remapped), values[order], rtol=3e-10, atol=3e-11)
    derivative_values, gradients = basis.create(atoms, bindings=bindings, derivatives="summed")
    np.testing.assert_allclose(derivative_values, values, rtol=2e-12, atol=2e-13)
    plus, minus = atoms.copy(), atoms.copy()
    step = 2e-6
    plus.positions[1, 0] += step
    minus.positions[1, 0] -= step
    finite_difference = (basis.create(plus, bindings=bindings)-basis.create(minus, bindings=bindings)).sum(0)/(2*step)
    assert np.linalg.norm(finite_difference) > 0
    np.testing.assert_allclose(gradients[:, 1, 0], finite_difference, rtol=3e-5, atol=1e-9)


def test_selected_rungs_are_nested_before_materialization():
    config = configuration()
    previous = set()
    for cap in (1, 3):
        local = deepcopy(config)
        local["representation"]["intermediates"]["block_rotation"]["Lambda_block_max_per_rank"][6] = cap
        basis = build(local)
        assert basis.catalogue.plan().preflight_counts()["count"] == (4 if cap == 1 else 20)
        current = {row["label"]["coordinate_id"] for row in basis.catalogue.plan().iter_labels(kind="independent_physical")}
        assert previous <= current
        previous = current


def test_construction_catalogue_rejects_mismatched_v5_output_target():
    envelope = build(configuration()).catalogue.plan().to_dict()["request"]
    envelope["components"][0]["groups"][0]["physical_domain"]["target_rotation"]["L_R"] = 1
    with pytest.raises(ValueError, match="Select the construction catalogue's target rotation in its V5 source request before counting"):
        couplings.plan(envelope, work_policy="no_coefficients").preflight_counts()
