"""Actual compiler-owned product-image lifting through Methods geometry."""

import numpy as np
from ase import Atoms

from ye3t import YE3TRepresentation, couplings
from ye3t_methods import Basis, LinearModel
from ye3t_methods.tagged_star import design

from test_tagged_star_v5 import configuration


def test_v5_complete_scalar_pair_product_image_derivatives_and_replay(tmp_path, monkeypatch):
    config = configuration("pooled_distinct")
    config["representation"]["ranks"] = [2]
    config["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: 2}, "l_max_per_rank": {2: 0}}
    config["basis"]["catalogue"] = {"nmax_per_rank": {2: 3},
        "source_block_partitions_by_rank": {2: [[2], [1, 1]]}}
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {2: [0, 2]}
    representation = YE3TRepresentation.from_config(config["representation"])
    basis = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
    atoms = Atoms("H4", positions=[[0, 0, 0], [1, .2, .1], [-.4, 1.1, .3], [.3, -.2, 1.3]],
                  cell=[7, 7, 7], pbc=True)
    values, gradient = basis.create(atoms, derivatives="summed")
    assert values.shape == (4, 11)
    blocks = basis._tagged_star_compiled["catalogues"][0]["compiled"]["source_blocks"]
    assert any(block["source_lift"].get("primitive_channels") and
               block["source_lift"].get("input_channel_map") for block in blocks)
    assert any(channel["radial_channel"] >= 3 for channel in basis._tagged_star_channels)
    from ye3t.runtime.execution_plan import native_execution_plan_capabilities
    if native_execution_plan_capabilities()["cpu"]:
        native = Basis.from_config(config["basis"], representation=representation,
            runtime=dict(config["runtime"], evaluator="native_cpu"))
        actual = native.create(atoms, derivatives="summed")
        for left, right in zip(actual, (values, gradient)):
            np.testing.assert_allclose(left, right, rtol=1e-11, atol=1e-10)
    beta = np.linspace(-.03, .04, 11)
    force = -np.einsum("faj,f->aj", gradient, beta)
    step = 1e-6
    energies = []
    for sign in (-1, 1):
        moved = atoms.copy()
        moved.positions[1, 0] += sign * step
        energies.append(float(basis.create(moved).sum(0) @ beta))
    np.testing.assert_allclose(force[1, 0], -(energies[1]-energies[0])/(2*step), rtol=2e-7, atol=2e-6)
    stress = design(basis, atoms, None, stress=True)["stress"] @ beta
    energies = []
    for sign in (-1, 1):
        moved = atoms.copy()
        deformation = np.eye(3)
        deformation[0, 1] += sign * step
        moved.positions[:] = atoms.positions @ deformation
        moved.cell[:] = np.asarray(atoms.cell) @ deformation
        energies.append(float(basis.create(moved).sum(0) @ beta))
    np.testing.assert_allclose(stress[5], (energies[1]-energies[0])/(2*step*atoms.get_volume()), rtol=2e-7, atol=2e-7)
    frames = []
    for scale in (1., 1.04, 1.09):
        frame = atoms.copy()
        frame.positions *= scale
        rows = design(basis, frame, None, forces=True, stress=True)
        frame.info["energy"] = float(rows["energy"] @ beta)
        frame.arrays["forces"] = (rows["forces"] @ beta).reshape(len(atoms), 3)
        frame.info["stress"] = rows["stress"] @ beta
        frames.append(frame)
    model = LinearModel(basis).fit(frames, regularization=1e-12, stress_weight=.5)
    expected = model.predict(atoms)
    np.testing.assert_allclose(expected["forces"], frames[0].arrays["forces"], rtol=2e-7, atol=2e-7)
    saved = model.write(tmp_path / "products.ye3t.json")
    def forbidden(*args, **kwargs):
        raise AssertionError("Product-image replay must retain its compiled channel map.")
    monkeypatch.setattr(couplings, "compile", forbidden)
    restored = LinearModel.read(saved)
    actual = restored.predict(atoms)
    for name in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(actual[name], expected[name])
