"""Scalar energy VJPs preserve the existing V5 design/readout convention."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ye3t import YE3TRepresentation, couplings
from ye3t_methods import Basis, LinearModel
from ye3t_methods.tagged_star import design

from test_tagged_star_physical_fit_v5 import configuration


@pytest.mark.parametrize("mode,selected", [("pooled_distinct", False), ("retained", False), ("retained", True)])
def test_v5_scalar_readout_matches_design_and_uses_one_vjp(mode, selected, tmp_path, monkeypatch):
    cfg = configuration(mode, selected)
    cfg["representation"]["ranks"] = [2, 4]
    cfg["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: 2, 4: 2}, "l_max_per_rank": {2: 0, 4: 0}}
    cfg["basis"]["tensor_product"]["tag_counts_per_rank"] = {
        rank: [1] if mode == "retained" else [0, 2] for rank in (2, 4)}
    cfg["basis"]["catalogue"] = {"nmax_per_rank": {2: 1, 4: 1},
        "source_block_partitions_by_rank": {2: [[2], [1, 1]], 4: [[4], [3, 1], [2, 2]]}}
    if selected:
        cfg["basis"]["catalogue"].update(generated_ranks=[], explicit_labels=[
            {"center": species, "chemical": [species]*rank, "radial": [0]*rank,
             "angular": [0]*rank, "tag_counts": [1]}
            for rank in (2, 4) for species in ("H", "He")])
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    atoms = Atoms(["H", "He", "H", "He"], positions=[[0, 0, 0], [.8, .1, .2], [-.3, 1.1, .1], [.2, -.2, 1.2]],
                  cell=[7, 7, 7], pbc=True)
    bindings = ({1: {0: ((2, (0, 0, 0)),), 1: ((3, (0, 0, 0)),),
                     2: ((0, (0, 0, 0)),), 3: ((1, (0, 0, 0)),)}} if mode == "retained" else None)
    rows = design(basis, atoms, bindings, forces=True, stress=True)
    assert len(basis._tagged_star_blocks) > 1
    beta = np.linspace(-.013, .021, rows["energy"].size)
    model = LinearModel(basis, reference_energies={"H": .31, "He": -.27})
    model._fitted = {"kind": "tagged_star_scalar_v5", "beta": beta.tolist(), "fit_metadata": {}}
    reference = sum(model.reference_energies[symbol] for symbol in atoms.get_chemical_symbols())
    expected = {"energy": float(rows["energy"] @ beta) + reference,
                "forces": (rows["forces"] @ beta).reshape(len(atoms), 3), "stress": rows["stress"] @ beta}
    visits = [0]*len(basis._tagged_star_runtimes)
    handles = []
    for index, runtime in enumerate(basis._tagged_star_runtimes):
        def watch(module, args, output, index=index):
            def visited(adjoint):
                visits[index] += 1
                return adjoint
            output.register_hook(visited)
        handles.append(runtime.register_forward_hook(watch))
    original_grad = torch.autograd.grad
    calls = []
    def gradient(*args, **kwargs):
        calls.append(len(args[1]))
        return original_grad(*args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(torch.autograd, "grad", gradient)
        actual = model.predict(atoms, bindings=bindings)
    assert calls == [2]  # One reverse traversal returns positions and strain together.
    assert visits == [1]*len(visits)
    for handle in handles:
        handle.remove()
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=2e-11, atol=2e-11)
    step = 1e-6
    energies, strained = [], []
    for sign in (-1, 1):
        moved = atoms.copy()
        moved.positions[1, 0] += sign*step
        energies.append(model.predict(moved, bindings=bindings)["energy"])
        moved = atoms.copy()
        deformation = np.eye(3)
        deformation[0, 1] += sign*step
        moved.positions[:] = atoms.positions @ deformation
        moved.cell[:] = np.asarray(atoms.cell) @ deformation
        strained.append(model.predict(moved, bindings=bindings)["energy"])
    np.testing.assert_allclose(actual["forces"][1, 0], -(energies[1]-energies[0])/(2*step), rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(actual["stress"][5], (strained[1]-strained[0])/(2*step*atoms.get_volume()), rtol=2e-7, atol=2e-8)
    if mode == "retained":
        zeros = model.predict(atoms, bindings={1: {}})
        assert zeros["energy"] == reference
        np.testing.assert_array_equal(zeros["forces"], 0.)
        np.testing.assert_array_equal(zeros["stress"], 0.)
        partial = {1: {0: bindings[1][0]}}
        partial_rows = design(basis, atoms, partial, forces=True, stress=True)
        partial_value = model.predict(atoms, bindings=partial)
        np.testing.assert_allclose(partial_value["forces"], (partial_rows["forces"] @ beta).reshape(len(atoms), 3), rtol=2e-11, atol=2e-11)
    saved = model.write(tmp_path / "readout.ye3t.json")
    def forbidden(*args, **kwargs):
        raise AssertionError("Readout replay must not reconstruct coefficients.")
    monkeypatch.setattr(couplings, "compile", forbidden)
    replay = LinearModel.read(saved).predict(atoms, bindings=bindings)
    for name in expected:
        np.testing.assert_array_equal(replay[name], actual[name])
    model._fitted["beta"] = beta[:-1].tolist()
    with pytest.raises(ValueError, match="coefficient shape"):
        model.predict(atoms, bindings=bindings)
