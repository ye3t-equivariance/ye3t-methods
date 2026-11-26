"""Block-local source adjoints match the global graph without cross-block VJPs."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ye3t import YE3TRepresentation
from ye3t_methods import Basis
from ye3t_methods.tagged_star import geometry

from test_tagged_star_physical_fit_v5 import configuration


@pytest.mark.parametrize("kind", ["full", "summed", "species"])
def test_v5_block_local_position_jacobian_matches_global_autograd(kind, monkeypatch):
    cfg = configuration("retained")
    cfg["representation"]["ranks"] = [2, 4]
    cfg["representation"]["uncoupled_factor_inputs"] = {
        "eta_max_per_rank": {2: 2, 4: 2}, "l_max_per_rank": {2: 1, 4: 1}}
    cfg["basis"]["catalogue"] = {"nmax_per_rank": {2: 1, 4: 1},
        "source_block_partitions_by_rank": {2: [[2], [1, 1]], 4: [[4], [2, 2]]}}
    cfg["basis"]["tensor_product"]["tag_counts_per_rank"] = {2: [1], 4: [1]}
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    basis.labels
    assert len(basis._tagged_star_blocks) > 1
    atoms = Atoms(["H", "He", "H", "He"], positions=[[0, 0, 0], [.8, .1, .2], [-.3, 1.1, .1], [.2, -.2, 1.2]],
                  cell=[7, 7, 7], pbc=True)
    bindings = {1: {0: ((2, (0, 0, 0)),), 1: ((3, (0, 0, 0)),),
                    2: ((0, (0, 0, 0)),), 3: ((1, (0, 0, 0)),)}}
    masks = tuple(torch.tensor(np.asarray(atoms.get_chemical_symbols()) == species) for species in basis.elements)
    reverse_calls = [0]*len(basis._tagged_star_runtimes)
    handles = []
    for index, runtime in enumerate(basis._tagged_star_runtimes):
        def watch(module, args, output, index=index):
            def visited(adjoint):
                reverse_calls[index] += 1
                return adjoint
            output.register_hook(visited)
        handles.append(runtime.register_forward_hook(watch))
    positions = []
    original_grad = torch.autograd.grad
    def capture(output, inputs, *args, **kwargs):
        positions.append(inputs)
        return original_grad(output, inputs, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(torch.autograd, "grad", capture)
        values, actual = geometry(basis, atoms, bindings,
            derivatives="summed" if kind == "summed" else True,
            root_masks=masks if kind == "species" else None)
    factor = len(atoms) if kind == "full" else len(masks) if kind == "species" else 1
    expected_visits = [factor*block["compiled"]["component_count"] for center, block in basis._tagged_star_blocks]
    assert reverse_calls == expected_visits
    for handle in handles:
        handle.remove()
    leaf = positions[0]
    assert all(position is leaf for position in positions)
    differentiated = (torch.stack([values[mask].sum(0) for mask in masks]) if kind == "species" else
                      values.sum(0) if kind == "summed" else values)
    expected = torch.stack([original_grad(value, leaf, retain_graph=True)[0]
                            for value in differentiated.reshape(-1)]).reshape(*differentiated.shape, len(atoms), 3)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(actual.sum(-2), torch.zeros_like(actual.sum(-2)), rtol=0, atol=2e-10)
