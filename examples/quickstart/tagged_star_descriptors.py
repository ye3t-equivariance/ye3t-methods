"""Supplied atom/image tags with an inclusive density background, ranks 1--4."""

from ase import Atoms
from ye3t import YE3TRepresentation
from ye3t_methods import Basis


cfg_ye3t = config = {
    "metadata": {"schema": "ye3t_config_v1", "name": "retained_tagged_star",
                 "status": "experimental"},
    "representation": {
        "group": "O3", "ranks": [1, 2, 3, 4],
        "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
        "factorization": "cauchy", "subspace": "full",
        "source_sectors": {"young_lambda": "symmetric_only", "L": [0]},
        "uncoupled_factor_inputs": {
            "eta_max_per_rank": {1: 1, 2: 2, 3: 2, 4: 2},
            "l_max_per_rank": {1: 0, 2: 2, 3: 1, 4: 1}},
        "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}}},
    "basis": {
        "single_factors": {
            "species": ["Ni"],
            "radial": {"family": "shifted_jacobi", "cutoff_A": 4.8,
                       "bonds": {"Ni-Ni": {"cutoff_A": 4.8}}},
            "chemical": {"kind": "explicit"}},
        "tensor_product": {
            "kind": "tagged", "tag_realization": "retained",
            "background_policy": "inclusive", "pooling_normalization": "ordered",
            "tag_counts_per_rank": {1: [1], 2: [1], 3: [1], 4: [1]}},
        "catalogue": {
            "nmax_per_rank": {1: 3, 2: 2, 3: 2, 4: 2},
            "source_block_partitions_by_rank": {
                1: [[1]], 2: [[2], [1, 1]], 3: [[3], [2, 1]], 4: [[4], [2, 2]]}}},
    "runtime": {"construction": {"backend": "auto"}, "evaluator": "reference",
                "neighbors": "ase", "device": "cpu", "dtype": "float64", "cache": {"mode": "off"}},
    "model": {}, "targets": {}, "validation": {},
}

atoms = Atoms("Ni5", positions=[[0, 0, 0], [2.1, 0, 0], [0, 2.2, 0],
                                [0, 0, 2.3], [-2.1, 0, 0]])
# This mapping is part of the function's argument. Each center selects exactly
# one physical occurrence, with the integer shift identifying its cell image.
bindings = {1: {0: ((1, (0, 0, 0)),), 1: ((0, (0, 0, 0)),),
                2: ((0, (0, 0, 0)),), 3: ((0, (0, 0, 0)),), 4: ((0, (0, 0, 0)),)}}
representation = YE3TRepresentation.from_config(config["representation"])
basis = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
descriptors = basis.create(atoms, bindings=bindings)
print("shape", descriptors.shape)
print("first compiler coordinate", basis.labels[0])
# Optional exact product derivatives:
# values, position_derivatives = basis.create(atoms, bindings=bindings, derivatives="summed")
# print("summed position derivative shape", position_derivatives.shape)

# For pooled_distinct or pooled_all_assignments, edit tag_realization above and
# omit bindings from create. The compiler separately qualifies each finite span.
