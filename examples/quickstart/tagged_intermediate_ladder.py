"""Evaluate a fixed-content retained angular/Young ladder with supplied tags."""
from ase import Atoms
from ye3t import YE3TRepresentation
from ye3t_methods import Basis


cfg_ye3t = {
    "metadata": {"schema": "ye3t_config_v1", "name": "retained_tagged_intermediate_ladder", "status": "experimental"},
    "representation": {
        "group": "O3", "ranks": [6],
        "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
        "factorization": "cauchy", "subspace": "full",
        "source_sectors": {"young_lambda": "symmetric_only", "L": [0]},
        "uncoupled_factor_inputs": {"eta_max_per_rank": {6: 2}, "l_max_per_rank": {6: 3}},
        "intermediates": {
            # Add [2,1] for the next rung: 20 -> 58 scalar copies at cap3.
            "young_kappa": {"policy": "explicit", "by_block_size": {3: [[3]]}},
            "block_rotation": {"policy": "capped", "Lambda_block_max_per_rank": {6: 3}}},
    },
    "basis": {
        "single_factors": {"species": ["Ni"],
            "radial": {"family": "shifted_jacobi", "cutoff_A": 4.8,
                       "bonds": {"Ni-Ni": {"cutoff_A": 4.8}}},
            "chemical": {"kind": "explicit"}},
        "tensor_product": {"kind": "tagged", "tag_realization": "retained",
            "background_policy": "inclusive", "pooling_normalization": "ordered", "tag_counts_per_rank": {6: [3]}},
        "catalogue": {"nmax_per_rank": {6: 2}, "generated_ranks": [],
            "source_block_partitions_by_rank": {6: [[3, 3]]},
            # Aligned factor labels freeze q0/q1, l3 and their [3,3] occupations.
            "explicit_labels": [{"center": "Ni", "chemical": ["Ni"]*6,
                "radial": [0, 0, 0, 1, 1, 1], "angular": [3, 3, 3, 3, 3, 3], "tag_counts": [3]}]}},
    "runtime": {"construction": {"backend": "auto"}, "evaluator": "native_cpu",
        "neighbors": "ase", "device": "cpu", "dtype": "float64", "cache": {"mode": "off"}},
    "model": {}, "targets": {}, "validation": {"position_derivatives": False},
}

# Change only Lambda_block_max_per_rank and by_block_size to walk the ladder.
# Caps1/3/6/9 give 4/20/32/40 symmetric-local copies and 10/58/108/124 after
# adding (2,1). Keep the physical channels fixed while comparing these rungs.
# (1,1,1) is absent for these scalar/trivial-tag outputs. Complete MP sources
# with all tag types and L=0,1,2 admit it, giving 114/988/1176 copies at cap3.
atoms = Atoms("Ni4", positions=[[0, 0, 0], [1.7, .2, .1], [-.3, 1.8, .4], [.4, -.2, 2.]])
bindings = {3: {0: ((1, (0, 0, 0)), (2, (0, 0, 0)), (3, (0, 0, 0))),
                1: ((0, (0, 0, 0)), (2, (0, 0, 0)), (3, (0, 0, 0))),
                2: ((0, (0, 0, 0)), (1, (0, 0, 0)), (3, (0, 0, 0))),
                3: ((0, (0, 0, 0)), (1, (0, 0, 0)), (2, (0, 0, 0)))}}
representation = YE3TRepresentation.from_config(cfg_ye3t["representation"])
basis = Basis.from_config(cfg_ye3t["basis"], representation=representation, runtime=cfg_ye3t["runtime"])
plan = basis.catalogue.plan()
counts = plan.preflight_counts()
print("selected status / copies / components", counts["status"], counts["count"], counts["component_count"])
print("first planned coordinate", next(plan.iter_labels(kind="independent_physical"))["label"]["coordinate_id"])
values = basis.create(atoms, bindings=bindings)
print("retained scalar descriptor shape", values.shape)
print("first selected compiler coordinate", basis.labels[0])
if cfg_ye3t["validation"]["position_derivatives"]:
    values, gradients = basis.create(atoms, bindings=bindings, derivatives="summed")
    print("summed position derivative shape", gradients.shape)
