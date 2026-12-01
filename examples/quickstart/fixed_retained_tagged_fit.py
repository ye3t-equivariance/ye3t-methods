"""Fit a small fixed-tag scalar model and export its exact LAMMPS bindings.

The synthetic target is an integration example. The four ordered atom IDs in
the generated LAMMPS input match the ASE atom order used for fitting.
"""

import json
import os
from pathlib import Path

import numpy as np
from ase import Atoms
from ye3t import YE3TRepresentation
from ye3t_methods import Basis, LinearModel


workflow = Path(os.environ.get("YE3T_WORKFLOW_ROOT", "~/ye3t-workflows")).expanduser()
cfg_ye3t = config = {
    "metadata": {"schema": "ye3t_config_v1", "name": "fixed_retained_tagged_fit",
                 "status": "experimental",
                 "output_path": str(workflow / "quickstart_linear/fixed_retained.ye3t.json")},
    "representation": {
        "group": "O3", "ranks": [2, 4], "factorization": "cauchy",
        "subspace": "full", "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
        "source_sectors": {"young_lambda": "symmetric_only", "L": [0]},
        "uncoupled_factor_inputs": {
            "eta_max_per_rank": {2: 1, 4: 1}, "l_max_per_rank": {2: 1, 4: 1}},
        "intermediates": {"young_kappa": "all_valid",
                          "block_rotation": {"policy": "all_valid"}}},
    "basis": {
        "single_factors": {"species": ["H"], "chemical": {"kind": "explicit"},
                           "radial": {"family": "shifted_jacobi", "cutoff_A": 3.0,
                                      "bonds": {"H-H": {"cutoff_A": 3.0}}}},
        "tensor_product": {"kind": "tagged", "tag_realization": "retained",
                           "background_policy": "inclusive",
                           "pooling_normalization": "ordered",
                           "tag_counts_per_rank": {2: [2], 4: [2]}},
        "catalogue": {"nmax_per_rank": {2: 1, 4: 1}, "generated_ranks": [],
                      "source_block_partitions_by_rank": {2: [[2]], 4: [[4]]},
                      "explicit_labels": [
                          {"center": "H", "chemical": ["H", "H"],
                           "radial": [0, 0], "angular": [1, 1],
                           "tag_counts": [2]},
                          {"center": "H", "chemical": ["H", "H", "H", "H"],
                           "radial": [0, 0, 0, 0], "angular": [1, 1, 1, 1],
                           "tag_counts": [2]}]}},
    "runtime": {"construction": {"backend": "auto"}, "evaluator": "reference",
                "neighbors": "ase", "device": "cpu", "dtype": "float64",
                "cache": {"mode": "auto"}},
    "model": {"kind": "linear",
              "fit": {"solver": "ridge", "objective": "physical_mse",
                      "alpha": 1e-8, "coefficient_penalty": "training_normalized",
                      "weights": {"energy": 1.0, "forces": 1.0}},
              "reference_energy": {"per_species_E0_eV": {"H": 0.0},
                                   "fit_E0": False}},
    "targets": {"energy": "energy", "forces": "forces", "stress": None},
    "validation": {"checks": ["round_trip"]},
}


def bindings_for(atoms):
    return {2: {root: tuple(((root + offset) % len(atoms), (0, 0, 0))
                            for offset in (1, 2))
                for root in range(len(atoms))}}


def synthetic_target(atoms, bindings):
    energy = 0.0
    forces = np.zeros((len(atoms), 3))
    for root, tags in bindings[2].items():
        for neighbor, _ in tags:
            displacement = atoms.positions[neighbor] - atoms.positions[root]
            distance = np.linalg.norm(displacement)
            residual = distance - 1.3
            energy += 0.15 * residual**2
            direction = 0.3 * residual * displacement / distance
            forces[root] += direction
            forces[neighbor] -= direction
    return energy, forces


frames = []
bound_rows = []
base = np.array([[0.3, 0.3, 0.3], [1.35, 0.45, 0.35],
                 [0.5, 1.4, 0.4], [0.4, 0.6, 1.5]])
motion = np.array([[0.0, 0.0, 0.0], [0.02, -0.01, 0.01],
                   [-0.01, 0.02, 0.0], [0.01, 0.0, -0.02]])
for step in range(6):
    atoms = Atoms("H4", positions=base + step * motion, cell=[4, 4, 4], pbc=False)
    bindings = bindings_for(atoms)
    energy, forces = synthetic_target(atoms, bindings)
    atoms.info["energy"] = energy
    atoms.arrays["forces"] = forces
    frames.append(atoms)
    bound_rows.append(bindings)

representation = YE3TRepresentation.from_config(config["representation"])
basis = Basis.from_config(config["basis"], representation=representation,
                          runtime=config["runtime"])
counts = basis.catalogue.plan().preflight_counts()
print("independent count", counts["status"], counts["count"])
model = LinearModel(basis).fit(frames, config=config, bindings=bound_rows)
output = Path(config["metadata"]["output_path"])
output.parent.mkdir(parents=True, exist_ok=True)
saved = model.write(output)
restored = LinearModel.read(saved)
native = restored.export_lammps(output.with_suffix(".native.json"))

bindings_file = output.with_suffix(".bindings.json")
bindings_file.write_text(json.dumps({
    "schema": "ye3t_lammps_retained_bindings_v1",
    "rows": [{"root_atom_id": root + 1, "tag_count": 2,
              "occurrences": [{"atom_id": neighbor + 1,
                               "initial_cell_shift": list(shift)}
                              for neighbor, shift in tags]}
             for root, tags in bound_rows[-1][2].items()]}, indent=2) + "\n")

probe = frames[-1].copy()
probe.calc = restored.ase_calculator(bindings=bound_rows[-1])
print("saved model", saved)
print("native potential", native)
print("fixed bindings", bindings_file)
print("ASE energy / forces", probe.get_potential_energy(), probe.get_forces().shape)

lammps_input = output.with_suffix(".in")
lines = ["units metal", "atom_style atomic", "boundary f f f",
         "atom_modify map yes sort 0 0.0",
         "region box block 0 4 0 4 0 4 units box", "create_box 1 box"]
lines.extend("create_atoms 1 single {:.17g} {:.17g} {:.17g} units box".format(*xyz)
             for xyz in probe.positions)
lines.extend(["mass 1 1.0", "newton on",
              f"pair_style ye3t model_family canonical_linear bindings {bindings_file}",
              f"pair_coeff * * {native} H", "neighbor 0.3 bin",
              "neigh_modify delay 0 every 1 check yes", "run 0"])
lammps_input.write_text("\n".join(lines) + "\n")
print("LAMMPS input", lammps_input)

gpu_lines = [line for line in lines if line != "newton on"]
gpu_lines[4:4] = ["package kokkos neigh half newton on", "newton on"]
gpu_lines = [line.replace("pair_style ye3t model_family",
                          "pair_style ye3t/kk model_family")
             for line in gpu_lines]
gpu_input = output.with_suffix(".kk.in")
gpu_input.write_text("\n".join(gpu_lines) + "\n")
print("LAMMPS KOKKOS input", gpu_input, "(-k on g 1 -sf kk)")
