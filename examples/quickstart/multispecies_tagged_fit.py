"""Fit supplied H/C/O/S/K extxyz data and export a CPU YE3T LAMMPS model.

Set metadata.training_structures to your labelled file, or YE3T_TRAINING_DATA.
The file supplies structures, energies in eV and forces in eV/Angstrom.
No molecular identity or real training dataset is assumed. For an installation
test, run multispecies_dummy_data.py and point this example at its output.
That synthetic dataset is not a chemically meaningful potential reference.

Chemistry is exhaustive through rank two within the visible radial/angular
limits. Ranks three through eight use selected neighbor chemical multisets;
all configured central species retain separate coefficients. Omitting a rank
from chemical_patterns_by_rank requests every chemical combination there.
For ordinary density with the same radial family, change tensor_product to
{"kind": "density"}; the compiler then uses its zero-retained-tag case.
Shell-density ASE fitting is demonstrated separately by shell_density_fit.py.
LAMMPS requires CPU ML-YE3T with the V4 loader; legacy/Kokkos builds do not
support this general format. Run the generated input with lmp -in in.ye3t.
"""
import os
from pathlib import Path
from time import perf_counter

from ase.io import read, write
from ye3t import YE3TRepresentation
from ye3t_methods import Basis, LinearModel

workflow = Path(os.environ.get("YE3T_WORKFLOW_ROOT", "~/ye3t-workflows")).expanduser()
config = {
    "metadata": {
        "schema": "ye3t_config_v1", "name": "hcosk_linear", "status": "experimental",
        "training_structures": os.environ.get("YE3T_TRAINING_DATA", "training.extxyz"),
        "output_path": str(workflow / "quickstart_linear/hcosk/model.ye3t.json"),
    },
    "basis": {
        "single_factors": {
            "species": ["H", "C", "O", "S", "K"],
            "radial": {
                "family": "shifted_jacobi",
                "cutoff_A": 5.0,  # Fallback for any pair omitted below; Angstrom.
                # Editable starting values, not fitted chemical parameters.
                # bonds is symmetric: H-O also supplies O-H. Use directed_bonds
                # instead when center->neighbor parameters should differ.
                "bonds": {
                    "H-H": {"cutoff_A": 3.0}, "H-C": {"cutoff_A": 4.0},
                    "H-O": {"cutoff_A": 4.0}, "H-S": {"cutoff_A": 4.5},
                    "H-K": {"cutoff_A": 5.0}, "C-C": {"cutoff_A": 5.0},
                    "C-O": {"cutoff_A": 4.5}, "C-S": {"cutoff_A": 5.0},
                    "C-K": {"cutoff_A": 5.0}, "O-O": {"cutoff_A": 4.5},
                    "O-S": {"cutoff_A": 5.0}, "O-K": {"cutoff_A": 5.0},
                    "S-S": {"cutoff_A": 5.0}, "S-K": {"cutoff_A": 5.0},
                    "K-K": {"cutoff_A": 5.0},
                },
            },
            "chemical": {"kind": "explicit"},
        },
        "tensor_product": {"kind": "tagged", "source_profile": "inclusive_moments",
            # Or "distinct_occurrences": one factor per tag, all neighbors distinct.
            "tag_counts_per_rank": {
            1: [0], 2: [0], 3: [2], 4: [2], 5: [2], 6: [2], 7: [2], 8: [2]}},
        "catalogue": {
            # Ranks and angular limits come from representation below.
            "nmax_per_rank": {1: 3, 2: 2, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1},
            "source_block_partitions_by_rank": {
                1: [[1]], 2: [[2], [1, 1]], 3: [[2, 1]], 4: [[2, 2]],
                5: [[3, 2]], 6: [[4, 2]], 7: [[5, 2]], 8: [[6, 2]]},
            "angular_patterns_by_rank": {
                1: [[0]], 2: [[0, 0], [1, 1]], 3: [[0, 1, 1]],
                4: [[0, 0, 1, 1], [1, 1, 1, 1]],
                5: [[0, 0, 0, 1, 1]], 6: [[0, 0, 0, 0, 1, 1]],
                7: [[0, 0, 0, 0, 0, 1, 1]], 8: [[0, 0, 0, 0, 0, 0, 1, 1]]},
            "chemical_patterns_by_rank": {
                3: [["H", "H", "O"], ["O", "O", "K"], ["O", "O", "S"], ["H", "H", "C"]],
                4: [["H", "H", "O", "O"], ["C", "C", "O", "O"], ["O", "O", "S", "S"]],
                5: [["O", "O", "O", "H", "H"], ["O", "O", "O", "K", "K"]],
                6: [["O", "O", "O", "O", "H", "H"], ["O", "O", "O", "O", "S", "S"]],
                7: [["O", "O", "O", "O", "O", "H", "H"]],
                8: [["O", "O", "O", "O", "O", "O", "H", "H"]]},
        },
    },
    "representation": {
        "group": "O3",  # O3 retains inversion parity; SO3 is another group in YE3T.
        "ranks": [1, 2, 3, 4, 5, 6, 7, 8],
        "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
        "factorization": "cauchy", "subspace": "full",
        "uncoupled_factor_inputs": {
            "eta_max_per_rank": {1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2},
            "l_max_per_rank": {1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1}},
        "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}},
    },
    "runtime": {"evaluator": "native_cpu",  # Or "torch" (no native extension), "auto".
                "neighbors": "ase", "dtype": "float64",
                "device": "cpu", "cache": {"mode": "auto"}},
    "model": {
        "kind": "linear",
        "fit": {"solver": "ridge", "objective": "physical_mse", "alpha": 1e-6,
                "coefficient_penalty": "training_normalized", "weights": {"energy": 0.1, "forces": 1.0}},
        # Fixed-composition trajectories cannot determine five independent E0s.
        # Enter reference energies here; fit_E0=True needs varied compositions.
        "reference_energy": {"fit_E0": False,
            "per_species_E0_eV": {"H": 0.0, "C": 0.0, "O": 0.0, "S": 0.0, "K": 0.0}},
    },
    # To fit stress, set its field name and model.fit.weights["stress"].
    # Both symmetric 3x3 tensors and ASE Voigt arrays are accepted (eV/A^3).
    "targets": {"energy": "energy", "forces": "forces", "stress": None},
    "validation": {"checks": ["round_trip"]},
}

started = perf_counter()
representation = YE3TRepresentation.from_config(config["representation"])
basis = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
catalogue = basis.catalogue.counts()
print("independent features per center", catalogue["exact_total_per_center"], flush=True)
print("planning used source coefficients", catalogue["coefficient_materialization_performed"], flush=True)
input_path = Path(config["metadata"]["training_structures"]).expanduser()
if not input_path.is_file():
    raise FileNotFoundError(f"Provide labelled extxyz data at {input_path}, or edit metadata.training_structures.")
structures = read(input_path, index=":")
if len(structures) < 3:
    raise ValueError("Provide at least three structures for a fitting/held-out split.")
split = min(len(structures)-1, max(1, int(0.8*len(structures))))
model = LinearModel(basis).fit(structures[:split], config=config)
print("fit seconds", perf_counter()-started, flush=True)
print("held-out metrics", model.score(structures[split:], config=config), flush=True)
output = Path(config["metadata"]["output_path"]).expanduser().parent
output.mkdir(parents=True, exist_ok=True)
artifact = model.write(output / "model.ye3t.json")
model.export_lammps(output / "model.lammps.ye3t.json")
restored = LinearModel.read(artifact)
atoms = structures[-1].copy()
atoms.calc = restored.ase_calculator(evaluator=config["runtime"]["evaluator"],
                                     neighbors=config["runtime"]["neighbors"])
print("reloaded energy / eV", atoms.get_potential_energy())
print("reloaded force shape", atoms.get_forces().shape)
write(output / "atoms.data", atoms, format="lammps-data", atom_style="atomic",
      masses=True, specorder=list(model.basis.elements))
boundary = " ".join("p" if periodic else "f" for periodic in atoms.pbc)
(output / "in.ye3t").write_text(
    f"units metal\natom_style atomic\nboundary {boundary}\nnewton on\nread_data atoms.data\n"
    "neighbor 0.3 bin\nneigh_modify every 1 delay 0 check yes\n"
    "pair_style ye3t model_family tagged_cauchy block_policy direct\n"
    f"pair_coeff * * model.lammps.ye3t.json {' '.join(model.basis.elements)}\n"
    "thermo_style custom step atoms pe\nthermo_modify norm no\nrun 0\n")
print("features per center", len(basis.labels), "central species", basis.elements)
print("saved model and LAMMPS input", artifact, output / "in.ye3t")
