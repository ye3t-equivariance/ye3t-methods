"""Generate nonphysical five-species data solely to test the fitting workflow.

All species use the same ASE Lennard-Jones potential. This is an installation
fixture, not a model of water, a salt, or any sulfur-containing molecule.
"""
import os
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.io import write

config = {
    "metadata": {"name": "synthetic_hcosk_installation_test", "schema": "ye3t_config_v1",
                 "output_path": os.environ.get("YE3T_TRAINING_DATA", "synthetic_hcosk.extxyz")},
    "basis": {"species": ["H", "C", "O", "S", "K"]},
    "representation": {},
    "runtime": {"seed": 81},
    "model": {"reference": "ASE LennardJones", "epsilon_eV": 0.05,
              "sigma_A": 1.2, "cutoff_A": 4.5},
    "targets": {"energy": "energy", "forces": "forces"},
    "validation": {"frames": 16, "purpose": "software integration only"},
}
rng = np.random.default_rng(config["runtime"]["seed"])
positions = np.array([[x, y, z] for x in (1., 3., 5.) for y in (1., 3.) for z in (1., 3.)])
frames = []
for index in range(config["validation"]["frames"]):
    symbols = rng.choice(config["basis"]["species"], size=len(positions)).tolist()
    symbols[:5] = config["basis"]["species"]
    atoms = Atoms(symbols, positions=positions+rng.normal(0., 0.08, positions.shape),
                  cell=[10., 8., 8.], pbc=True)
    atoms.calc = LennardJones(epsilon=config["model"]["epsilon_eV"],
        sigma=config["model"]["sigma_A"], rc=config["model"]["cutoff_A"])
    atoms.get_potential_energy()
    atoms.get_forces()
    atoms.info["data_purpose"] = "synthetic software test; nonphysical chemistry"
    frames.append(atoms)
output = Path(config["metadata"]["output_path"]).expanduser()
output.parent.mkdir(parents=True, exist_ok=True)
write(output, frames)
print("synthetic extended XYZ", output, "frames", len(frames))
