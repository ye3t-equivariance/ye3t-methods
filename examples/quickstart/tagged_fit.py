"""Fit a scalar tagged Ni potential with ranks one through eight.

The complete density-plus-two-tag catalogue has 414 coordinates across ranks 1-8,
independent within each rank. Each tag carries one factor and uses inclusive
background context. The colocated labeled structures are a recorded subset of the paper dataset.
Replace the two input paths for another fit; the complete paper refitting
workflow is in publication/cost_comparison/refit_paper_ni.py. Outputs go under
~/ye3t-workflows or YE3T_WORKFLOW_ROOT. Requires a native installation.
"""
import os
from pathlib import Path
from time import perf_counter
from ase.io import read
from ye3t import YE3TRepresentation
from ye3t_methods import Basis, LinearModel


fixtures = Path(__file__).with_name("fixtures")
workflow = Path(os.environ.get("YE3T_WORKFLOW_ROOT", "~/ye3t-workflows")).expanduser()
cfg_ye3t = config = {
    'metadata': {
        'schema': 'ye3t_config_v1',
        'name': 'ni_tagged_fit',
        'status': 'stable',
        'training_structures': str(fixtures / 'ni_training.extxyz'),
        'evaluation_structure': str(fixtures / 'ni_validation.extxyz'),
        'output_path': str(workflow / 'quickstart_linear/ni_tagged.ye3t.json'),
    },
    'representation': {
        'group': 'O3',
        'ranks': [1, 2, 3, 4, 5, 6, 7, 8],
        'parent': {'young_lambda': '(N)', 'L': 0, 'parity': 'even'},
        'factorization': 'cauchy',
        'subspace': 'full',
        'uncoupled_factor_inputs': {
            'eta_max_per_rank': {1: 1, 2: 2, 3: 2, 4: 2, 5: 1, 6: 1, 7: 1, 8: 1},
            'l_max_per_rank': {1: 0, 2: 4, 3: 2, 4: 2, 5: 1, 6: 1, 7: 1, 8: 1},
        },
        'intermediates': {'young_kappa': 'all_valid', 'block_rotation': {'policy': 'all_valid'}},
    },
    'basis': {
        'single_factors': {
            'species': ['Ni'],
            'radial': {'family': 'shifted_jacobi', 'cutoff_A': 4.8,
                       'bonds': {'Ni-Ni': {'cutoff_A': 4.8}}},
            'chemical': {'kind': 'explicit'},
        },
        'tensor_product': {
            'kind': 'tagged',
            'tag_realization': 'pooled_distinct',
            'background_policy': 'inclusive',
            'pooling_normalization': 'ordered',
            'tag_counts_per_rank': {
                1: [0], 2: [0, 2], 3: [0, 2], 4: [0, 2],
                5: [0, 2], 6: [0, 2], 7: [0, 2], 8: [0, 2]},
        },
        'catalogue': {
            # Ranks/angular limits inherit representation; radial counts are physical.
            'nmax_per_rank': {1: 4, 2: 3, 3: 2, 4: 2, 5: 1, 6: 1, 7: 1, 8: 1},
            # Every channel-content partition is admitted; no angular-word filter.
            'source_block_partitions_by_rank': {
                1: [[1]],
                2: [[2], [1, 1]],
                3: [[3], [2, 1], [1, 1, 1]],
                4: [[4], [3, 1], [2, 2], [2, 1, 1], [1, 1, 1, 1]],
                5: [[5], [4, 1], [3, 2], [3, 1, 1], [2, 2, 1],
                    [2, 1, 1, 1], [1, 1, 1, 1, 1]],
                6: [[6], [5, 1], [4, 2], [4, 1, 1], [3, 3], [3, 2, 1],
                    [3, 1, 1, 1], [2, 2, 2], [2, 2, 1, 1], [2, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1, 1]],
                7: [[7], [6, 1], [5, 2], [5, 1, 1], [4, 3], [4, 2, 1],
                    [4, 1, 1, 1], [3, 3, 1], [3, 2, 2], [3, 2, 1, 1],
                    [3, 1, 1, 1, 1], [2, 2, 2, 1], [2, 2, 1, 1, 1],
                    [2, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]],
                8: [[8], [7, 1], [6, 2], [6, 1, 1], [5, 3], [5, 2, 1],
                    [5, 1, 1, 1], [4, 4], [4, 3, 1], [4, 2, 2], [4, 2, 1, 1],
                    [4, 1, 1, 1, 1], [3, 3, 2], [3, 3, 1, 1], [3, 2, 2, 1],
                    [3, 2, 1, 1, 1], [3, 1, 1, 1, 1, 1], [2, 2, 2, 2],
                    [2, 2, 2, 1, 1], [2, 2, 1, 1, 1, 1], [2, 1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1, 1, 1, 1]],
            },
        },
    },
    'runtime': {
        'construction': {'backend': 'auto'},
        'evaluator': 'native_cpu',  # Also 'torch' or 'auto'.
        'neighbors': 'ase',
        'cache': {'mode': 'auto'},
        'dtype': 'float64',
        'device': 'cpu',
    },
    'model': {
        'kind': 'linear',
        'fit': {
            'solver': 'ridge', 'objective': 'physical_mse', 'alpha': 1e-08,
            'coefficient_penalty': 'training_normalized',
            'weights': {'energy': 1.0, 'forces': 1.0},
        },
        'reference_energy': {'per_species_E0_eV': {'Ni': 0.0}, 'fit_E0': True},
    },
    'targets': {'energy': 'energy', 'forces': 'forces', 'stress': None},
    'validation': {'checks': ['round_trip']},
}


structures = read(config["metadata"]["training_structures"], index=":")
started = perf_counter()
representation = YE3TRepresentation.from_config(config["representation"])
basis = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
preview = basis.catalogue.plan().preflight_counts()
print("catalogue status / count / bound", preview["status"], preview["count"], preview["upper_bound"], flush=True)
planned = perf_counter()
model = LinearModel(basis).fit(structures, config=config)
fitted = perf_counter()

output = Path(config["metadata"]["output_path"])
output.parent.mkdir(parents=True, exist_ok=True)
artifact = model.write(output)
restored = LinearModel.read(artifact)
native = restored.export_lammps(output.with_suffix('.native.json'))
atoms = read(config["metadata"]["evaluation_structure"])
metrics = restored.score([atoms], config=config)
reference_energy = atoms.get_potential_energy()
atoms.calc = restored.ase_calculator(evaluator=config["runtime"]["evaluator"],
                                     neighbors=config["runtime"]["neighbors"])

print(basis)
print("training structures", len(structures))
print("saved model", artifact)
print("LAMMPS potential", native)
print("LAMMPS pair style: pair_style ye3t model_family canonical_linear")
print("validation reference energy / eV", reference_energy)
print("validation predicted energy / eV", atoms.get_potential_energy())
print("force shape", atoms.get_forces().shape)
print("held-out metrics", metrics)
print("planning / fit seconds", planned - started, fitted - planned)
