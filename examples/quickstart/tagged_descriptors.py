"""Scalar tagged YE3T descriptors from ASE, ranks one to eight.

The complete density-plus-two-tag catalogue has 414 coordinates, independent
within each rank. Edit radial/angular limits to change the input channels.
Each explicit tag carries one factor; the background remains inclusive.
For a nested selection of intermediate Young/rotation types with retained
tags, see tagged_intermediate_ladder.py. Install the native ye3t backend.
"""
from ase.build import bulk
from ye3t import YE3TRepresentation
from ye3t_methods import Basis


cfg_ye3t = config = {
    'metadata': {
        'schema': 'ye3t_config_v1',
        'name': 'ni_tagged_descriptors',
        'status': 'stable',
        'system': {'element': 'Ni', 'crystal': 'fcc', 'lattice_parameter_A': 3.52},
    },
    'representation': {
        'group': 'O3',
        'ranks': [1, 2, 3, 4, 5, 6, 7, 8],
        'parent': {'young_lambda': '(N)', 'L': 0, 'parity': 'even'},
        'factorization': 'cauchy',
        'subspace': 'full',
        'uncoupled_factor_inputs': {
            'eta_max_per_rank': {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8},
            'l_max_per_rank': {1: 0, 2: 4, 3: 2, 4: 2, 5: 1, 6: 1, 7: 1, 8: 1},
        },
        'intermediates': {'young_kappa': 'all_valid', 'block_rotation': {'policy': 'all_valid'}},
    },
    'basis': {
        'single_factors': {
            'species': ['Ni'],
            'radial': {'family': 'shifted_jacobi', 'cutoff_A': 4.8,
                'bonds': {
                    'Ni-Ni': {'cutoff_A': 4.8}
                }},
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
        'construction': {'backend': 'auto'},  # Or 'cpp' / 'python'; separate from evaluation.
        'evaluator': 'native_cpu',
        'neighbors': 'ase',
        'cache': {'mode': 'auto'},
        'dtype': 'float64',
        'device': 'cpu',
    },
    'model': {},
    'targets': {},
    'validation': {},
}

system = config["metadata"]["system"]
atoms = bulk(system["element"], system["crystal"], a=system["lattice_parameter_A"], cubic=True)
representation = YE3TRepresentation.from_config(config["representation"])
basis = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
planned = basis.catalogue.plan().preflight_counts()
print("catalogue status / count / bound", planned["status"], planned["count"], planned["upper_bound"])
# Expected count 414, with ranks 1-8 contributing4,43,60,249,10,14,15,19.
# This is a sum of per-rank independent inventories; ranks are not reduced together.
descriptors = basis.create(atoms)

print(basis)
print("descriptor shape", descriptors.shape)
print("first feature", basis.labels[0])
print("last feature", basis.labels[-1])
print("descriptor backend", basis.backend)

# Reuse the same basis on another structure; its labels and compiled maps stay fixed.
displaced = atoms.copy()
displaced.positions[0, 0] += 0.02
displaced_descriptors = basis.create(displaced)
print("changed structure shape", displaced_descriptors.shape)

# Optional analytic derivatives, off by default:
# values, dvalues_dpositions = basis.create(displaced, derivatives=True)
# dvalues_dpositions[center, feature, displaced_atom, xyz] is dB/dR at fixed cell.
# For a shared linear energy readout, sum over centers without the large center axis:
# values, summed_gradient = basis.create(displaced, derivatives="summed")
# force_design = -summed_gradient.reshape(len(basis.labels), -1).T
