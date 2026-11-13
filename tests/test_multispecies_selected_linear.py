"""Standardized chemical selection and ordinary zero-tag native realization."""
from copy import deepcopy
import json
import numpy as np
from ase import Atoms
from ye3t import YE3TRepresentation
from ye3t_methods import Basis


def configuration(kind):
    return {
        'representation': {'group': 'O3', 'ranks': [1, 2, 4],
            'parent': {'young_lambda': '(N)', 'L': 0, 'parity': 'even'},
            'factorization': 'cauchy', 'subspace': 'full',
            'uncoupled_factor_inputs': {'eta_max_per_rank': {1: 1, 2: 2, 4: 2},
                                      'l_max_per_rank': {1: 0, 2: 1, 4: 1}},
            'intermediates': {'young_kappa': 'all_valid', 'block_rotation': {'policy': 'all_valid'}}},
        'basis': {'single_factors': {'species': ['O', 'H', 'K'],
            'radial': {'family': 'shifted_jacobi', 'cutoff_A': 4.}, 'chemical': {'kind': 'explicit'}},
            'tensor_product': ({'kind': 'density'} if kind == 'density' else
                {'kind': 'tagged', 'tag_counts_per_rank': {1: [0], 2: [0], 4: [0]}}),
            'catalogue': {'ranks': [1, 2, 4], 'nmax_per_rank': {1: 1, 2: 1, 4: 1},
                'lmax_per_rank': {1: 0, 2: 1, 4: 1},
                'source_block_partitions_by_rank': {1: [[1]], 2: [[2], [1, 1]], 4: [[2, 2]]},
                'angular_patterns_by_rank': {1: [[0]], 2: [[0, 0], [1, 1]], 4: [[1, 1, 1, 1]]},
                'chemical_patterns_by_rank': {4: [['O', 'O', 'H', 'H']]}}},
        'runtime': {'evaluator': 'native_cpu', 'neighbors': 'ase', 'device': 'cpu',
                    'dtype': 'float64', 'cache': {'mode': 'auto'}},
    }


def build(config):
    return Basis.from_config(config['basis'],
        representation=YE3TRepresentation.from_config(config['representation']), runtime=config['runtime'])


def test_density_and_explicit_zero_tags_use_identical_shared_requests():
    density = build(configuration('density'))
    tagged = build(configuration('tagged'))
    assert density.cauchy_compiler_request() == tagged.cauchy_compiler_request()
    serialized = build(json.loads(json.dumps(configuration('density'))))
    assert serialized.cauchy_compiler_request() == density.cauchy_compiler_request()
    assert density._resolved['components'][0]['density_realization'] == 'zero_retained_tags'


def test_density_selected_content_native_values_match_zero_tag_reference(tmp_path, monkeypatch):
    monkeypatch.setenv('YE3T_CACHE_DIR', str(tmp_path / 'coefficients'))
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    density = build(configuration('density'))
    config = configuration('tagged')
    config['runtime']['evaluator'] = 'reference'
    config['runtime']['neighbors'] = 'auto'
    reference = build(config)
    atoms = Atoms('HOHK', positions=[[0., 0., 0.], [1., .3, .2], [.2, 1., -.1], [1.5, 1.2, .8]])
    expected = reference.create(atoms)
    actual = density.create(atoms)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
    atoms.positions[2, 0] += .05
    np.testing.assert_allclose(density.create(atoms), reference.create(atoms), atol=2e-12, rtol=2e-12)
