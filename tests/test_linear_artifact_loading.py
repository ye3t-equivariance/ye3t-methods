"""Public inference loading consumes the qualified general compiler record."""
import json
from copy import deepcopy

import numpy as np
import pytest
from ase import Atoms

from test_tagged_cauchy_general_workflow import general_descriptor
from ye3t_methods import LinearModel
from ye3t_methods.atomistic.tagged_cauchy_image import TaggedCauchyImageLinearModel


def test_compiled_public_input_isolated_and_owned_tree_complete(general_descriptor):
    from ye3t.couplings import CompiledTaggedCauchyImage

    original = general_descriptor.metadata['tagged_cauchy_image_evaluator'].compiled
    public = json.loads(json.dumps(original.to_dict()))
    before = deepcopy(public)
    copied = CompiledTaggedCauchyImage.from_dict(public, compiler_validation='certificate')
    assert public == before
    assert copied.payload is not public['payload']
    assert copied.to_dict() == original.to_dict()
    public['payload']['certificate']['passed'] = False
    assert copied.payload['certificate']['passed'] is True

    owned = json.loads(json.dumps(original.to_dict()))
    payload_tree = owned['payload']
    first_schedule = payload_tree['moment_schedules'][0]
    consumed = CompiledTaggedCauchyImage.from_dict(
        owned, compiler_validation='certificate', _consume=True)
    assert consumed.payload is payload_tree
    assert consumed.payload['moment_schedules'][0] is first_schedule
    assert consumed.to_dict() == original.to_dict()
    assert consumed.self_hash == original.self_hash


def test_public_file_reader_consumes_compiler_tree_and_checks_inner_hash(general_descriptor, tmp_path, monkeypatch):
    from ye3t.couplings import CompiledTaggedCauchyImage
    from ye3t_methods.atomistic.tagged_cauchy_image import _payload_hash

    evaluator = general_descriptor.metadata['tagged_cauchy_image_evaluator']
    original = TaggedCauchyImageLinearModel(evaluator,
        {name: np.zeros(evaluator.feature_count) for name in evaluator.species_order},
        {name: 0. for name in evaluator.species_order})
    path = tmp_path / 'owned.ye3t.json'
    original.export_lammps(path)
    construct = CompiledTaggedCauchyImage.from_dict.__func__
    seen = {}

    def record(cls, payload, compiler_validation='full', *, _consume=False):
        seen['consume'] = _consume
        seen['tree'] = payload['payload']
        return construct(cls, payload, compiler_validation=compiler_validation, _consume=_consume)

    monkeypatch.setattr(CompiledTaggedCauchyImage, 'from_dict', classmethod(record))
    restored = LinearModel.read(path)
    assert seen['consume'] is True
    assert restored._fitted.evaluator.compiled.payload is seen['tree']
    assert restored._fitted.evaluator.compiled.to_dict() == evaluator.compiled.to_dict()

    payload = json.loads(path.read_text())
    payload['compiler_artifact']['payload']['real_schedule_core']['terms'][0]['coefficient'] += .1
    payload['self_hash'] = _payload_hash({key: value for key, value in payload.items() if key != 'self_hash'})
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='hash'):
        LinearModel.read(path)


def test_public_general_read_does_not_reconstruct_couplings(general_descriptor, tmp_path, monkeypatch):
    from ye3t.couplings import tagged_cauchy_general

    evaluator = general_descriptor.metadata['tagged_cauchy_image_evaluator']
    beta = np.linspace(-.03, .02, evaluator.feature_count)
    original = TaggedCauchyImageLinearModel(evaluator,
        {name: beta for name in evaluator.species_order},
        {name: -.1 for name in evaluator.species_order})
    path = tmp_path / 'model.ye3t.json'
    original.export_lammps(path)
    atoms = Atoms('HOH', positions=[[0.,0.,0.], [1.,.2,.1], [.3,1.1,-.2]])
    expected = original.ase_calculator(backend='reference')
    atoms.calc = expected
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()

    def forbidden(*args, **kwargs):
        raise AssertionError('Inference loading must not reconstruct the general compiler proof')

    monkeypatch.setattr(tagged_cauchy_general, '_validate_general', forbidden)
    monkeypatch.setattr(tagged_cauchy_general, '_validate_general_certificate', forbidden)
    restored = LinearModel.read(path)
    atoms.calc = restored.ase_calculator(evaluator='torch')
    assert restored._fitted.evaluator.compiler_validation == 'integrity'
    np.testing.assert_allclose(atoms.get_potential_energy(), energy, atol=1e-12, rtol=0)
    np.testing.assert_allclose(atoms.get_forces(), forces, atol=1e-12, rtol=0)
    payload = json.loads(path.read_text())
    payload['self_hash'] = '0'*64
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='hash'):
        LinearModel.read(path)
