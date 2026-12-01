"""V5 rows consume the shared physical objective, ridge metric and offsets."""

import json
import numpy as np
import pytest
from ase import Atoms
from ye3t import YE3TRepresentation, couplings
from ye3t_methods import Basis, LinearModel


def configuration(mode, selected=False):
    catalogue = {"nmax_per_rank": {2: 1}, "source_block_partitions_by_rank": {2: [[2], [1, 1]]}}
    if selected:
        catalogue.update(generated_ranks=[], explicit_labels=[
            {"center": species, "chemical": [species]*2, "radial": [0]*2,
             "angular": [0]*2, "tag_counts": [1]} for species in ("H", "He")])
    return {
        "metadata": {"schema": "ye3t_config_v1", "name": "v5_physical_rows", "status": "experimental"},
        "representation": {"group": "O3", "ranks": [2],
            "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
            "factorization": "cauchy", "subspace": "full",
            "uncoupled_factor_inputs": {"eta_max_per_rank": {2: 2}, "l_max_per_rank": {2: 0}},
            "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}},
            "source_sectors": {"young_lambda": "symmetric_only", "L": [0]}},
        "basis": {"single_factors": {"species": ["H", "He"],
            "radial": {"family": "shifted_jacobi", "cutoff_A": 3.}, "chemical": {"kind": "explicit"}},
            "tensor_product": {"kind": "tagged", "tag_realization": mode,
                "background_policy": "inclusive", "pooling_normalization": "ordered",
                "tag_counts_per_rank": {2: [1] if mode == "retained" else [0, 2]}}, "catalogue": catalogue},
        "runtime": {"evaluator": "reference", "neighbors": "ase", "cache": {"mode": "off"},
                    "device": "cpu", "dtype": "float64"},
        "model": {"kind": "linear", "output": {"scope": "total_energy"},
            "fit": {"solver": "ridge", "objective": "physical_mse", "alpha": .025,
                "weights": {"energy": .7, "forces": 1.2},
                "coefficient_penalty": "training_normalized",
                "normalization_weights": {"energy": .4, "forces": .8, "stress": 0.},
                "weight_keys": {"energy": "energy_factor", "forces": "force_factor"}},
            "reference_energy": {"per_species_E0_eV": {"H": .13, "He": -.17}, "fit_E0": True}},
        "targets": {"energy": "energy", "forces": "forces", "stress": None},
        "validation": {"checks": []}}


def public_rows(basis, atoms, bindings, selected):
    values, jacobian = basis.create(atoms, bindings=bindings, derivatives=True)
    masks = ([np.ones(len(atoms), bool)] if selected else
             [np.asarray(atoms.get_chemical_symbols()) == species for species in basis.elements])
    width = len(basis.labels)
    return (np.concatenate([values[mask].sum(0) for mask in masks]),
            np.concatenate([-jacobian[mask].sum(0).reshape(width, -1).T for mask in masks], axis=1))


@pytest.mark.parametrize("mode,selected", [("pooled_distinct", False), ("retained", False), ("retained", True)])
def test_v5_shared_normalized_physical_ridge_and_fitted_offsets(mode, selected, tmp_path, monkeypatch):
    cfg = configuration(mode, selected)
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    words = [("H", "H", "He"), ("H", "He", "He"), ("H", "H", "He", "He"), ("H", "H", "H", "He", "He")]
    coordinates = np.array([[0, 0, 0], [.8, .1, .2], [-.3, 1.1, .1], [.2, -.2, 1.2], [-.7, -.4, .3]])
    frames, supplied, designs = [], [], []
    initial_offsets = np.array([.13, -.17])
    for index, word in enumerate(words):
        atoms = Atoms(word, positions=coordinates[:len(word)]*(1+.025*index))
        bound = None
        if mode == "retained":
            chosen = {}
            for center, species in enumerate(word):
                candidates = [atom for atom, other in enumerate(word) if atom != center and other == species]
                if not candidates:
                    candidates = [atom for atom in range(len(word)) if atom != center]
                chosen[center] = ((candidates[index % len(candidates)], (0, 0, 0)),)
            bound = {1: chosen}
        energy, forces = public_rows(basis, atoms, bound, selected)
        teacher = np.linspace(-.025, .035, len(energy))
        composition = np.array([word.count(species) for species in basis.elements], float)
        atoms.info.update(energy=float(energy @ teacher + composition @ [-.5, .8] + .01*np.sin(index)),
                          energy_factor=.8+.2*index, force_factor=1.3-.1*index)
        atoms.arrays["forces"] = (forces @ teacher + .003*np.cos(np.arange(3*len(word))+index)).reshape(-1, 3)
        frames.append(atoms)
        supplied.append(bound)
        designs.append((energy, forces, composition))
    feature_count = designs[0][0].size
    rows, targets = [], []
    penalty_squared = np.zeros(feature_count)
    for atoms, (energy, forces, composition) in zip(frames, designs):
        atom_count = len(atoms)
        energy_design = np.r_[energy, composition][None, :] / atom_count
        force_design = np.column_stack((forces, np.zeros((3*atom_count, 2))))
        energy_target = (atoms.info["energy"]-composition @ initial_offsets)/atom_count
        rows.extend([np.sqrt(.7*atoms.info["energy_factor"]) * energy_design,
                     np.sqrt(1.2*atoms.info["force_factor"]/(3*atom_count)) * force_design])
        targets.extend([np.array([np.sqrt(.7*atoms.info["energy_factor"])*energy_target]),
                        np.sqrt(1.2*atoms.info["force_factor"]/(3*atom_count))*atoms.arrays["forces"].reshape(-1)])
        penalty_squared += .4*atoms.info["energy_factor"]*(energy/atom_count)**2
        penalty_squared += .8*atoms.info["force_factor"]/(3*atom_count)*np.sum(forces**2, axis=0)
    penalty_scales = np.sqrt(penalty_squared/len(frames))
    penalty = np.column_stack((np.diag(penalty_scales), np.zeros((feature_count, 2))))
    augmented = np.vstack((np.concatenate(rows)/np.sqrt(len(frames)), np.sqrt(.025)*penalty))
    target = np.r_[np.concatenate(targets)/np.sqrt(len(frames)), np.zeros(feature_count)]
    expected = np.linalg.lstsq(augmented, target, rcond=None)[0]
    bindings = supplied if mode == "retained" else None
    model = LinearModel(basis).fit(frames, config=cfg, bindings=bindings)
    np.testing.assert_allclose(model._fitted["beta"], expected[:feature_count], rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose([model.reference_energies[species] for species in basis.elements],
                               initial_offsets+expected[feature_count:], rtol=2e-9, atol=2e-10)
    metadata = model._fitted["fit_metadata"]
    assert metadata["numerical_solver"] == "streamed_augmented_qr"
    assert metadata["fit_E0"] is True
    np.testing.assert_allclose(metadata["coefficient_penalty_scales"], penalty_scales, rtol=1e-12, atol=1e-12)
    for atoms, bound, (energy, forces, composition) in zip(frames, supplied, designs):
        prediction = model.predict(atoms, bindings=bound)
        np.testing.assert_allclose(prediction["energy"], energy @ expected[:feature_count] + composition @ (initial_offsets+expected[feature_count:]), rtol=2e-9, atol=2e-10)
        np.testing.assert_allclose(prediction["forces"].reshape(-1), forces @ expected[:feature_count], rtol=2e-9, atol=2e-10)
    path = model.write(tmp_path / "physical.ye3t.json")
    def forbidden(*args, **kwargs):
        raise AssertionError("Saved physical fitting replay must not reconstruct coefficients.")
    monkeypatch.setattr(couplings, "compile", forbidden)
    restored = LinearModel.read(path)
    np.testing.assert_array_equal(restored.predict(frames[0], bindings=supplied[0])["forces"],
                                  model.predict(frames[0], bindings=supplied[0])["forces"])
    assert restored.reference_energies == model.reference_energies
    native = json.loads(restored.export_lammps(tmp_path / "native.json").read_text())
    assert native["source_kind"] == "tagged_star"
    assert native["coordinate_ids"] == [label.identity for label in restored.labels]
    if selected:
        assert native["readout_scope"] == "center_selected_shared"
        np.testing.assert_array_equal(native["beta"][0], restored._fitted["beta"])
    else:
        assert native["readout_scope"] == "per_species"
        np.testing.assert_array_equal(np.asarray(native["beta"]).reshape(-1),
                                      restored._fitted["beta"])


@pytest.mark.parametrize("invalid", ["bindings", "composition"])
def test_v5_shared_fitter_preserves_binding_and_offset_checks(invalid):
    cfg = configuration("retained")
    cfg["model"]["fit"].update(weights={"energy": 1., "forces": 0.},
                              normalization_weights={"energy": 1., "forces": 0., "stress": 0.})
    cfg["model"]["fit"].pop("weight_keys")
    cfg["targets"]["forces"] = None
    basis = Basis.from_config(cfg["basis"], representation=YE3TRepresentation.from_config(cfg["representation"]), runtime=cfg["runtime"])
    frames = [Atoms("HHeH", positions=np.array([[0, 0, 0], [.8, .1, 0], [-.3, 1.1, .2]])*scale)
              for scale in (1., 1.05)]
    for index, atoms in enumerate(frames):
        atoms.info["energy"] = float(index)
    bound = {1: {0: ((2, (0, 0, 0)),), 1: ((0, (0, 0, 0)),), 2: ((0, (0, 0, 0)),)}}
    supplied = [bound] if invalid == "bindings" else [bound, bound]
    message = "one mapping per structure" if invalid == "bindings" else "independent species compositions"
    with pytest.raises(ValueError, match=message):
        LinearModel(basis).fit(frames, config=cfg, bindings=supplied)
