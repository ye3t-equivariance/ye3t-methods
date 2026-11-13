# Linear fitting with your own structures

Use `multispecies_tagged_fit.py` for H/C/O/S/K data, or edit its visible species,
catalogue and target fields for another system. It contains the complete
seven-section configuration. Energies are in eV and forces in eV/Angstrom.

```bash
export YE3T_TRAINING_DATA=/path/to/training.extxyz
export YE3T_WORKFLOW_ROOT=/path/to/results
python multispecies_tagged_fit.py
```

Copy this file anywhere after installing `ye3t` and `ye3t-methods[examples]`.
The file reads ASE structures, displays a coefficient-free catalogue preview,
fits training-normalized ridge, scores held-out structures, saves/reloads the
model and writes a YE3T LAMMPS potential and input. Change `targets.energy` and
`targets.forces` to the names in your dataset. The demonstration uses an 80/20
file-order split; choose a scientifically appropriate split for real data.

For an installation test without reference data:

```bash
export YE3T_TRAINING_DATA=/path/to/synthetic.extxyz
python multispecies_dummy_data.py
python multispecies_tagged_fit.py
```

The synthetic Lennard-Jones fixture tests software integration only. It is not
a reference potential for water, salts, sulfates or DMSO.

The catalogue includes every chemical combination through rank two within its
visible radial/angular limits. `basis.catalogue.chemical_patterns_by_rank`
selects neighbor chemical multisets at ranks three through eight. Each list
has length equal to its rank. Unspecified ranks include all chemical choices;
all configured central species receive independent coefficients. Selection
occurs in the shared compiler before coefficient materialization.
`eta_max_per_rank` limits distinct non-angular identities in a product; it does
not cap the total physical species/radial dictionary. Preview raw multiplicities
are before physical-image reduction and can exceed the final descriptor count.

For ordinary density using the same shifted-Jacobi radial family, replace
`basis.tensor_product` with `{"kind": "density"}`. This is the shared compiler's
zero-retained-tag realization, and exports through the same YE3T CPU pair
style. `shell_density_fit.py` demonstrates shell fitting, saved models and ASE;
shell LAMMPS deployment remains unavailable. `sklearn_fit.py` demonstrates an
optional supplied linear scikit-learn estimator.

LAMMPS needs a CPU ML-YE3T build supporting V4 tagged-Cauchy artifacts. A plugin
build additionally needs `plugin load /path/to/ye3tplugin.so` before the generated
input. Use the generated `block_policy direct`; automatic portfolio execution
requires a separately compiled execution portfolio. Legacy and Kokkos loaders
do not accept the general V4 format. Run `lmp -in in.ye3t` in the output directory.

Fresh construction materializes the selected coefficients once. Later builds
reuse the common YE3T cache (default user cache; override with `YE3T_CACHE_DIR`).
Production general-tagged loading checks stored identity and schema without
replaying exact coefficient proofs. Explicit full/certificate diagnostics remain
available. Reinstall after native-source changes: an old shared library in an
editable checkout does not acquire the new loader implementation automatically.
