# Linear fitting with your own structures

Each script exposes its complete editable settings in `cfg_ye3t`. The fit
quickstarts call `basis.catalogue.plan().preflight_counts()` before fitting
and print the physical count status, exact count when available, and upper
bound when the compiler can establish one. A catalogue can have unresolved
physical independence even when its candidate coupling paths are available.
Use `preflight_counts(kind="abstract")` to inspect the formal count.
The fit or descriptor evaluation explicitly requests construction.
`density_fit.py` also exports its fitted ordinary-density model as a YACE
potential for the `ye3t` and `ye3t/kk` LAMMPS pair styles.

## Tagged descriptors and intermediate-content ladders

Start with `tagged_descriptors.py` and `tagged_fit.py` for the complete
pair-plus-density catalogue. Both explicitly use `tag_realization="pooled_distinct"`,
one factor per tag, inclusive background and ordered pooling. They pre-count 414
coordinates across ranks 1-8, with counts 4,43,60,249,10,14,15,19. Independence is
established within each rank. The fit uses physical-MSE, training-normalized
ridge and an unpenalized fitted Ni reference energy.

Use `tagged_star_descriptors.py` to supply explicit tag bindings at ranks 1-4.
Use `tagged_intermediate_ladder.py` to systematically add intermediate Young
and rotation content while holding input channels fixed. Its rank 6 content
contains three `q=0,l=3` and three `q=1,l=3` factors, with three retained tags.
Increasing the block angular cap 1,3,6,9 gives 4,20,32,40 scalar copies with
local Young type `(3)`, or 10,58,108,124 after adding `(2,1)`. The example shows
the editable fields, pre-count, canonical labels and actual retained output.
Core's `examples/tagged_intermediate_ladder.py` shows the count-only procedure.
See `docs/tagged_basis.rst` for the complete-carrier MP ladder and the
distinction between block caps and outer-tree intermediates.

Each retained binding is an ordered tuple of distinct `(atom_index, cell_shift)`
occurrences. These arguments remain explicit during evaluation. A pooled
variant has its own source-image inventory; it cannot reuse a retained count
after summing tag tuples.

`fixed_retained_tagged_fit.py` is a compact synthetic four-atom fit with
explicit two-tag bindings and angular inputs `l=1`. It pre-counts three
independent coordinates, saves and reloads the fitted model, checks the ASE
calculator, and writes a frozen native potential, a versioned atom/image
binding file, and complete CPU and KOKKOS LAMMPS `run 0` inputs. Run the
`.kk.in` input with `-k on g 1 -sf kk`. Its generated atom IDs match the ASE
atom order; supply your own stable IDs and image shifts for a
different system. The synthetic target is a software example, not a fitted
scientific reference potential.

## Multispecies CPU export and mixed-source compatibility

Use `multispecies_tagged_fit.py` for H/C/O/S/K data, or edit its visible species,
catalogue and target fields for another system. It contains the complete
seven-section configuration. Energies are in eV and forces in eV/Angstrom.

Edit `basis.single_factors.radial.bonds` for pair cutoffs. `H-O` also defines
`O-H`; use `directed_bonds` instead for asymmetric center/neighbor settings.
Global `cutoff_A` is the fallback for omitted pairs. The package resolves the
complete table and uses its maximum for neighbor searches. ChebExpCos examples
also expose per-pair `lambda` and `cutoff_width_A`. Shell window centers/widths
are shared in `r / pair_cutoff`, with pair cutoffs exposed separately.

Ranks and angular limits are specified once in `representation`; the physical
catalogue inherits them. `nmax_per_rank` controls physical radial counts,
whereas `eta_max_per_rank` controls repeated-index patterns.

`explicit_catalogue_descriptors.py` shows generated Cu/Ni ranks one through
three plus a Cu-centered rank-four content. Supply aligned `chemical`, `radial`
and `angular` lists in `basis.catalogue.explicit_labels`; `center` selects root
chemistry separately. `generated_ranks=[]` selects only explicit contents.
The example inspects independent counts and compiler-selected intermediates,
then evaluates the actual periodic structure. The existing scalar fit workflow
uses the same Basis and preserves the selected columns on save/load/export.

`ye3t_methods.config.preset_config(kind, species=[...], cutoff_A=...)` returns
an editable seven-section dictionary for `density`, `tagged` or `shell_density`.
Inspect or print it, edit bond cutoffs and rank limits, then pass it to the same
representation/Basis workflow. Presets are independent dictionaries and do not
build coupling coefficients. See `docs/linear_standardization.rst` for explicit
labels, optional multiset variations and supported source combinations.

Use `runtime.evaluator="torch"` with `neighbors="ase"` when native extensions
are unavailable, or `native_cpu` for the faster tagged evaluator. Reload and
scoring follow the same config. Both accept symmetric 3×3 stresses or ASE Voigt
arrays `(xx, yy, zz, yz, xz, xy)` in eV/Angstrom³. To fit stress, supply its
`targets.stress` field name and an explicit `model.fit.weights.stress`.

```bash
export YE3T_TRAINING_DATA=/path/to/training.extxyz
export YE3T_WORKFLOW_ROOT=/path/to/results
python multispecies_tagged_fit.py
```

Copy this file anywhere after installing `ye3t` and `ye3t-methods[examples]`.
The file reads ASE structures, displays an exact independent catalogue count,
fits training-normalized ridge, scores held-out structures, saves/reloads the
model and writes a YE3T LAMMPS potential and input. Change `targets.energy` and
`targets.forces` to the names in your dataset. The demonstration uses an 80/20
file-order split; choose a scientifically appropriate split for real data.
The multispecies example keeps `fit_E0=False`: a fixed-composition trajectory
cannot determine separate elemental offsets. Supply known offsets under
`model.reference_energy.per_species_E0_eV`; enable fitting only when the training
compositions determine the requested offsets independently.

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
These compatibility examples use analytical rules when available and cached exact source
images for other finite selections. Initial counting can therefore construct
source coefficients; the report identifies that work. Evaluation reuses the
selected inventory without rank discovery. Use
`basis.catalogue.repeated_content_summary()` for a coefficient-free structural
preview. Their `basis.tensor_product.source_profile="inclusive_moments"` uses
multiple factors per tag. `"distinct_occurrences"` selects one factor per tag and a fully distinct
background for supported pooled scalar shifted-Jacobi sources.

For ordinary density using the same shifted-Jacobi radial family, replace
`basis.tensor_product` with `{"kind": "density"}`. This is the shared compiler's
zero-retained-tag realization, and exports through the same YE3T CPU pair
style. `gaussian_shell_role_catalogue.py` screens a rank-one-through-four
catalogue and compares independent coordinates with evaluated columns.
Toggle the Gaussian background to compare two retained shells with and
without an unfiltered fixed role.
`shell_density_fit.py` demonstrates shell fitting, saved models and ASE;
fitted scalar shell models can export frozen compiler tables for the LAMMPS
`ye3t` pair style with `model_family canonical_linear`. `sklearn_fit.py` demonstrates an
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
