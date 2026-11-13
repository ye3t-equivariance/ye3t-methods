Standardized linear fitting
===========================

The configured workflow uses ``ye3t.YE3TRepresentation``,
``ye3t_methods.Basis`` and ``ye3t_methods.LinearModel``. An extended XYZ file
read by ASE supplies the training structures. All examples expose seven
editable sections: metadata, basis, representation, runtime, model, targets
and validation.

Start with ``examples/quickstart/tagged_fit.py``, ``shell_density_fit.py`` or
``density_fit.py``. Change the training/evaluation paths, species, radial
functions and cutoffs, per-rank inputs, and stored target field names. Keep a
validation set separate from training. The bundled twelve-structure subset
demonstrates execution; it does not establish accuracy on another system.

.. code-block:: python

   from pathlib import Path
   from ase.io import read
   from ye3t import YE3TRepresentation
   from ye3t_methods import Basis, LinearModel

   structures = read(config["metadata"]["training_structures"], index=":")
   representation = YE3TRepresentation.from_config(config["representation"])
   basis = Basis.from_config(config["basis"], representation=representation,
                             runtime=config["runtime"])
   print(basis.catalogue.counts())  # Inspect before coefficient materialization.
   model = LinearModel(basis).fit(structures, config=config)
   output = Path(config["metadata"]["output_path"])
   output.parent.mkdir(parents=True, exist_ok=True)
   saved = model.write(output)
   restored = LinearModel.read(saved)
   atoms = read(config["metadata"]["evaluation_structure"])
   atoms.calc = restored.ase_calculator(evaluator=config["runtime"]["evaluator"])

Stored targets and units
------------------------

Use ASE units: positions and cutoffs in Angstrom, total energies in eV, forces
in eV/Angstrom and stresses in eV per cubic Angstrom. The energy target is the
total structure energy; ``physical_mse`` divides its residual by the atom count
inside the fitting objective. Force targets have shape ``(number_of_atoms, 3)``.
Stress targets have shape ``(6,)`` with ASE Voigt order ``xx, yy, zz, yz, xz, xy``
and use the ASE sign convention, positive for tension.

``targets.energy``, ``targets.forces`` and ``targets.stress`` select the stored
field names. Energy and stress are read from ``Atoms.info`` or stored calculator
results; forces are read from ``Atoms.arrays`` or stored calculator results.
A selected stress field requires an explicit ``model.fit.weights.stress``.
The fitter checks shapes and finite values and performs no unit conversion.
Convert other energy/length units, pressure conventions or virials to these
ASE targets before fitting.

Canonical and physical input limits
-----------------------------------

``representation.uncoupled_factor_inputs.eta_max_per_rank`` limits distinct
non-angular primitive identities within each product. At rank N its maximum
is N. For example, (5,5,9) and (1,1,2) reuse the same abstract equality pattern;
their physical radial/chemical functions remain distinct. Angular l and
retained tag/shell roles remain separate labels. A rank map with eta_max=N
leaves all equality patterns available.

``basis.catalogue.nmax_per_rank`` and ``lmax_per_rank`` select actual physical
input channels. Their radial-index conventions are determined by the configured
radial family. ``retained_max_per_rank`` optionally bounds retained tags or
occupied non-background shell roles; it does not replace the total shell count.
Legacy ``eta_count_per_rank`` retains its historical capacity-hint meaning in
old inputs and artifacts. It is not an alias for eta_max.

Catalogue inspection obtains compiler-owned admissibility/count information
without opening the coefficient cache. Reports distinguish formal counts from
physical-image counts where evaluation relations still need resolution.
Materialized ``basis.labels`` identifies the actual fitted coordinates.
Selected intermediate labels refer to actual canonical subgroup spaces.

``basis.catalogue.chemical_patterns_by_rank`` optionally selects neighbor
chemical multisets before coefficient materialization. Unlisted ranks keep
all chemical combinations within the remaining limits. The new
``multispecies_tagged_fit.py`` example uses exhaustive low-rank chemistry and
selected rank-three through rank-eight content for H/C/O/S/K. Central species
retain separate fitted coefficients. Its companion synthetic data generator
is an installation fixture, not a chemical reference potential.

Fitting and reuse
----------------

The three single-source ridge quickstarts, ``density_fit.py``, ``tagged_fit.py``
and ``shell_density_fit.py``, use ``model.fit.objective="physical_mse"`` and
``coefficient_penalty="training_normalized"``. Energy residuals are per atom,
force/stress losses average over components, and the physical target weights
are visible in the configuration. Scaling uses training rows only; saved
weights are transformed back to the physical compiler coordinates. Species
reference offsets remain unpenalized in the built-in ridge solver.

The shared ``physical_mse`` ridge fitter streams QR statistics. Its persistent regression state
scales with feature count, rather than the total number of force observations;
it does not square the conditioning by forming normal equations. Target-free
geometry rows can be reused across target weights and regularization choices.
Optional supplied linear estimators have their own row-storage and penalty
semantics, described in :doc:`scikit_linear_fit`.

``combined_density_tagged_fit.py`` retains the existing ``source_default``
objective, which is selected when the objective field is omitted. Its ridge
route accumulates normal equations and applies the configured weights to
total-energy and individual force/stress-component squared residuals.
Its coefficient penalty uses the saved compiler coordinates.

``YE3T_CACHE_DIR`` selects the common cache root. Reusable abstract coefficient
blocks and physical geometry rows occupy separate subdirectories and have
different identities. Warm immutable coefficient reuse avoids mathematical
revalidation. Stored arrays retain integrity checks and coordinate versions.
Do not copy a geometry cache between incompatible source definitions.

General tagged production loading uses stored-integrity/schema checks and
does not replay exact coefficient diagnostics. Explicit ``full`` and
``certificate`` modes remain available for development qualification. Native
prepared-model cache version two stores compressed opaque model data, avoiding
repeated JSON-string escaping of the complete export. Immutable native handles
are retained across changed structures. A new source definition still pays
its first coefficient-construction cost.

Deployment and compatibility
----------------------------

Both shell and tagged scalar models save their physical source and compiler
coordinates and reload through ASE. Existing supported ordinary ACE and tagged
linear exports target LAMMPS. Shell-density LAMMPS is deferred. Published tagged
models retain their original coefficient coordinates and deployed evaluator;
new intermediate conventions must not reinterpret their saved weights.

General tagged-image V4 exports require a CPU ML-YE3T executable or an
ABI-matched plugin containing the V4 loader. Older V2/V3-only builds and the
current V4-incompatible Kokkos route cannot execute these exports. The
historical published models retain their supported existing routes. Export
success and native ASE agreement do not replace a LAMMPS execution check.

Ordinary density with ``radial.family="shifted_jacobi"`` resolves to the shared
zero-retained-tag compiler realization and exports through this CPU YE3T route.
Use ``block_policy direct`` for the generated V4 model; ``auto`` requires an
execution portfolio. The five-species example writes a matching LAMMPS input
and type order. An ABI-matched plugin build also needs its plugin loaded first.

The shared numerical coupling improvements are qualified on recorded bounded
inventories. Broader experimental construction cases and the complete paper
performance replay retain separate gates. A working fitting example does not
establish every possible catalogue, device or long-time MD trajectory.
