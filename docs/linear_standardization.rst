Standardized linear fitting
===========================

The configured workflow uses ``ye3t.YE3TRepresentation``,
``ye3t_methods.Basis`` and ``ye3t_methods.LinearModel``. An extended XYZ file
read by ASE supplies the training structures. The linear examples below expose seven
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
   print(basis.catalogue.counts())  # Coefficient-free screening.
   model = LinearModel(basis).fit(structures, config=config)
   output = Path(config["metadata"]["output_path"])
   output.parent.mkdir(parents=True, exist_ok=True)
   saved = model.write(output)
   restored = LinearModel.read(saved)
   atoms = read(config["metadata"]["evaluation_structure"])
   atoms.calc = restored.ase_calculator(evaluator=config["runtime"]["evaluator"])

Planning and construction backends
----------------------------------

``basis.catalogue.plan()`` owns the normalized contents, actions and selected
coordinate convention. Its ``preflight_counts()`` performs integer screening
or reads matching count metadata without opening coefficient arrays. The
returned status is ``exact``, ``bound`` or ``unavailable``. An unresolved
physical image remains visible; a formal multiplicity does not establish the
independence of functions after pooling.

.. code-block:: python

   prepared = basis.catalogue.plan()
   inventory = prepared.preflight_counts()
   print(inventory["status"], inventory["count"], inventory["upper_bound"])

Label inspection is an explicit subsequent stage. Building or fitting consumes
the owned plan and its shared coefficient blocks. Supported physical-image
resolution can be requested separately with ``prepared.resolve_physical_image()``;
it may perform exact preparation. Once accepted, an exact selected scalar image
can seed reusable count metadata for later screening. That metadata identifies
the actual finite selection and does not enlarge its admitted physical span.

``runtime.construction.backend`` accepts ``auto``, ``cpp`` or ``python`` and is
independent of ``runtime.evaluator``. ``auto`` uses compatible installed native
constructors when available and otherwise uses the supported Python path.
Explicit ``cpp`` reports a missing required capability. It does not silently
change backend. Exact discrete coordinate/source preparation and numerical
coefficient evaluation have separate cache and timing boundaries. Saved
coordinates and fitted weights retain their existing convention on reload.

Canonical coefficient layouts
----------------------------

New configured ordinary PACE density bases use canonical normalized coupling
coordinates. An optional ``runtime.construction.coefficient_layout`` accepts
``auto`` (default), ``factorized`` or ``expanded``. It is independent of the
constructor backend, geometric evaluator and scientific basis definition.

``auto`` prefers the qualified factorized path: canonical block coefficient
maps and their outer coupling schedule remain composed during evaluation.
``factorized`` requires that path without first constructing global rows.
``expanded`` requests explicit global coefficient rows for the same canonical
coordinates. Labels, counts, phases, normalization and multiplicity copies are
unchanged. The scalar output remains an atom-by-feature array; covariant output
retains its complete magnetic axis. Catalogue counting constructs no coefficients.

The optional override currently applies to a single ordinary PACE density
component using the Torch evaluator. Other source adapters retain their
qualified ``auto`` paths; an unsupported explicit override names the source
boundary and suggests ``auto``. Use ``torch`` or ``auto`` for ``Basis.create``:
it returns descriptor columns. For a fitted single-element scalar ordinary
PACE density model, ``model.export_lammps(path)`` writes strict YACE and
``model.ase_calculator(evaluator="native_cpu")`` uses the native YACE CPU library
when installed. This supports both canonical layouts. Export lowers the stored
block maps and outer schedule once into the rows required by YACE, including
their phase and fitted weights; it does not reconstruct elementary couplings.
The existing native force kernels consume those rows. Full-M, configured
multispecies, fixed-embedding and other source export restrictions remain
explicit. Existing saved native models retain their coefficients and parameters.

``basis.resolved`` reports current build readiness and the supported evaluator
alternative. ``basis.resolution`` preserves the frozen resolution snapshot used
by saved-model compatibility checks; inspecting readiness does not change it.

Saved models preserve the accepted numerical maps or rows and their conventions.
Reloading binds those data without choosing a new basis or reconstructing
coupling coefficients. Warm evaluation reuses prepared data without repeating
whole-record hashes or coefficient scans. The selected layout is recorded with
the descriptor data, and explicit unsupported requests fail before expansion.

For canonical factorized scalar density, ``basis.create(atoms,
derivatives="summed")`` uses the existing analytic product and source adjoints.
It returns the positive position Jacobian with axes ``[feature, atom, xyz]``.
Descriptor seed batches are chunked to limit their temporary storage; this
does not truncate the catalogue. Full derivatives retain the root-resolved edge
route. Compatible outer schedules and identical local blocks share work while
preserving their original coefficient coordinates. Geometry-derived tensors
are reused only within the current evaluation.

Editable presets
----------------

``ye3t_methods.config.preset_config`` returns an ordinary, detached dictionary
with all seven sections. Its choices are ``density``, ``tagged`` and
``shell_density``. The initial ranks are one through four, with visible
nonuniform radial/angular limits, selected repeated-content partitions and
explicit pair-cutoff entries. The presets do not impose a feature-count cap.
They are starting choices for a model, not fitted hyperparameters.

.. code-block:: python

   from pprint import pprint
   from ye3t_methods.config import preset_config

   config = preset_config("tagged", species=["Cu", "Ni"], cutoff_A=5.0)
   pprint(config)  # Inspect every section before editing or saving it.
   config["basis"]["single_factors"]["radial"]["bonds"]["Cu-Ni"]["cutoff_A"] = 4.6
   config["basis"]["catalogue"]["nmax_per_rank"][2] = 3
   config["representation"]["uncoupled_factor_inputs"]["eta_max_per_rank"][4] = 1
   config["basis"]["tensor_product"]["source_profile"] = "distinct_occurrences"

Construct ``YE3TRepresentation`` and ``Basis`` from the edited dictionary using
the workflow above. Editing a preset does not affect a later factory call.
JSON serialization preserves its meaning; integer rank keys become strings
and resolve to the same request. All presets include energy/force targets and
training-normalized ridge settings. Change those fields and the species energy
offsets for the intended data. A scratch configuration uses the same seven
sections shown in the quickstart files and reaches the same resolver.

``density`` and ``tagged`` start with shifted-Jacobi radial functions;
``shell_density`` starts with two smooth shell windows over the C2 radial
family. The shell windows are dimensionless fractions of each pair cutoff.
Changing the basis kind alone is insufficient to change its radial family or
occupation settings; select that family's preset or edit the visible fields
together. Use ``ye3t_methods.config.preset_config`` for these Methods presets.

Aligned explicit contents and root chemistry
------------------------------------------

``basis.catalogue.explicit_labels`` adds selected complete-factor contents to
the generated catalogue. Each record supplies a central species and aligned
neighbor chemical, radial and angular lists. ``center`` is separate from the
N factors. Chemical names or zero-based indices in the user's configured
species order are accepted. Reordering whole factors leaves the content
unchanged; independently reordering one list changes its channel assignments.

.. code-block:: python

   config = preset_config("tagged", species=["Cu", "Ni"], cutoff_A=5.0)
   config["basis"]["catalogue"]["generated_ranks"] = [1, 2, 3]
   config["basis"]["catalogue"]["explicit_labels"] = [
       {"center": "Cu", "chemical": ["Ni", "Ni", "Cu", "Cu"],
        "radial": [0, 0, 1, 1], "angular": [1, 1, 1, 1],
        "tag_counts": [2]},
   ]
   representation = YE3TRepresentation.from_config(config["representation"])
   basis = Basis.from_config(config["basis"], representation=representation,
                             runtime=config["runtime"])
   print(basis.catalogue.counts())
   print(basis.catalogue.intermediates(center="Cu"))
   values = basis.create(atoms)

The generated ranks cover all configured centers. This added content applies
only to Cu centers. ``generated_ranks=[]`` requests an explicit-only catalogue;
omitting it generates all configured ranks. A rank used only by explicit
contents still needs representation limits and rank-map entries, but its full
chemical/radial grid is not enumerated. Explicit radial indices select actual
functions independently of the generated radial cap. Angular and canonical eta
limits still apply. Duplicate contents and overlapping intermediate selections
are resolved by the compiler. A content can yield several independent features.

Optional per-record ``intermediates`` uses the same ``young_kappa`` and
``block_rotation`` grammar as ``representation.intermediates``. The effective
selection satisfies both the global and local restrictions. The compiler-backed
inspection method reports admissible labels and available physical-image
information. Strict counts report the proved independent inventory or its
bound without source-coefficient preparation.
The number of admissible coupling labels can exceed the independent physical
feature count after pooling. Use ``counts()`` for the latter.

Density and tagged ``counts()`` refuse catalogues with more than 4096 candidate
fixed contents before any coefficient work. Raise the guard with
``runtime.resource_limits.maximum_fixed_contents``; it is a resource setting and
does not change the basis resolution identity.

Set ``variations=True`` on a record only to enumerate different alignments of
its chemical/radial/angular multisets. For example, Cu/Ni with radial indices
0/1 yields Cu-R0/Ni-R1 and Cu-R1/Ni-R0. The default keeps the supplied alignment.
The input helper rejects oversized variation expansions before enumeration.

Scalar shifted-Jacobi density/tagged and formal shell-density configurations
support these root-selected inputs. Shell contents use zero explicit atom tags;
shell occupations remain in ``shell_occupancies_by_rank``. Other existing source
families continue to use their generated or advanced fixed-content interfaces.
Unsupported friendly input combinations raise an explicit error.
Root-selected inputs currently use one scalar basis component. Combining several
basis families in one fitted readout still uses their existing generated inputs.

With explicit labels, ``Basis.create`` exposes the independent root-bound
columns: a column is exactly zero at every other central species. Count reports
give ``by_center`` and ``all_centers``; they do not assume equal counts at every
center. Standardized ``physical_mse`` fitting, including an optional external
linear regressor, uses these selected columns and their regularization metric.
Saved models retain their selection and transform fitted weights once into the
shared runtime coordinates. Root-selected density/tagged columns retain their
compiler occurrence requirements through coordinate conversion, derivatives and
fitting. An absent tagged assignment returns exact zero even when the selected
column is a linear combination of shared coordinates. Native CPU exports group
the readout by these requirements in the versioned v2 readout extension; use a
reader supporting that extension. Unselected exports retain their existing
format. KOKKOS currently rejects the extension pending GPU integration.
Existing models whose selected coordinates have no stored occurrence information
can recover it for direct compiler-coordinate selections; unsupported historical
linear combinations reject explicitly.
The complete runnable example is ``examples/quickstart/explicit_catalogue_descriptors.py``.

Rank maps may also be supplied as aligned lists, in ``representation.ranks``
order. For example ``nmax_per_rank=[3, 2, 1, 2]`` for ranks ``[1, 2, 3, 4]``
resolves identically to its explicit rank map; lengths must match exactly.

Stored targets and units
------------------------

Use ASE units: positions and cutoffs in Angstrom, total energies in eV, forces
in eV/Angstrom and stresses in eV per cubic Angstrom. The energy target is the
total structure energy; ``physical_mse`` divides its residual by the atom count
inside the fitting objective. Force targets have shape ``(number_of_atoms, 3)``.
Stress targets may be symmetric ``(3, 3)`` tensors or ``(6,)`` arrays in ASE
Voigt order ``xx, yy, zz, yz, xz, xy``. Shape detection and matrix-to-Voigt
conversion occur during target preparation. Both use the ASE sign convention,
positive for tension. Unused stress fields do not obstruct energy/force fitting.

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

Set ranks in ``representation.ranks`` and angular limits in
``representation.uncoupled_factor_inputs.l_max_per_rank``. The physical catalogue
inherits both. ``basis.catalogue.nmax_per_rank`` selects radial channels; its
index convention is determined by the radial family. Existing explicit
``catalogue.ranks`` and ``lmax_per_rank`` remain available for component-specific
subsets within these representation limits. An excess angular limit raises an
error before compilation for canonical ``eta_max_per_rank`` inputs.
``retained_max_per_rank`` optionally bounds retained tags or
occupied non-background shell roles; it does not replace the total shell count.
Legacy ``eta_count_per_rank`` retains its historical capacity-hint meaning in
old inputs and artifacts, including the reported expansion of legacy angular
hints. It is not an alias for eta_max. Updated quickstarts use eta_max and the
single authoritative angular setting.

Input resolution and ``basis.catalogue.repeated_content_summary()`` inspect
source settings without coupled-coefficient construction. Exact catalogue
counts distinguish direct multiplicity formulas from source-image preparation.
For pooled tagged selections without a direct rule, a cold exact count can
prepare source coefficients; its report exposes
``coefficient_materialization_performed`` and the independent inventory.
Warm requests reuse the saved inventory. General coefficient-free screening
for arbitrary pooled selections is not provided by this input convenience.
Materialized ``basis.labels`` identifies the actual fitted coordinates.
Selected intermediate labels refer to actual canonical subgroup spaces.

``basis.catalogue.chemical_patterns_by_rank`` optionally selects neighbor
chemical multisets before coefficient materialization. Unlisted ranks keep
all chemical combinations within the remaining limits. The new
``multispecies_tagged_fit.py`` example uses exhaustive low-rank chemistry and
selected rank-three through rank-eight content for H/C/O/S/K. Central species
retain separate fitted coefficients. Its companion synthetic data generator
is an installation fixture, not a chemical reference potential.

Bond-dependent radial settings
------------------------------

``basis.single_factors.radial.bonds`` provides symmetric species-pair settings.
An ``H-O`` entry also supplies ``O-H``. For distinct center-to-neighbor settings,
use ``directed_bonds`` instead; the two fields cannot be combined. Global radial
parameters remain optional defaults for omitted pair fields. With no pair table,
the global-only input remains supported. A fully specified pair table needs no
global defaults. Unknown species, misspelled fields, conflicting symmetric
entries and invalid radii fail during resolution.

For example, the radial section of an ordinary-density ChebExpCos input is:

.. code-block:: python

   "radial": {
       "family": "pace_chebexp_cos",
       "cutoff_A": 5.0, "cutoff_width_A": 0.3, "lambda": 0.8,
       "bonds": {
           "H-H": {"cutoff_A": 3.0, "lambda": 0.7},
           "H-O": {"cutoff_A": 4.0, "lambda": 1.0},
           "O-O": {"cutoff_A": 5.0, "cutoff_width_A": 0.4, "lambda": 0.9},
       },
   }

These are editable illustration values, not optimized chemical parameters.
Shifted-Jacobi tagged/density and shell-density sources accept pair cutoffs;
ChebExpCos additionally accepts pair-specific ``lambda`` and ``cutoff_width_A``.
Neighbor search uses the maximum resolved pair cutoff. Pair parameters remain
attached to physical species when an embedding is used. They are saved with the
model and enter physical-cache identities; abstract coupling tables remain
reusable across radial choices.

Shell window centers and widths remain shared in the dimensionless coordinate
``r / pair_cutoff``. Their physical distances consequently scale with the pair
cutoff. Pair-specific window shapes are not supported by this scalar interface;
unsupported overrides raise errors. Shell settings and their normalized source
plan remain visible in the radial configuration.

The tagged multispecies quickstart supports ``runtime.evaluator="native_cpu"``
or ``"torch"`` with ``neighbors="ase"`` through fitting, scoring and reload.
Torch evaluation does not require the tagged native library. Shell evaluation
uses its existing ``auto``/``native``/``torch`` choices. Multispecies ChebExpCos
uses Torch; unsupported native configurations fail explicitly.

Fitting and reuse
----------------

The three single-source ridge quickstarts, ``density_fit.py``, ``tagged_fit.py``
and ``shell_density_fit.py``, use ``model.fit.objective="physical_mse"`` and
``coefficient_penalty="training_normalized"``. Energy residuals are per atom,
force/stress losses average over components, and the physical target weights
are visible in the configuration. Scaling uses training rows only; saved
weights are transformed back to the physical compiler coordinates. Species
reference offsets remain unpenalized in the built-in ridge solver.

``model.fit.weight_keys`` optionally names per-structure factors stored in
``atoms.info``, for example ``{"energy": "w_E", "forces": "w_F", "stress": "w_S"}``.
Each factor multiplies the corresponding ``model.fit.weights`` value for that
structure, in the fitting rows and in the training-normalized penalty rows.
A zero factor removes that quantity for the structure, so a structure without a
stress label needs a zero stress factor; a missing label with a positive factor
is an error. Fit metadata records the keys and the number of structures that
enter each target. ``LinearModel.score(..., missing_targets="skip")`` scores each
target only on structures carrying its label and reports the structure counts.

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

General tagged production loading checks saved compiler integrity and format
once, then shares an owned read-only record through its internal consumers.
Exact coefficient diagnostics run only in explicit ``full`` and ``certificate``
modes. Native prepared-model cache version three uses the accepted compiler,
source and schedule identities plus the current fitted readout. It stores
compressed opaque model data, avoiding repeated JSON-string escaping of the
complete export or hashing unchanged coefficients when weights change. Native model data are
reused across changed structures; shared scratch workspaces are protected by
their existing locks. A new source definition still pays its first
coefficient-construction cost.

The native atomistic evaluator consumes the stored numerical schedule directly.
Torch polynomial tables are created only if the Torch polynomial route is used,
and its derivative table is created only when derivatives are requested.
Scikit-learn is imported when a selected fitting method needs it. Passing an
accepted compiler object reuses it directly, and its numerical schedule shares
the compiler-owned coefficient tables. Nested writes to accepted records are
rejected immediately. ``to_dict()`` returns a separate editable tree; loading
that tree creates a new checked record. Existing saved model formats and
coefficient coordinates are unchanged. A fresh
process still loads its libraries, metadata and native model, so a populated
coefficient cache does not imply zero startup cost or a fixed process memory
bound.

Empty tagged assignments
------------------------

Tagged coordinates retain their distinct-tag requirements in the compiler
catalogue. A valid coordinate can nevertheless have no assignments in a
particular environment: two H tags require two H occurrences inside the actual
center--H cutoff. Occurrences distinguish periodic images of the same atom.
Several factors assigned to one tag still require only one occurrence.

The compiled object supplies a compact, cached occurrence inventory. Torch and
native CPU evaluation use it to return exactly zero values and position/strain
derivatives when every contributing assignment is absent. This is a discrete
support test, independent of radial values or feature magnitude. Genuine small
features remain intact. Pooled factors may share occurrences with tags, so rank
is not used as a distinct-neighbor requirement. Coordinates combining several
constructions retain their alternative requirements separately.

Requirements are prepared once and cached with the source. Geometry evaluation
counts eligible occurrences once per center and species; it does not revalidate
coupling paths. Counts cannot be fixed at basis construction because atoms can
cross pair cutoffs. A neighbor list with a skin can remain unchanged during
such a crossing. Reuse of counts must therefore track actual cutoff membership,
not just neighbor-list rebuilds. Repeated requirement vectors share runtime
storage. These are source requirements, not extra learned channels or metadata
to copy onto every hidden state.

This correction preserves valid feature labels, coefficients and the chosen
regression penalty. Training-only scaling remains an optional conditioning and
regularization choice; it is not responsible for enforcing these exact zeros.
Other cancellations in populated environments can still have floating-point
roundoff. The guard does not classify every small value as an exact zero.

Existing V3/V4 artifacts loaded through the Python model interface receive the
derived inventory without changing their coefficient coordinates. Re-export
them and rebuild the native library/plugin to use the correction outside
Python. Loading an old JSON directly with a native executable retains that
file's older behavior. The extended source certificate causes older native
readers to reject corrected exports instead of ignoring the new requirement.
Current Kokkos evaluation rejects this extension; use the CPU evaluator for
corrected exports. Historical V2 evaluator behavior remains unchanged.

The shared retained-tag source also supports
``chebyshev_c2_origin_regular_v1`` with exact product algebra and a C2 cutoff
envelope. Focused tests cover both reference and native polynomial execution,
empty-support values and first/second derivatives, and populated controls.
The compact pooled tagged linear fitting/export adapter currently still
requires shifted Jacobi. Enabling Chebyshev in that adapter requires carrying
its existing source definition through configuration, saved source plans and
native export; changing only the radial family string is insufficient.
Chebyshev C2 and PACE ChebExpCos are different radial families.

.. _linear-cheb-c2:

Deferred integration: LINEAR-CHEB-C2
-----------------------------------

Status: deferred by the user on 2026-11-13 so canonical coefficient remediation
and standardization can finish first. The interrupted integration step performed
inspection only. Existing Chebyshev retained-source tests do not establish
support in the pooled tagged linear quickstart or its LAMMPS export.

The implementation must reuse the existing Chebyshev C2 radial/product algebra
and shared rotation/permutation couplings. Required work:

* **YE3T:** propagate the source family through ``_general_request``,
  ``_general_payload``, source inventory validation and cache identities in
  ``couplings/tagged_cauchy_general.py``. Preserve existing Jacobi coordinates
  and artifact identities wherever their content is unchanged.
* **YE3T Methods:** connect the existing family through standardized config,
  pooled tagged descriptor construction, source plans, analytic derivatives,
  fitting, save/load, and the native CPU reader/evaluator. Update the editable
  multispecies tagged quickstart and document the available family choices.
* **YE3T LAMMPS:** propagate the qualified native source-plan reader and radial
  evaluator changes, preserving licenses and historical tagged-model behavior.
  Execute the exported model; successful serialization alone is insufficient.

Acceptance requires independent two-/four-factor product checks, valid and
empty supports, tiny genuine nonzero features, pair cutoffs and periodic
images, force/stress derivatives, dictionary/serialized config agreement,
fit/reload, cache separation between families, and actual native/LAMMPS
energy-force agreement. Protect existing Jacobi predictions and fast-path
performance with matched measurements. Preserve the compact occurrence
inventory; do not copy it onto learned hidden states.

No new rotation/permutation constructor is required. PACE ChebExpCos and
unqualified GPU deployment are separate items. Search ``LINEAR-CHEB-C2`` in
the three repositories for the implementation entry points.

Deployment and compatibility
----------------------------

Both shell and tagged scalar models save their physical source and compiler
coordinates and reload through ASE. Existing supported ordinary ACE and tagged
linear exports target LAMMPS. Shell-density LAMMPS is deferred. Published tagged
models retain their original coefficient coordinates and deployed evaluator;
new intermediate conventions must not reinterpret their saved weights.

New normalized role/path coefficients use the shared canonical split convention
``canonical_split_role_paired_angular_paths_v2``. Saved normalized-path version-1
arrays retain their own coordinates during loading. The representation planner
supplies actual intermediate subgroup labels before materialization. Application
code must consume those labels and arrays together, rather than substitute newly
constructed coefficients under an older model's weights. The independent global
coefficient cache is shared across physical bindings; changed atomic structures
do not invalidate immutable abstract maps.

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
