Tagged physical-image basis
===========================

Explicit V5 source realizations
-------------------------------

New V5 catalogues default to ``basis.catalogue.angular_basis_backend`` equal to
``normalized_cg_paths_v2``, the canonical adjacent-pair/odd-carry outer tree.
Explicit ``normalized_cg_paths_v1`` remains available for the historical tree.
The two versions preserve the local normalized block convention and independent
counts. Model loading reads the actual version from embedded coefficient maps
before resolving an omitted config selector; fitted weights stay unchanged.
``basis.cauchy_compiler_request()`` is available before and after materialization.

New workflows select ``basis.tensor_product.tag_realization`` explicitly:
``retained`` evaluates the supplied ordered tuple of distinct atom/image
occurrences; ``pooled_distinct`` sums injective tag assignments;
``pooled_all_assignments`` uses the compiler's ordinary-density equivalent.
The latter accepts inclusive background only. ``background_policy`` defaults
to ``inclusive`` and ``pooling_normalization`` defaults to ``ordered``.
Each explicit tag supplies one primitive factor. Historical configs without
``tag_realization`` retain their saved meanings.
Pooled independent image coordinates use the compiler's canonical normalized
maps. Their analytical source lift records the relation to sums of retained
coordinates; individual columns can therefore have different normalization.
Readout conversion must use that compiler map.

For a retained source, supply ``bindings={s: {center: occurrences}}`` to
``Basis.create``. Here ``s`` is the tag count and each ordered occurrence is
``(atom_index, (shift_x, shift_y, shift_z))``. Distinct images of one base atom
are distinct occurrences. Missing centers produce exact zero rows; the
adapter never supplies a tuple for a missing center. Zero tags require no
binding. Pooled modes accept no retained binding. ``create_many`` and
``LinearModel.fit`` accept one binding mapping per structure;
``LinearModel.predict`` accepts the mapping for that structure. An ASE
calculator can retain an explicit mapping through ``bindings=``.

``representation.source_sectors`` selects the complete active tag carriers.
For scalar energy fitting select ``young_lambda="symmetric_only", L=[0]``.
General descriptor evaluation preserves all compiler-packed tableau and
magnetic components. Total-energy fitting rejects nontrivial tag outputs and
nonzero angular momentum. ``SO3`` applies no parity filter; existing ``O3``
requests retain their parity selection. Independent counts refer to each
primitive rank. Unsupported physical-image counts stop normal compilation
and fitting without numerical rank discovery.

The explicit source route supports CPU reference/native evaluation. Configured
``model.fit.objective="physical_mse"`` uses the shared streamed ridge fitter,
including training-only normalized coefficient penalties and fitted unpenalized
species reference energies. A fit of separate species offsets requires
independent training compositions. The direct ``source_default`` ridge route
uses fixed reference energies. Embedded model artifacts retain the compiled source
blocks and replay without constructing their coefficients. See
``examples/quickstart/tagged_star_descriptors.py`` for a visible rank-one-to-four
configuration and explicit occurrence arguments.
Force design rows differentiate each compiler block separately. Linear
prediction contracts the fitted weights with the scalar outputs before one
combined position/strain derivative, reusing the same compiled maps.
``evaluator="auto"`` chooses the installed Core native CPU runtime when
available and otherwise uses reference execution. Planning does not load or
build the runtime. Fitted scalar V5 models export frozen compiler tables with
``model.export_lammps("model.native.json")``. The LAMMPS
``pair_style ye3t model_family canonical_linear`` route evaluates pooled
sources directly. Retained sources additionally require an explicit versioned
atom/image binding file through the pair style's ``bindings`` keyword. ACE's
carrier-graph workflow supports V5 sources; standalone ACE linear basis
construction directs these explicit modes to the Methods public workflow.

Pooled and retained quickstarts
------------------------------

``examples/quickstart/tagged_descriptors.py`` and ``tagged_fit.py`` use the
complete V5 pair-plus-density image: one factor per tag, ordered distinct-tag
pooling, inclusive background, zero tags at rank 1 and zero/two tags at higher
ranks. The radial counts 4,3,2,2,1,1,1,1 and angular caps 0,4,2,2,1,1,1,1 give
414 coordinates, with per-rank counts 4,43,60,249,10,14,15,19. Pre-counting
requires neither coupling coefficients nor source-image factorization.
The fit preserves its physical energy/force objective, training-normalized
ridge penalty and learned species reference energy. The summed inventory
carries no additional cross-rank independence claim.

``tagged_star_descriptors.py`` supplies explicit tag bindings at ranks 1-4.
``tagged_intermediate_ladder.py`` demonstrates systematic intermediate
selection at rank 6 with positive primitive angular degree3. It fixes two
radial channels with repeated-channel sizes ``[3,3]``, three retained tags,
inclusive background and a scalar/trivial-tag output. Increasing
``representation.intermediates.block_rotation.Lambda_block_max_per_rank[6]``
through 1,3,6,9 gives 4,20,32,40 copies with local ``kappa=(3)``. Adding
``(2,1)`` under ``young_kappa.by_block_size[3]`` gives 10,58,108,124 copies.
The selected canonical coordinates form nested sets before materialization.
The example calls the same plan for its count and labels, then evaluates
exactly those coordinates using ``bindings=``.

This angular bound applies to repeated-channel blocks. Retain primitive
channels, background and output sectors while comparing rungs; vary primitive
angular bandwidth in a separate ablation. For MP source inventories with all
tag types and ``L=0,1,2``, the three local Young rungs ``(3)``, plus ``(2,1)``,
plus ``(1,1,1)`` give 114,988,1176 multiplets at angular cap 3. Preserve every
tableau and magnetic component of the selected carriers. Core's
``examples/tagged_intermediate_ladder.py`` demonstrates the count-only
procedure; the Methods example evaluates scalar coordinates with retained tags.

The compatibility export and mixed-radial examples below use their explicitly
configured source families. Their source choices and export formats are
separate from these V5 quickstarts.

The tagged route keeps explicitly selected neighbor roles through coupling
and constructs globally invariant scalar coordinates. For a configured linear
fit, use ``ye3t.YE3TRepresentation`` with ``Basis.from_config`` and
``LinearModel``. The direct ``Basis(source="tagged_cauchy_image")`` constructor
and ``YE3TRepresentation.tagged_cauchy_image()`` descriptor-first route support
specialized catalogue inspection and compatible models.

What the basis distinguishes
----------------------------

``N`` is tensor-product order and ``s`` is the number of ordered tags. A tag
permutation, a permutation of formal tensor positions, and a relabeling of
physical neighbor atoms are different operations. Intermediate tag and role
Young sectors may be nontrivial, while the final energy coordinate is scalar
and globally invariant. Coupling paths and coefficients come from ``ye3t``;
the application does not enumerate them independently.
The explicit tag positions use distinct ordered neighbor occurrences. The
remaining density factors are inclusive: they may use a tagged neighbor or
reuse a neighbor used by another density factor. The compiler's collision
reduction determines the multiplicity weights in this physical image.
Summing over physical tag tuples requires a globally trivial tag output; an
overall tag-odd coordinate vanishes. The compact fitted route here is scalar.
The exact selected full-``M`` physical-image basis and a per-atom linear fit
are available for the CPU reference route with ``L>0`` below. Symmetry tests
currently cover ``L=1,2,3``.

For compatibility configurations without ``tag_realization``,
``basis.tensor_product.source_profile`` selects the depth-one scalar source.
``"inclusive_moments"`` is the compatibility default: several factors
may share one tag and background density products allow repeated occurrences.
``"distinct_occurrences"`` assigns one factor to each tag and requires all
remaining factors to use distinct occurrences, also distinct from the tags.
The compatibility names ``"B"`` and ``"A"`` select these same sources.
The distinct-occurrence option currently supports pooled scalar shifted-Jacobi
sources. Choosing it changes the physical functions; saved models retain
their original source and fitted coordinates.

Retained role selections use ``basis.catalogue.role_block_partitions_by_rank``.
For a rank-four two-tag catalogue, the inclusive profile can select the
occupancy orbit ``(2, 1; 1)`` and ``(1, 2; 1)``, where the last entry
is the fixed background:

.. code-block:: python

   config["basis"]["tensor_product"]["source_profile"] = "inclusive_moments"
   config["basis"]["tensor_product"]["tag_counts_per_rank"][4] = [2]
   config["basis"]["catalogue"]["role_block_partitions_by_rank"] = {4: [[2, 1]]}

The distinct-occurrence profile requires one factor per tag. With the same
two-tag budget at rank four, select two singletons and two background factors:

.. code-block:: python

   config["basis"]["tensor_product"]["source_profile"] = "distinct_occurrences"
   config["basis"]["tensor_product"]["tag_counts_per_rank"][4] = [2]
   config["basis"]["catalogue"]["role_block_partitions_by_rank"] = {4: [[1, 1]]}

Only rank four receives an explicit role partition. In the distinct profile,
the two background factors also use distinct atom occurrences.

``basis.catalogue.counts()`` performs coefficient-free screening before the
descriptor evaluator is built. It reports an exact count when a proved
whole-selection rule or accepted count certificate applies; other physical
images remain bounds or unavailable with a specific reason. Explicitly request
supported exact preparation with
``basis.catalogue.plan().resolve_physical_image()``. Finite selected unions can
use an exact source-image Hermitian LDL calculation in independent
species/radial/angular moment coordinates during this operation.
It includes overlaps between ranks and retains original selected functions,
with exact relations for the dependent candidates examined. A configured
feature cap defines a selected independent prefix; its count is not a claim
about the uncapped catalogue. This initial planning work can require source
coefficients, reported by ``coefficient_materialization_performed``. The
inventory and relations are cached, and evaluation performs no rank discovery.
Later screening reuses the count metadata; independent label inspection reuses
the same selected coordinate IDs. ``intermediates(kind="abstract")`` inspects
candidate paths without initiating source preparation, while
``kind="independent_physical"`` requires a qualified image.
``basis.catalogue.repeated_content_summary()`` reports input content counts.
Resource limits produce an explicit error when exact preparation cannot
complete within the configured bounds.

A partial role selection can return a bound during strict screening. For a
supported finite pooled image, inspect the prepared count and its independent
labels through the same plan:

.. code-block:: python

   plan = basis.catalogue.plan()
   screening = plan.preflight_counts()
   if screening["status"] != "exact":
       plan.resolve_physical_image()
   independent = plan.preflight_counts()
   labels = tuple(plan.iter_labels(kind="independent_physical"))

For a new scalar fit, use the explicit V5 realization in
``examples/quickstart/tagged_fit.py`` described above. Compatibility catalogues
can select input angular words using ``basis.catalogue.angular_patterns_by_rank``.
The field accepts a nonempty list
of unique rank-length patterns for every selected rank, with angular degrees
within that rank's ``lmax_per_rank``. It currently applies to scalar tagged
bases only. Omitting it asks the compiler for every permitted pattern up to
the angular cap and can change the fitted column set. Explicit V5 workflows use
Core's native execution-plan runtime for ``native_cpu``; compatibility models
can require the tagged C ABI library associated with their export format.

``examples/long/tagged_fit_large.py`` uses a compatibility catalogue with 691 independent
features with additional high-rank radial channels and a rank-four
``(2,2,2,2)`` angular pattern. It uses the same public workflow and includes a
complete fit/save/reload test. Allow substantial initial compilation time.
The full workflow exceeded 10 GiB of process memory in the development check;
the saved JSON model is approximately 256 MiB.

For the tested homogeneous two-tag case, ``N=4``, input ``l=1``, and
``s=2``, the compiler includes a nontrivial tag sector
``tag_kappa=(1,1)`` with a ``role_kappa=(2,1,1)`` companion. The compiler
maps selected raw opportunities into the exact physical image and removes
source identities before it exposes fitted columns. A public column can
therefore combine multiple raw opportunities. Its printed tag summary is not
a claim that it is one pure tag partition. The tested example shows how to
inspect the full contributing records.

For the same-source inclusive-density Ta case, the selected one-tag row
aliases the ordinary zero-tag row. Other source families require their own
identity check. The compiler validates requested orders, contents, angular
channels, and tag counts separately.

Ordered tagged carriers
-----------------------

The historical ``tools/legacy_examples/tagged_carriers_ase.py`` inspects raw zero-, one-, and two-tag
carriers on a Ni ASE cell. Its config exposes species, cell size, cutoff,
rank and radial/angular caps, tag counts, sector policy, and evaluator backend.
The result has separate center, edge, and ordered edge-pair value blocks.
These carrier values are not fitted scalar energy coordinates.

``descriptor.create(atoms, descriptor_evaluation="pooled_carriers")`` sums
each complete magnetic carrier over distinct ordered neighbor-image supports
at its center. It retains compiler labels and reports the schedule hashes and
pooling convention. The result is an unreduced per-center orbit sum that may
contain zero or linearly dependent coordinates. This mode provides values for
inspection. The physical-image route below reduces those coordinates and has
focused value and derivative checks.
The integrated physical checks currently cover zero, one, and two tags.

``descriptor.create(atoms, descriptor_evaluation="physical_image")`` first
uses exact compiler lowering of distinct-tag collisions and exact pivots
within each rotation and parity sector. It then evaluates only the selected
original coordinates. Its returned plan contains selected coordinate IDs and
exact reconstruction coefficients for every candidate; one selection is
checked across all magnetic components. The output coordinate ID list records
the returned schedule order, which may differ from the plan's global candidate
order. This mode currently supports tag
counts zero, one, and two. It is a complete-multiplet image evaluator. Its
value and derivative paths have focused checks; high-level force/stress
fitting is still in progress.

``Basis.from_config`` also exposes selected tagged multiplets for one or more ranks
when the representation parent requests ``L>0``. Use the same
``single_factors`` shifted-Jacobi source, tagged tensor product, and catalogue
fields as the scalar config, with the desired ``parent.L`` and parity. Its
``Basis.create(atoms)`` result has shape
``(n_atoms, n_selected_multiplets, 2*L+1)`` in real-tesseral signed-``M``
order. ``basis.labels`` holds the original compiler coordinate IDs and
physical-image plan hash. This route accepts per-rank zero/one/two tag
count sets, explicit or one-hot chemistry, CPU ``reference`` evaluation, ASE
neighbors, and cache mode ``auto`` or ``off``. It reports unsupported native,
CUDA, or tag counts above two before materialization. Scalar tagged
``Basis.create`` and saved paper-model evaluation return 2D rows.
When more than one rank is requested, the compiler combines rankwise
compiled source records into one exact pooled physical O(3) image. The saved
labels retain each rank and its selected original coordinate ID. Exact
reconstruction may mix ranks: the pooled image is not rank graded and has no
common ``S_N`` action. Each original source keeps its own formal parent.

Full-multiplet per-atom fitting
---------------------------------

Construct ``Basis.from_config`` with a tagged ``L>0`` parent,
then call ``LinearModel(basis).fit(structures,
config=config)`` with the complete seven-section standard config. Set
``model.kind="linear"``, ``model.output.scope="per_atom"``, and
``model.fit.solver`` to ``ridge``, ``lasso``, or ``ard``. Set
``targets.per_atom`` to a mapping with ``key``, ``input``, and ``units``;
``input`` accepts ``real_tesseral`` for any supported ``L``, or ``cartesian``
for the specified vector/tensor cases. Each training ASE Atoms
stores the target in ``atoms.arrays[key]``. The Cartesian input is a polar
vector for odd ``L=1`` or a symmetric traceless ``3x3`` tensor for even
``L=2``. Scalar reference energies and energy, force, or stress targets do
not belong to this fit. ``validation.checks=["round_trip"]`` checks an
embedded-compiler save and reload on the first frame.

The coefficients are shared across every magnetic component of a selected
multiplet and kept separate for each central species. The selected compiler
coordinates define the saved coefficient order. Ridge and LASSO use an
identity penalty in those coordinates; ARD uses the same fixed coordinate
gauge. Changing to another basis for the same physical image can change
these regularized coefficients. The model saves that metric, every coordinate
ID, the image-plan hash, the fitted coefficients, and the full compiled
catalogue in a ``.ye3t.json`` artifact. Reading that artifact checks the
hashes and source requests and does not recompile its coupling coefficients.
These embedded hashes check consistency; they do not authenticate who produced
the model.

``model.predict(atoms)`` returns ``mean_real_tesseral`` with shape
``(n_atoms, 2*L+1)``. For an ARD fit, ``predict(atoms,
uncertainty=True)`` also returns the per-atom component covariance
``covariance_real_tesseral``. This is conditional coefficient uncertainty;
it excludes target noise and model error. ``model.ase_calculator()`` exposes
``per_atom_real_tesseral_mean`` and, for ARD, the covariance as ASE
properties. The fitted model is currently a reference CPU per-atom property
model. Its v2 saved JSON is consumed by the separate
``ye3t-lammps`` CPU ``compute ye3t/property/atom`` for mean inference.
The model has no ``export_lammps`` method or force/stress readout for this
per-atom target.

The real-tesseral component axis follows the compiler's cosine, zero, sine
order: ``cos(L)..cos(1), 0, sin(1)..sin(L)``. For a Cartesian polar vector
``(x,y,z)``, the ``L=1`` components are ``(x,z,-y)``. For a symmetric
traceless quadrupole ``Q``, the ``L=2`` components are
``((Qxx-Qyy)/sqrt(2), sqrt(2)*Qxz, (2*Qzz-Qxx-Qyy)/sqrt(6),
-sqrt(2)*Qyz, -sqrt(2)*Qxy)``. The conversion is norm preserving and its
exact convention hash is retained when Cartesian labels are fitted.
The hash includes both the Cartesian map and the core real-to-complex
tesseral phase convention.

``nmax_per_rank`` and ``lmax_per_rank`` are exact maps covering every requested
rank. ``cutoff_A`` bounds the neighbor list, while ``pair_cutoffs_A`` sets the
radial cutoff for each ordered species pair and cannot exceed ``cutoff_A``.
The validated source is the fixed origin-regular shifted-Jacobi family. It
has no ``radial_lambda`` or ordinary-density ``radial_decay`` parameter;
unsupported settings raise an error.

``tag_character=-1`` on a two-tag label denotes odd exchange of the two
ordered tags. ``target_L`` identifies that carrier's rotation irrep. Neither
is the global parent Young partition of an atomistic descriptor. The example
uses ``sector_policy="tagged_mixed"`` to retain both tag-exchange types;
``backend="reference"`` selects the carrier reference evaluator. Standalone
carriers currently accept only that evaluator. The scalar tagged ``Basis``
below also requests the reference evaluator for a portable descriptor-only
example. The separate tagged fit example can use the native C++ ASE
calculator; its backend option does not apply to the raw carrier example.

Building, fitting, and inspecting
---------------------------------

The runnable ``examples/quickstart/tagged_descriptors.py`` script shows a Ni fcc
cell and a complete editable seven-section config. It uses ranks 1–8, radial
counts 4,3,2,2,2,2,2,2 and angular caps 0,4,2,2,1,1,1,1. The selected
angular patterns include scalar factors, vector pairs and rank-four quadrupole
products. Source partitions include repeated blocks with nontrivial internal
Young/angular couplings. The parent is symmetric, scalar and even.

.. code-block:: python

   representation = YE3TRepresentation.from_config(config["representation"])
   basis = Basis.from_config(config["basis"], representation=representation,
                             runtime=config["runtime"])
   rows = basis.create(atoms)
   print(rows.shape, basis.labels[0].as_dict())

``tag_counts_per_rank`` selects one tag at rank one and two tags at higher
ranks in this example. ``angular_patterns_by_rank`` and
``source_block_partitions_by_rank`` select physical input contents; the compiler
determines their independent scalar image and coupling coefficients.
The default native CPU evaluator uses the compiled polynomial plan.
Production general-tagged loading checks stored identity and schema without
exact coefficient reconstruction. Explicit certificate/full diagnostics remain
available; the persistent cache reuses coefficients for identical requests.
Cold compilation cost depends on the requested contents and angular resolution.

``examples/quickstart/tagged_fit.py`` fits this same catalogue to labeled ASE
structures. ``saved_ase_export.py`` loads that fitted model and writes a
LAMMPS direct-schedule model and input. Automatic portfolio execution is a
separate configured capability. The complete saved paper catalogue can be inspected
using ``paper_ni_portable_ase.py``.

For existing descriptor-first applications, ``YE3TDescriptors.ye3t_basis``
accepts the lower-level catalogue format in :doc:`api_reference`.
The direct ``Basis`` constructor uses ``rank`` for a single tensor order and
``tag_counts`` for its tag counts. The configured form uses explicit maps
over ranks. Both resolve their labels through the core compiler.
The shifted-Jacobi source uses ``cutoff_A`` in the standardized config and
has no adjustable radial-lambda parameter. General scalar tagged compilation
uses the exact requested-weight angular compiler; ``legacy_exact`` selects
the full-sector oracle. Final scalar coefficients must be real in the
real-tesseral convention. Intermediate complex-to-real conversion matrices
can contain imaginary entries.

The compact linear model fits precomputed energies and forces and can include
ASE Voigt stress rows with ``stress_weight``. The fixture supplies these labels.
``examples/quickstart/tagged_fit.py`` uses a compact two-block catalogue and
reports both source-block Young partitions and angular intermediates. Its
bundled Ni targets form a small reference-data subset demonstrating execution;
its fitted error is not a full scientific model comparison.
``LinearModel.write`` produces a versioned, hash-bound ``.ye3t.json`` model;
``LinearModel.read`` restores it. An ASE calculator can evaluate energy,
forces, and stress. ``export_lammps`` writes the tagged deployment artifact;
the separate LAMMPS consumer must support its schema. The runnable saved-model
path is ``examples/quickstart/saved_ase_export.py``.
Choose ``reference``, ``native_polynomial``, or ``native_cpu`` with
``model.ase_calculator(backend=...)``; see :doc:`evaluators` for the C++ library
argument, optional neighbor-list speedup, and the paper composite loader.

The tagged source uses a cutoff Jacobi radial/angular realization. Its exact
source algebra and floating evaluator are recorded in compiler artifacts.
Physical accuracy depends on training and validation for the intended system.
Exact overlap is outside the tested source domain. The separate
``ye3t-lammps`` consumer defines its own CPU and Kokkos deployment scope.

Rank-four reference construction
--------------------------------

For fixed tensor order and source content, the repeated source blocks follow
the Cauchy decomposition

.. math::

   \operatorname{Sym}^{k}(W \otimes V_l)
   = \bigoplus_{\kappa \vdash k} S_\kappa(W) \otimes S_\kappa(V_l).

The two-tag placement carrier has ordered basis vectors
``e_(i,j)`` for ``i != j`` and dimension ``N(N-1)``. Formal tensor-position
permutations act on the left, while swapping the two tag labels acts on the
right. The sign tag type ``(1,1)`` survives final scalar coupling only with a
matching physical source carrier. In the tested case, ``N=4``, ``s=2``,
``placement_parent_lambda=(3,1)``, ``role_kappa=(2,1,1)``, and
``angular_kappa=(2,2)``. Each input has ``l=1`` and the final ``L=0``.
Physical-neighbor relabeling is a separate action. These labels and their
intertwiner come from ``ye3t``; they are not assembled by the methods package.

The exact physical-image map reduces selected raw rows to one commutative
moment algebra. With ``M[gamma] = sum_j product_(q in gamma) phi_(j,q)``, where
``gamma`` is a source-channel multiset, its
two-tag distinct-neighbor term is

.. code-block:: text

   (M[g_1] M[g_2] - M[g_1 union g_2]) product_h M[q_h]

Residual density factors may still include tagged neighbors. The raw rows
are selected before forming their exact physical image; selecting columns
from the full image afterward would change the subspace. For this bounded
homogeneous ``N=4``, ``l=1`` construction, the compiler checks
``dim I_S = M [1(S intersects {0,1}) + 1(2 in S)]`` against the materialized
image. The exact coefficient metric gives a moment monomial of occupations
``a_g`` weight ``product_g a_g!``. Orthonormality is a statement about those
compiler coordinates, not a fitted-data Gram matrix or a configuration-space
``L2`` claim.

The one-neighbor source uses a cutoff Jacobi radial function with
factor ``x^l (1-x)^2 P_q^(4,2l+2)(2x-1)``, where ``x=r/r_c``. The
numerical source plan evaluates the Jacobi polynomial and derivative through
a differentiated three-term recurrence. Exact expanded coefficients remain
in the compiler artifact for provenance. The cutoff value and first radial
derivative vanish. Cartesian ``C1`` behavior at exact overlap lies outside the
tested domain. Native source parity is qualified for ``r > 1e-12`` Å;
``r=0`` is rejected. The archived Ta fit is a residual to a ZBL reference,
which must be restored during deployment, as in the paper ASE and LAMMPS
examples.
