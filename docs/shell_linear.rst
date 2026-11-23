Shell-role linear potentials
============================

``Basis`` can evaluate the same formal-Cauchy shell source used by the
message-passing workflow. Each density factor carries a physical shell
coordinate. For ``q`` shells, the compiler decomposes their ``S_q`` action
before selecting scalar energy features. Internal paired Young types can be
nontrivial. Each fitted coefficient multiplies one independent shell-invariant,
rotation-scalar, even-parity feature.

Use ``basis.tensor_product.kind = "shell_density"`` with a shell-filtered
radial family. The editable publication example is
``examples/quickstart/shell_density_fit.py`` in ``ye3t-methods``.
It uses the public representation, basis and model interfaces.

Pair cutoffs use ``single_factors.radial.bonds`` (symmetric species pairs) or
``directed_bonds`` (center-neighbor pairs), with ``cutoff_A`` as a global
fallback. Shell centers and widths use ``r / pair_cutoff`` and are shared
across pairs. Per-pair window shapes are currently rejected. Ranks and angular
limits inherit the representation; radial counts remain in the catalogue.

.. code-block:: python

   from ase.io import read
   from ye3t import YE3TRepresentation
   from ye3t_methods import Basis, LinearModel

   representation = YE3TRepresentation.from_config(config["representation"])
   basis = Basis.from_config(config["basis"], representation=representation,
                             runtime=config["runtime"])
   atoms = read("Ni_validation.extxyz")
   descriptors = basis.create(atoms)  # atoms by independent scalar features
   model = LinearModel(basis).fit(read("Ni_train.extxyz", ":"), config=config)
   path = model.write("shell_linear.ye3t.json")
   atoms.calc = LinearModel.read(path).ase_calculator()
   print(atoms.get_potential_energy(), atoms.get_forces())

The example supplies a complete editable seven-section config. Radial counts,
angular caps, ranks, shell windows, internal Young/rotation choices, device and
target fields are visible. Omitting shell occupations keeps the complete
occupation space. A selected occupation set must contain complete shell
permutation orbits. ``representation.intermediates`` controls paired block
types; ``representation.source_sectors`` selects the final shell-invariant
``L=0``, even sector, with an optional independent-copy budget.

Explicit base-channel contents
------------------------------

``basis.catalogue.source_contents_by_rank`` accepts complete-channel blocks
before coefficient construction. Each row contains ``block_sizes`` and one
``channels`` entry per block, with ``neighbor_species``, ``radial_channel`` and
``l``. For formal Cauchy shell features, ``radial_channel`` is the base radial
degree; shell assignments are selected by ``shell_occupancies_by_rank``.
For example, a rank-eight content can use block sizes ``[4, 4]`` with
``(radial_channel, l)`` equal to ``(0, 1)`` and ``(1, 2)``. Its stabilizer is
:math:`S_4\times S_4`. The two-shell occupation ``[4, 4]`` retains its complete
role orbit. Three shells can use ``[3, 3, 2]`` together with all distinct
permutations. Input radial/angular caps and configured block partitions must
cover the explicit contents. Every selected independent copy remains available
for the subsequent intermediate and output selections.

Optional unfiltered background
------------------------------

Set ``basis.single_factors.radial.include_background = True`` with
``shells.kind = "gaussian"`` to append an unfiltered density role. The first
``q`` roles transform under shell permutations; the final background role stays
fixed. Occupation vectors then have ``q+1`` entries, with the background last.
Pure-background, shell-only and mixed products are selected through these
occupations and use the same compiler and evaluator. Shell permutations must
retain the complete orbit of the first ``q`` entries.

Softmax windows obey :math:`A_0=\sum_s A_s`. Their existing shell span already
contains the unfiltered density, so adding it as an independent role is
rejected before coefficient construction. The optional background setting
preserves the configured radial family and derivatives.

``basis.catalogue.role_block_partitions_by_rank`` selects retained shell
occupancies separately from ``channel_block_partitions_by_rank``. For rank
four with two Gaussian shells, ``[[2, 1]]`` selects occupancies
``(2, 1; 1)`` and ``(1, 2; 1)``. The last entry is the background.
Without the background, choose a partition of four such as ``[[2, 2]]``.
Shorter retained partitions are padded with zeros before applying the full
:math:`S_q` shell action. The executable
``examples/quickstart/gaussian_shell_role_catalogue.py`` compares exact
screening, independent coordinates and matrix columns through rank four.

Fitting and evaluation
----------------------

Force and stress design rows differentiate the full frozen radial transform
and coupled features. Ridge regularization acts in the saved compiler
coordinates; comparing different coordinate systems requires transporting the
penalty. The current shell quickstart selects ``physical_mse``: its energy
residual is the total-energy error divided by the atom count, and force/stress
squared residuals are averaged over their components. The weighted
contributions are then averaged over structures. Its
``training_normalized`` penalty uses training rows only and leaves fitted
species E0 corrections unpenalized. The legacy ``source_default`` ridge route
accumulates normal equations and applies the configured weights to total-energy
and individual force/stress-component squared residuals.

Saved JSON files include the frozen compiler catalogue, coefficient order,
radial source, species offsets and fitting metadata. Reloading verifies the
canonical source and coefficient identity. No training data are needed.
Reload selects CPU inference after checking the saved runtime identity. Use
``model.ase_calculator(device="cuda")`` to select CUDA explicitly, or
``model.ase_calculator(evaluator="torch")`` for the tensor reference.
``runtime.evaluator = "auto"`` uses the production native polynomial kernels;
``torch`` requests the independent tensor implementation for numerical checks.

On CPU, force/stress fitting batches the native polynomial adjoints and applies
them through reusable shell radial/angular derivatives. Each physical edge's
factor derivatives are evaluated once using three Cartesian forward-mode
directions. Bounded batches contract these derivatives with the polynomial
adjoints and accumulate atom-force and strain rows. ASE inference contracts
the fitted readout before differentiating the energy.
The ASE calculator evaluates only the requested derivatives. An energy-only
request skips force and stress work; force or stress requests also retain the
energy computed in that call. ASE reuses results until the geometry changes.

Each batch uses only its existing compiler coefficient rows and referenced
polynomial terms. These execution tables are prepared once and reused for
different geometries; the complete descriptor set is evaluated across batches.
Within a geometry, edges sharing a center use the same density adjoint.
Their Cartesian derivatives form one matrix per center and edge block,
reused across descriptor batches. The final force and strain sums retain the
original edge order and periodic-image contributions.

Geometry design rows are cached across fits by default. Reusing them allows
changes to targets, fit weights and regularization without reevaluating the
descriptors. Positions, species, cell, periodicity, basis coordinates and
requested derivatives determine which rows can be reused. Configure this in
the existing runtime section:

.. code-block:: python

   config["runtime"]["cache"] = {"mode": "auto"}
   # Optional project-specific location:
   # config["runtime"]["cache"]["directory"] = "./geometry_cache"

``auto`` uses the shared user cache unless a directory is supplied. ``refresh``
recomputes and replaces rows, ``read_only`` requires existing rows, and ``off``
evaluates them directly. Local cache directories are omitted from saved models
so models can be relocated.

ASE energies, forces, stresses and dynamics are supported. LAMMPS execution
for this shell-filtered radial source is a later task, conditional on model
quality comparisons. The linear energy workflow uses a scalar output;
complete nontrivial shell multiplets are available in the message-passing
workflow.

Physical loss and coefficient normalization
------------------------------------------

The same scalar fitting interface supports density, tagged and shell bases.
For energy/force fitting, edit the model section of the full configuration:

.. code-block:: python

   config["model"]["fit"] = {
       "solver": "ridge",
       "objective": "physical_mse",
       "coefficient_penalty": "training_normalized",
       "alpha": 1e-8,
       "weights": {"energy": 0.1, "forces": 1.0},
       "normalization_weights": {"energy": 0.1, "forces": 1.0},
       "cross_validation": {
           "folds": 3, "seed": 82,
           "alphas": [1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2],
       },
   }
   model = LinearModel(basis).fit(training_structures, config=config)

The physical loss averages squared energy error per atom and the mean squared
force-component error within each structure, then averages over structures.
Normalization changes the coefficient penalty while preserving these loss
weights. Each fitting fold obtains column scales from its own training rows;
validation rows and targets do not determine those scales. Reference energies
are unpenalized. The saved model retains compiler-coordinate coefficients.

Keep ``normalization_weights`` fixed when comparing loss-weight choices.
Omitting it uses the current loss weights. Geometry rows and compressed QR
factors are reused across ridge trials. ``coefficient_penalty="raw"`` retains
the existing raw-coefficient convention and is the compatibility default.
Exactly unobserved training columns keep their labels and receive zero
coefficients; this numerical convention does not alter compiler multiplicities.
The fit metadata records the scales, fold memberships and trial objectives.

Compilation and saved models
----------------------------

Shell-role execution retains local Cauchy blocks, outer angular couplings and
shell projections as separate stages. Persistent compiler caches reuse these
maps across basis objects. The first preparation can include exact local
coefficient construction or migration of older cached tables.

``model.write("shell.ye3t.json")`` stores numerical execution maps together with
the physical configuration, labels and fitted coefficients. ``LinearModel.read``
checks the saved data and canonical label inventory, then binds those maps.
It does not compile their coefficients again or require the original cache
directory. Legacy expanded model files retain their reconstruction checks.

Reuse a basis object for descriptor calculations on different ASE structures.
For descriptor analysis, ``basis.create(atoms, derivatives=True)`` also returns
the full Cartesian Jacobian. The default omits that Jacobian. The calculator
uses analytical force contractions without constructing a full descriptor
Jacobian for every energy/force evaluation.
