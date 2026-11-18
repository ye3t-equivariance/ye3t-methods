Optional scikit-learn fits and ARD uncertainty
===============================================

The compact ``LinearModel`` supports fixed-feature fits with ``lasso``,
``ardregression`` (alias ``ard``), ``linear_regression``, and ``ridgecv``
for density, tagged physical-image, and explicit ``bar_phi`` bases. The
default ``fit_method="ridge"`` keeps the existing ridge solver. The optional
scikit-learn dependency is used only when one of its methods is selected.
An independently configured density plus tagged scalar basis can be combined
with ``Basis.combine`` and fitted with the same methods. The combined fit
retains each component's compiler label order, uses one per-species E0 map,
and accepts stored energy, force, and ASE Voigt stress targets.
For the recommended seven-section config, see
``examples/quickstart/combined_density_tagged_fit.py``: one named-component
``Basis.from_config`` request, one configured fit, and one saved model.

Install from sibling source checkouts when ``ye3t`` is not on a package index:

.. code-block:: bash

   python -m pip install ../ye3t
   python -m pip install '.[fit]'

``structures`` below are ASE atoms with stored energy and force labels;
``basis`` is a constructed ``Basis``. The same call works for all three
compact basis sources. Tagged and Phi scikit-learn fits can also use stored ASE
stress labels through ``stress_weight``. ``LinearModel.fit`` uses the checked
density energy, force, and stress rows for ridge and optional scikit-learn
methods. The lower-level ``fit_linear_ace`` density interface still accepts
stress rows only with its normal-equation ridge solver. The combined scalar
fit supports stress rows for ridge and the optional scikit-learn methods.

Configured scalar tagged fits with ``runtime.cache.mode="auto"`` reuse
energy, force and stress design rows across solver and target changes. The
same cache serves the tagged component of a combined fit. Its keys include
the geometry, species, source, compiler coordinates and backend; stored arrays
are checked before reuse. Set ``runtime.cache.mode="off"`` to recompute rows
without a persistent cache. Temporary rows within a two-pass ridge fit are
removed when fitting ends. The default cache directory is
``~/.cache/ye3t/applications/geometry_rows/tagged_cauchy_image``;
``YE3T_ACE_CACHE_DIR`` selects a different application cache root.

Physical ridge fitting
-----------------------

The standard tagged and shell-density quickstarts select
``objective="physical_mse"`` and ``coefficient_penalty="training_normalized"``
for ridge. For each structure the data term is
``w_E * (delta_E / N_atoms)**2 + w_F * mean(delta_F**2) + w_S * mean(delta_stress**2)``,
averaged over training structures. Training-column norms define the diagonal
coefficient penalty; the fitted species E0 corrections remain unpenalized.
The solver uses streamed augmented QR. Cross-validation computes each fold's
normalization from its training structures only.

Supplied linear estimator
--------------------------

``LinearModel.fit`` also accepts an already constructed scikit-learn-style
linear regressor. Set the scalar config to ``solver="external"`` and pass
``regressor=estimator``. The seven-section construction, physical target keys,
row weights, reference energies, saving, loading and ASE evaluation stay in
the same public workflow. See ``examples/quickstart/sklearn_fit.py`` for a
complete editable config and runnable extxyz input.

.. code-block:: python

   from sklearn.linear_model import Ridge

   config["model"]["fit"] = {
       "solver": "external",
       "objective": "physical_mse",
       "weights": {"energy": 1.0, "forces": 1.0, "stress": 0.0},
       "solver_options": {"max_design_bytes": 512 * 1024**2},
   }
   config["model"]["reference_energy"] = {
       "per_species_E0_eV": {"Ni": 0.0}, "fit_E0": False,
   }
   estimator = Ridge(alpha=1e-8, fit_intercept=False, solver="svd")
   model = LinearModel(basis).fit(structures, config=config, regressor=estimator)
   artifact = model.write("external_model.pt")
   restored = LinearModel.read(artifact)

The estimator receives the actual energy, force and stress rows, each multiplied
by ``sqrt(weight / target_component_count / training_structure_count)``.
Their squared residual sum equals the physical data term above. The estimator
uses its own loss normalization, penalty and optimization settings: Ridge uses
a squared-residual sum, whereas LASSO divides that sum by twice the number of
rows. Their alpha values therefore have different meanings. External fitting
rejects built-in ``alpha``, ``cross_validation`` and ``training_normalized``
settings. Configure any estimator-specific search or penalty on the supplied
object. An external estimator's penalty also acts on species E0 correction
columns when ``fit_E0=True``; use fixed E0 values for descriptor-only penalties.
The built-in normalized ridge path provides its own explicit penalty semantics.

External fitting materializes one float64 X/y buffer. The byte limit is checked
from the known row and column counts before allocation, and the actual buffer
size is recorded. Geometry-row temporaries and the estimator's additional
workspace are outside this limit. Large problems should use streamed ridge
unless the full design and estimator workspace fit available memory.
The supplied training arrays are read-only; an estimator that transforms its
inputs in place must make its own copy.

The supplied object needs ``fit``, ``predict`` and ``get_params`` methods,
``fit_intercept=False``, portable finite JSON parameter values, and a finite
one-dimensional ``coef_`` vector in the original compiler columns. After
fitting, ``predict(X)`` is checked against ``X @ coef_`` in bounded row chunks.
The artifact stores coefficients, species offsets and parameter metadata;
it does not pickle the estimator and needs no scikit-learn import for prediction.
Nonlinear estimators, nonzero intercepts and feature-transforming pipelines
without this coefficient representation fail with an actionable error.

References: `Ridge objective, fit_intercept and coef_
<https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html>`_
and `LASSO objective
<https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html>`_.

Configured LASSO and ARD scaling
--------------------------------

In the standardized config, ``model.fit.solver_options.column_scaling="rms"``
scales the weighted training design before a LASSO or ARD fit. The default is
``"none"``. Use RMS scaling when feature magnitudes differ substantially,
as they do in the rank-one-through-eight Ni example. This option sets the
regularization/prior in scaled coordinates, so it can change the fitted model.
It leaves the physical descriptors and their compiler labels unchanged.

For a weighted energy/force/stress design matrix :math:`X`, set
:math:`s_j=\sqrt{\sum_r X_{rj}^2/n_{\mathrm{rows}}}` and fit
:math:`X'_{rj}=X_{rj}/s_j`. A zero column uses :math:`s_j=1`.
There is no centering or clipping. One scale applies to every row of a column,
including its energy and position/strain derivatives. Fitted coefficients and
ARD covariance are saved in the original compiler coordinates:

.. math::

   \beta_j = \beta'_j/s_j, \qquad
   \Sigma_{jk} = \Sigma'_{jk}/(s_j s_k).

Predictions use :math:`X\beta`; epistemic variance uses :math:`x\Sigma x^T`.
ARD pruning precision and its threshold are recorded in solver coordinates,
along with the scales and active indices. All scales are fitted from training
rows. Saved models evaluate directly in physical coordinates without a runtime
scaler. The implementation calls scikit-learn for fitting and transforms the
coefficients and covariance independently.

References: `scikit-learn preprocessing
<https://scikit-learn.org/stable/modules/preprocessing.html>`_ and
`ARDRegression parameters and posterior covariance
<https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ARDRegression.html>`_.

.. code-block:: python

   from ye3t_methods import LinearModel

   sparse = LinearModel(basis).fit(
       structures,
       fit_method="lasso",
       sklearn_params={"alpha": 1e-6, "max_iter": 100000},
   )
   sparse.write("sparse_model")

   ard = LinearModel(basis).fit(
       structures,
       fit_method="ardregression",
       sklearn_params={"threshold_lambda": 10000.0},
   )
   ard.write("ard_model")

The ``regularization`` argument belongs to the default ridge solver. For a
scikit-learn method, set its penalty or prior through ``sklearn_params``.
Energy, force, and stress weights multiply their respective squared-residual
rows; the parameters and fit method are stored with the fitted model.
For configured density, tagged, shell-density and combined scalar bases,
``fit_E0=False`` keeps the supplied ``reference_energies`` fixed.
``fit_E0=True`` fits one correction per species and saves the reference and
fitted contributions. Fixed-offset fits omit atomic-offset design columns.
For the older direct combined fit, an omitted ``fit_E0``
defaults to fixed offsets if a reference map was supplied, or fitted offsets
otherwise.
Fitting offsets requires positive energy weight and linearly independent
species-composition columns across the fitting structures.
With density or combined-scalar LASSO or ARD, the supplied E0 map is the prior origin:
the solver penalizes descriptor coefficients and E0 corrections together.
Changing that supplied map can change the fitted result. The fitted map and
its prior origin are saved, and export checks the map against the model bundle.
ARD uncertainty on weighted energy, force, and stress rows describes the
weighted regression objective; interpret it as calibrated physical uncertainty
only when the row weights reflect the corresponding noise scales.

Configured PACE density and shifted-Jacobi tagged scalar components can be
written together to a verified ``.ye3t`` bundle. The bundle embeds the
selected ordinary coupling tables and tagged compiled image. Reading it
validates the saved compiler data and requires no training repository. Both Torch
and native CPU ASE calculators accept the loaded bundle. Legacy ``Basis(...)``
component constructors can participate in a joint fit, but the safe combined
writer currently requires ``Basis.from_config`` components. A single named
``basis.components`` request can use the same route: give each component a
``tensor_product`` and ``catalogue``, and put a complete ``single_factors``
mapping on a component when its radial source differs from the top-level
default. The component species order must match the top-level order. The
resolver validates each source. Structural catalogue summaries remain
coefficient-free. Exact pooled tagged counts may perform and cache an exact
source-image calculation before descriptors are requested; their report
identifies that work. Final evaluator materialization uses the planned
independent inventory.

For a ``Basis.from_config`` basis, ``LinearModel(basis).fit(structures,
config=config)`` accepts the complete seven-section configuration. The fit
checks that its representation, basis, and runtime resolve to the same basis,
then uses ``model.fit`` for ridge/LASSO/ARD and row weights,
``model.reference_energy`` for the numerical species offsets, and ``targets``
for the stored ASE energy/force/stress keys. A stress target needs an explicit
stress weight. ``validation.checks`` can request ``force_fd`` and
``round_trip``; those checks execute on the first training structure and
record their results with the fitted model. Scalar validation uses the configured
``runtime.evaluator`` and ``runtime.neighbors`` for both the fitted and reloaded
calculators. Independent native/reference regression tests qualify agreement
between evaluator implementations. For a scalar tagged fit, ``auto``, ``torch``
and ``reference`` use ``neighbors="auto"`` for their periodic-image enumeration;
choose ``native_cpu`` for explicit ASE or matscipy neighbor construction.
An incompatible combination is rejected before fitting or materializing coefficients.
This configured-basis requirement also applies to ``auto`` with an explicit
neighbor builder. A saved model's ``ase_calculator(evaluator="auto", neighbors="ase")``
can independently select its supported native CPU route.
Per-atom non-scalar targets use
the separate selected tagged-carrier route described below.
The saved fit metadata also retains the normalized fit request and its SHA-256
identity. Fitting multiple species offsets requires training compositions
whose species-count columns are independent; otherwise the fit rejects the
unresolved E0 split.
The archive checks the saved construction and solver record against its
component sources and readout. Target keys, row weights, and validation
requests are retained as training provenance; deployed coefficients alone
cannot independently establish which training rows produced them.

A separate selected tagged-carrier ``L>0`` configuration, including
per-rank tag-count sets, accepts
``model.output.scope="per_atom"`` and a ``targets.per_atom`` mapping with
``key``, ``input`` (``real_tesseral`` or ``cartesian``), and ``units``. Its
ridge, LASSO, or ARD readout shares each coefficient over all magnetic
components and separates central-species coefficient blocks. The coefficient
penalty and ARD prior use the selected compiler coordinates, with the optional
training-column RMS scaling described above. The artifact records the scales
and saves coefficients and covariance in the original compiler coordinates.
``model.predict(atoms)`` returns complete real-tesseral means and
``model.predict(atoms, uncertainty=True)`` returns an ARD component covariance.
The ``.ye3t.json`` artifact embeds and checks the complete compiled catalogue
so reload needs no coupling compilation. See :doc:`tagged_basis` for the
Cartesian component order, supported runtime, and fit scope.

ARD posterior predictions
-------------------------

An ARD fit stores its coefficient covariance in the model artifact. Load the
model and request per-atom and total-energy standard deviations:

.. code-block:: python

   restored = LinearModel.read("ard_model.pt")  # or .ye3t / .ye3t.json / .phi.pt
   prediction = restored.predict_uncertainty(atoms)
   atomic_std_eV = prediction["atomic_energy_std_eV"]
   total_std_eV = prediction["total_energy_std_eV"]

These are conditional *linear readout* uncertainties for the fixed descriptor
basis, computed as ``sqrt(x Sigma x.T)`` from the active ARD coefficient
covariance. They exclude descriptor/model error and observation noise. The
total-energy standard deviation uses the sum of the per-atom design rows;
the per-atom standard deviations must not be summed independently because
the atoms share coefficient uncertainty. The current API does not report
force or stress uncertainty. The posterior is available through Python after
reload, not through the LAMMPS or native C++ evaluator.
