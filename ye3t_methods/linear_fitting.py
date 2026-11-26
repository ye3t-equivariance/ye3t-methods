"""Shared physical-unit ridge fitting for compiler-owned scalar site bases.

Each structure contributes w_E (delta E/N)^2 + w_F mean(delta F^2)
and optionally w_S mean(delta stress^2). Streamed QR retains the weighted
least-squares rows. Column scaling also transforms the ridge metric; species
offsets are unpenalized.
"""

import json

import numpy as np

from .atomistic.cache.linear_regression import cached_linear_geometry_row


def _scalar_geometry_row(basis, atoms, forces, stress, *, bindings=None):
    """Adapt existing analytic source rows to the same compiler column order."""
    if basis.source == "tagged_star":
        from .tagged_star import design
        return design(basis, atoms, bindings, forces=forces, stress=stress)
    if hasattr(basis, "_center_selection"):
        if basis._runtime_basis.source == "tagged_cauchy_image":
            from .basis_selection import selected_geometry_row
            return selected_geometry_row(basis, atoms, forces, stress)
        from .basis_selection import selected_design_rows
        return selected_design_rows(basis, _scalar_geometry_row(basis._runtime_basis, atoms, forces, stress))
    if basis.source == "tagged_cauchy_image":
        from .linear import _configured_tagged_row_cache
        from .atomistic.tagged_cauchy_image_fit import tagged_cauchy_image_geometry_row
        directory, mode = _configured_tagged_row_cache(basis)
        row = tagged_cauchy_image_geometry_row(basis._descriptor, atoms, directory, mode)
        return {"energy": row["feature_sums"].reshape(-1),
                **({"forces": row["force_design"]} if forces else {}),
                **({"stress": row["stress_design"]} if stress else {})}
    width = len(basis.labels) * (len(basis.elements) if getattr(basis, "_compiler_scalar", False) else 1)
    shapes = {"energy": (width,)}
    if forces:
        shapes["forces"] = (3*len(atoms), width)
    if stress:
        shapes["stress"] = (6, width)
    identity = json.dumps({"source": "shared_scalar_design_v1", "basis": basis.resolution.sha256,
                           "forces": forces, "stress": stress}, sort_keys=True).encode()

    def evaluate():
        if getattr(basis, "_compiler_scalar", False):
            from .shell_linear import shell_geometry
            result = shell_geometry(basis, atoms, forces, stress)
            return {key: result[key] for key in shapes}
        from .ace.linear_ace import _linear_ace_geometry_row
        descriptor = basis._descriptor
        result = _linear_ace_geometry_row(atoms,
            evaluator=descriptor.ace_descriptor.calculator.evaluator,
            descriptors=descriptor.descriptor_specs, cutoff=basis.cutoff,
            type_map=descriptor.type_map, device="cpu", forces=forces, stress=stress, chunk_size=None)
        return {key: result[key].detach().cpu().numpy() for key in shapes}

    construction = getattr(basis, "_construction", {})
    cache = construction.get("runtime", {}).get("cache", {})
    return cached_linear_geometry_row(atoms, identity, shapes, evaluate, cache)[0]


def _solve_physical_ridge(factor, count, feature_count, alpha, penalty_scales=None):
    """Solve compressed [X,y] rows with a specified diagonal ridge metric.

    Orthogonal row transformations preserve ||X beta-y||. Column scaling is
    computed from these fitting rows and applied to the penalty as well.
    """
    if count <= 0 or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Physical ridge requires training structures and positive alpha.")
    width = factor.shape[1]-1
    if penalty_scales is None:
        penalty_scales = np.ones(feature_count)
    penalty_scales = np.asarray(penalty_scales, dtype=float)
    if (penalty_scales.shape != (feature_count,) or
            not np.isfinite(penalty_scales).all() or np.any(penalty_scales < 0)):
        raise ValueError("Ridge penalty scales must be finite, nonnegative and match the features.")
    scale = np.linalg.norm(factor[:, :width], axis=0)/np.sqrt(count)
    # Keep nonzero high-rank columns at their actual training scale. An exactly
    # unobserved column retains its compiler coordinate and receives beta=0.
    scale = np.where(scale > 0, scale, 1.)
    rows = factor/np.sqrt(count)
    rows[:, :width] /= scale
    penalty = np.zeros((feature_count, width+1))
    penalty[np.arange(feature_count), np.arange(feature_count)] = np.sqrt(alpha)*penalty_scales/scale[:feature_count]
    combined = np.vstack((rows, penalty))
    observed = np.any(combined[:, :width] != 0, axis=0)
    active_width = int(np.count_nonzero(observed))
    triangular = np.linalg.qr(np.column_stack((combined[:, :width][:, observed], combined[:, width])), mode="r")
    beta = np.zeros(width)
    if active_width:
        beta[observed] = np.linalg.solve(triangular[:active_width, :active_width],
                                        triangular[:active_width, active_width])/scale[observed]
    if not np.isfinite(beta).all():
        raise FloatingPointError("Physical ridge returned nonfinite coefficients.")
    return beta, scale


def _fold_assignments(frames, settings):
    """Deterministic shuffled folds, optionally stratified by a training label."""
    if settings is None:
        return np.zeros(len(frames), dtype=int), 1
    count = settings["folds"]
    if count > len(frames):
        raise ValueError("Cross-validation folds exceed the number of fitting structures.")
    key = settings.get("group_key")
    groups = {}
    for index, atoms in enumerate(frames):
        group = "all" if key is None else str(atoms.info[key])
        groups.setdefault(group, []).append(index)
    rng = np.random.default_rng(settings["seed"])
    folds = np.empty(len(frames), dtype=int)
    start = 0
    for group in sorted(groups):
        indices = rng.permutation(groups[group])
        folds[indices] = (np.arange(len(indices))+start) % count
        start += len(indices)
    return folds, count


def fit_physical_linear_model(model, structures, request, *, regressor=None):
    """Fit configured scalar models using shared rows and training-only folds."""
    from .linear import _prepared_training_structures, _bind_density_public_labels
    from .ace.linear_ace import LinearACEScalarModelBundle
    from .atomistic.tagged_cauchy_image import TaggedCauchyImageLinearModel

    basis = model.basis
    labels = basis.labels  # Canonical materialization resolves the physical image.
    if basis.source not in {"density", "tagged_cauchy_image", "shell_density", "tagged_star"}:
        raise ValueError("physical_mse currently supports scalar density, tagged and shell bases.")
    normalization = request.get("coefficient_penalty", "raw") == "training_normalized"
    reference_weights = request.get("normalization_weights") or {
        "energy": request["energy_weight"], "forces": request["force_weight"],
        "stress": request["stress_weight"]}
    kinds = ("energy", "forces", "stress")
    structures = list(structures)
    weight_keys = request.get("weight_keys") or {}
    # Optional per-structure factors from atoms.info multiply each global
    # weight in both the fitting rows and the training-normalized penalty rows.
    factors = np.ones((len(structures), len(kinds)))
    for column, kind in enumerate(kinds):
        key = weight_keys.get(kind)
        if key is None:
            continue
        for index, atoms in enumerate(structures):
            value = getattr(atoms, "info", {}).get(key)
            if value is None:
                raise ValueError(f"Structure {index} lacks weight factor atoms.info[{key!r}].")
            value = float(value)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Structure {index} weight factor {key!r} must be finite and nonnegative.")
            factors[index, column] = value
    fit_weights = np.array([request[f"{name}_weight"] for name in ("energy", "force", "stress")], float)*factors
    reference_rows = (np.array([reference_weights[kind] for kind in kinds], float)*factors
                      if normalization else np.zeros_like(factors))
    frames = _prepared_training_structures(structures, request["energy_key"], request["force_key"],
        request["stress_key"], request["force_weight"] or (normalization and reference_weights["forces"]),
        fit_weights[:, 2])
    if not frames or not labels:
        raise ValueError("Fitting requires nonempty structures and independent scalar features.")
    bindings = request.get("_bindings_by_structure")
    bindings = (None,) * len(frames) if bindings is None else tuple(bindings)
    if len(bindings) != len(frames):
        raise ValueError("Fit bindings must contain one mapping per structure.")
    species = basis.elements
    v5_center_selected = basis.source == "tagged_star" and any(
        center is not None for center, block in basis._tagged_star_blocks)
    species_resolved = not hasattr(basis, "_center_selection") and not v5_center_selected and (
        getattr(basis, "_compiler_scalar", False) or basis.source != "density")
    feature_count = len(labels) * (len(species) if species_resolved else 1)
    fit_offsets = request["fit_E0"]
    if fit_offsets and not request["energy_weight"]:
        raise ValueError("Fitting species offsets requires positive energy weight.")
    width = feature_count + (len(species) if fit_offsets else 0)
    external = regressor is not None
    estimator_metadata = None
    if external:
        if not all(callable(getattr(regressor, name, None)) for name in ("fit", "predict", "get_params")):
            raise TypeError("An external regressor needs fit, predict and get_params methods and exportable linear coef_.")
        parameters = regressor.get_params(deep=False)
        if parameters.get("fit_intercept") is not False:
            raise ValueError("Set the external regressor's fit_intercept=False; configure species offsets through reference_energy.")
        try:
            parameters = json.loads(json.dumps(parameters, sort_keys=True, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise ValueError("External regressor parameters must be finite JSON values for portable fit metadata.") from error
        estimator_metadata = {"class": type(regressor).__module__ + "." + type(regressor).__qualname__,
                              "parameters": parameters, "serialized_state": "coefficients_only"}
        row_count = int(sum((1 if fit_weights[index, 0] else 0)
                            + (3 * len(atoms) if fit_weights[index, 1] else 0)
                            + (6 if fit_weights[index, 2] else 0) for index, atoms in enumerate(frames)))
        design_bytes = row_count * (width + 1) * np.dtype(np.float64).itemsize
        if design_bytes > request["max_design_bytes"]:
            raise MemoryError(f"External weighted design needs {design_bytes} bytes for X and y, exceeding max_design_bytes={request['max_design_bytes']}; raise the explicit limit or use streamed ridge.")
        # Allocate exactly one full X/y buffer; estimator workspace is additional.
        full_rows = np.empty((row_count, width + 1), dtype=np.float64)
        row_offset = 0
    folds, fold_count = _fold_assignments(frames, request["cross_validation"])
    factors = [np.empty((0, width+1)) for _ in range(fold_count)]
    reference_norms = np.zeros((fold_count, feature_count))
    counts = np.bincount(folds, minlength=fold_count)
    compositions = np.array([[a.get_chemical_symbols().count(s) for s in species] for a in frames], float)
    if fit_offsets:
        for held in range(fold_count if fold_count > 1 else 1):
            selected = folds != held if fold_count > 1 else np.ones(len(frames), bool)
            selected = selected & (fit_weights[:, 0] > 0)
            if np.linalg.matrix_rank(compositions[selected]) != len(species):
                raise ValueError("Every fitting fold needs independent species compositions for E0.")
    offsets = np.array([model.reference_energies.get(s, 0.) for s in species])
    keys = (request["energy_key"], request["force_key"], request["stress_key"])
    for index, atoms in enumerate(frames):
        row = _scalar_geometry_row(basis, atoms,
            bool(fit_weights[index, 1] or reference_rows[index, 1]),
            bool(fit_weights[index, 2] or reference_rows[index, 2]),
            **({"bindings": bindings[index]} if basis.source == "tagged_star" else {}))
        fold = folds[index]
        blocks = []
        for column, (kind, key) in enumerate(zip(kinds, keys)):
            weight, reference_weight = fit_weights[index, column], reference_rows[index, column]
            if not weight and not reference_weight:
                continue
            design = np.asarray(row[kind], float).reshape(-1, feature_count)
            components = len(design)
            if fit_offsets:
                extra = compositions[index:index+1] if kind == "energy" else np.zeros((components, len(species)))
                design = np.column_stack((design, extra))
            if kind == "energy":
                design = design/len(atoms)
            if not np.isfinite(design).all():
                raise FloatingPointError("Physical fitting rows or targets are nonfinite.")
            if reference_weight:
                reference_norms[fold] = np.hypot(reference_norms[fold],
                    np.sqrt(reference_weight/components)*np.linalg.norm(design[:, :feature_count], axis=0))
            if weight:
                # Targets are read only for rows that enter the fit.
                target = np.asarray(atoms.arrays[key] if kind == "forces" else atoms.info[key], float).reshape(-1)
                if kind == "energy":
                    target = (target-compositions[index]@offsets)/len(atoms)
                if target.shape != (components,) or not np.isfinite(target).all():
                    raise FloatingPointError("Physical fitting rows or targets are nonfinite.")
                blocks.append(np.sqrt(weight/components)*np.column_stack((design, target)))
        # Sequential tall-skinny QR: Demmel et al., arXiv:0809.2407, §§2,4.
        # Independent implementation. Keep the target column to preserve the
        # complete residual norm; no basis coordinate is selected or removed.
        if external:
            for block in blocks:
                full_rows[row_offset:row_offset + len(block)] = block / np.sqrt(len(frames))
                row_offset += len(block)
        else:
            factors[fold] = np.linalg.qr(np.vstack((factors[fold], *blocks)), mode="r")
    cv = request["cross_validation"]
    trials = []
    fold_penalty_scales = []
    if cv is not None:
        training_factors = [np.linalg.qr(np.vstack([factor for index, factor in enumerate(factors)
                                                   if index != held]), mode="r")
                            for held in range(fold_count)]
        fold_penalty_scales = [np.linalg.norm(np.delete(reference_norms, held, axis=0), axis=0)
                               /np.sqrt(len(frames)-counts[held]) if normalization else np.ones(feature_count)
                               for held in range(fold_count)]
        for alpha in cv["alphas"]:
            errors = []
            for held in range(fold_count):
                beta, _ = _solve_physical_ridge(training_factors[held], len(frames)-counts[held],
                                               feature_count, alpha, fold_penalty_scales[held])
                residual = factors[held][:, :width]@beta-factors[held][:, width]
                errors.append(float(residual@residual)/counts[held])
            trials.append({"alpha": alpha, "fold_objectives": errors,
                           "mean_objective": float(np.average(errors, weights=counts))})
        alpha = min(trials, key=lambda row: (row["mean_objective"], row["alpha"]))["alpha"]
    else:
        alpha = request["regularization"]
    penalty_scales = (np.linalg.norm(reference_norms, axis=0)/np.sqrt(len(frames))
                      if normalization else np.ones(feature_count))
    if external:
        full_rows.setflags(write=False)
        design, target = full_rows[:, :width], full_rows[:, width]
        regressor.fit(design, target)
        if not hasattr(regressor, "coef_"):
            raise ValueError("External regressor has no coef_; supply a linear estimator with fit_intercept=False. Nonlinear estimators cannot be saved as LinearModel coefficients.")
        beta = np.asarray(regressor.coef_, dtype=np.float64)
        if beta.shape != (width,) or not np.isfinite(beta).all():
            raise ValueError("External regressor coef_ must be a finite scalar-output vector matching the compiler design columns.")
        intercept = np.asarray(getattr(regressor, "intercept_", 0.), dtype=float)
        if intercept.size != 1 or not np.isfinite(intercept).all() or np.any(intercept != 0):
            raise ValueError("External regressor returned a nonzero intercept; set fit_intercept=False.")
        for start in range(0, row_count, 4096):
            block = design[start:start + 4096]
            prediction = np.asarray(regressor.predict(block), dtype=float)
            linear = block @ beta
            if prediction.shape != linear.shape or not np.isfinite(prediction).all() or not np.allclose(prediction, linear, rtol=1e-10, atol=1e-12):
                raise ValueError("External predict(X) must equal X @ coef_ for a portable LinearModel; nonlinear estimators and feature-transforming pipelines are unsupported.")
        scale = np.ones(width)
        conditioning = None
        unobserved = np.flatnonzero(np.linalg.norm(design[:, :feature_count], axis=0) == 0).tolist()
    else:
        all_factors = np.linalg.qr(np.vstack(factors), mode="r")
        beta, scale = _solve_physical_ridge(all_factors, len(frames), feature_count, alpha, penalty_scales)
        scaled_rows = all_factors[:, :width]/np.sqrt(len(frames))/scale
        scaled_gram = scaled_rows.T@scaled_rows
        spectrum = np.linalg.eigvalsh((scaled_gram+scaled_gram.T)*.5)
        conditioning = {'matrix': 'training_scaled_unregularized_normal_matrix',
            'minimum_eigenvalue': float(spectrum[0]), 'maximum_eigenvalue': float(spectrum[-1]),
            'condition_number': float(spectrum[-1]/spectrum[0]) if spectrum[0] > 0 else None,
            'used_for_basis_selection': False}
        unobserved = np.flatnonzero(np.linalg.norm(all_factors[:, :feature_count], axis=0) == 0).tolist()
    final_offsets = {s: float(offsets[i] + (beta[feature_count+i] if fit_offsets else 0.)) for i, s in enumerate(species)}
    metadata = {"fit_method": "external" if external else "ridge",
        "objective": "external_estimator_defined" if external else "physical_mse",
        "design_row_weighting": "physical_mse",
        **({} if external else {"alpha": float(alpha)}),
        "numerical_solver": "external_full_weighted_design" if external else "streamed_augmented_qr",
        "structure_count": len(frames), "fit_E0": fit_offsets, "per_species_E0_eV": final_offsets,
        "weights": {key: request[name] for key, name in (("energy", "energy_weight"), ("forces", "force_weight"), ("stress", "stress_weight"))},
        **({"weight_keys": dict(weight_keys), "weighted_structure_counts": {
            kind: int(np.count_nonzero(fit_weights[:, column])) for column, kind in enumerate(kinds)}}
           if weight_keys else {}),
        "coordinate_penalty_metric": ("external_estimator_defined_including_E0_corrections" if external else "training_normalized_diagonal" if normalization
                                      else "euclidean_in_saved_compiler_coordinates"),
        "coefficient_penalty_scales": penalty_scales.tolist(),
        "normalization_weights": reference_weights if normalization else None,
        "unobserved_training_columns": unobserved,
        "conditioning": conditioning,
        "numerical_column_scales": scale.tolist(), "scaling_source": "fitting_structures_only",
        "cross_validation": None if cv is None else {"settings": cv, "fold_indices": folds.tolist(), "trials": trials,
            "training_penalty_scales": [values.tolist() for values in fold_penalty_scales]},
        "reference_energy_targets": {"enabled": True, "reference_energies": final_offsets,
                                     "target_convention": "E_target = E_raw - sum_type(n_type * E_ref[type])"}}
    if external:
        metadata["external_regressor"] = estimator_metadata
        metadata["design_allocation"] = {"rows": row_count, "columns": width,
            "actual_X_y_bytes": full_rows.nbytes, "max_design_bytes": request["max_design_bytes"],
            "additional_estimator_workspace_bounded": False,
            "row_scaling": "sqrt(weight / target_components / training_structures)"}
        metadata["coefficient_penalty_scales"] = None
    if basis.source == "density" and not getattr(basis, "_compiler_scalar", False):
        source_runtime = basis._descriptor.ace_descriptor.calculator.evaluator.site_basis.source_runtime_report()
        metadata["source_runtime"] = source_runtime
        basis._resolved["source_runtime"] = dict(source_runtime)
    if basis.source == "tagged_star":
        model._fitted = {"kind": "tagged_star_scalar_v5", "beta": beta[:feature_count].tolist(),
                         "fit_metadata": metadata}
    elif getattr(basis, "_compiler_scalar", False):
        metadata["compiler_hash"] = basis._shell_compiler_hash
        weights = beta[:feature_count]
        if hasattr(basis, "_center_selection"):
            from .basis_selection import selected_runtime_weights
            metadata["basis_selection"] = basis._center_selection
            metadata["selected_coefficients"] = weights.tolist()
            weights = selected_runtime_weights(basis, weights).reshape(-1)
        model._fitted = {"beta": weights, "fit_metadata": metadata}
    elif basis.source == "tagged_cauchy_image":
        evaluator = basis._descriptor.metadata["tagged_cauchy_image_evaluator"]
        if hasattr(basis, "_center_selection"):
            from .basis_selection import selected_runtime_weights
            values = selected_runtime_weights(basis, beta[:feature_count])
            metadata["basis_selection"] = basis._center_selection
            metadata["selected_coefficients"] = beta[:feature_count].tolist()
        else:
            values = beta[:feature_count].reshape(len(species), len(labels))
        fitted = TaggedCauchyImageLinearModel(evaluator, {s: values[i] for i, s in enumerate(species)}, final_offsets)
        if hasattr(basis, "_center_selection"):
            from .basis_selection import selected_support_groups
            fitted._set_support_groups(selected_support_groups(basis, beta[:feature_count]))
        fitted.fit_metadata = metadata
        fitted._ye3t_linear_fit_metadata = dict(metadata)
        model._fitted = fitted
    else:
        descriptor = basis._descriptor
        fitted = LinearACEScalarModelBundle(settings=descriptor.settings,
            site_basis_config=descriptor.site_basis_config, descriptor_specs=descriptor.descriptor_specs,
            weight=beta[:feature_count], bias=0., basis_mode=None, fit_method=metadata["fit_method"], fit_metadata=metadata)
        _bind_density_public_labels(basis, fitted)
        model._fitted = fitted
    model.reference_energies = final_offsets
    return model
