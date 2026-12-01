"""Freeze compiler-owned scalar source programs for the native model reader."""

import numpy as np

from ye3t.runtime.factorized_polynomial import freeze_cauchy_native_tables


def _native_linear_payload(model):
    """Bind fitted readout columns to the exact scalar numerical programs.

    This is an offline layout operation. The resulting arrays are the same
    normalized real-form coefficients used by the Core native runtime. Native
    execution must still validate the source kind before accepting the file.
    """
    basis = model.basis
    if model._fitted is None:
        raise RuntimeError("Fit or load a scalar model before native export.")
    if basis.source not in {"tagged_star", "shell_density", "density"} or (
            basis.source == "density" and not getattr(basis, "_compiler_scalar", False)):
        raise ValueError("This native layout covers V5 tagged, shell and compiler scalar density models.")
    species = tuple(basis.elements)
    blocks = []
    if basis.source == "tagged_star":
        if not getattr(basis, "_tagged_star_artifact_validated", False):
            from .tagged_star import materialize
            materialize(basis)
        compiled = basis._tagged_star_compiled
        if any(row["compiled"].get("reference_only") or
               row["compiled"]["certificate"].get("independent_per_rank") is not True
               for row in compiled["catalogues"]):
            raise ValueError("Native V5 export requires exact independent coordinates.")
        selected_centers = any(center is not None for center, _ in basis._tagged_star_blocks)
        beta = np.asarray(model._fitted["beta"], dtype=float)
        width = len(basis.labels)
        expected = width if selected_centers else len(species)*width
        if beta.shape != (expected,) or not np.isfinite(beta).all():
            raise ValueError("Fitted V5 readout does not match its root selection and independent catalogue.")
        indices_iter = iter(basis._tagged_star_indices)
        catalogue_offset = 0
        for catalogue in compiled["catalogues"]:
            center = catalogue["center"]
            for source in catalogue["compiled"]["source_blocks"]:
                indices = next(indices_iter)
                columns = [catalogue_offset + column for descriptor in source["inventory"]
                           for column in range(*descriptor["component_slice"])]
                if len(columns) != source["compiled"]["component_count"]:
                    raise ValueError("V5 block readout columns differ from the compiler inventory.")
                blocks.append({"center": center, "rank": source["rank"],
                    "tag_count": source["tag_count"],
                    "effective_tag_count": source["effective_tag_count"],
                    "source_realization": source["source_realization"],
                    "source_lift": source.get("source_lift", {}),
                    "support_groups": source.get("support_groups", ()),
                    "support_requirements": source.get("support_requirements", ()),
                    "pooling_zero_columns": source.get("pooling_zero_columns", ()),
                    "pooling_terms": ([{"weight": weight,
                        "collision_groups": [list(group) for group in partition if len(group) > 1]}
                        for partition, weight in _native_pooling_terms(source)]
                        if source["source_realization"]["tag_realization"] == "pooled_distinct" else []),
                    "output_columns": source.get("output_columns"),
                    "primitive_component_indices": indices.tolist(),
                    "readout_columns": columns,
                    "tables": freeze_cauchy_native_tables(
                        source["compiled"].get("payload", source["compiled"])["factorized_schedule"])})
            catalogue_offset += catalogue["compiled"]["component_count"]
        if sorted(column for block in blocks for column in block["readout_columns"]) != list(range(width)):
            raise ValueError("V5 readout columns do not cover the independent catalogue once.")
        beta_rows = ([beta.tolist() for _ in species] if selected_centers else
                     beta.reshape(len(species), width).tolist())
        readout_scope = "center_selected_shared" if selected_centers else "per_species"
        primitive_channels = basis._tagged_star_channels
        radial_normalizations = basis._tagged_star_normalizations
        radial_source = basis._resolved["components"][0]["single_factors"]["radial"]
    else:
        from .shell_linear import materialize_shell_basis
        materialize_shell_basis(basis)
        schedules = basis._shell_runtime_plan["schedules"]
        if len(schedules) != 1 or schedules[0]["tag_count"] != 0:
            raise ValueError("Native scalar shell layout requires one zero-tag schedule.")
        schedule = schedules[0]
        beta = np.asarray(model._fitted["beta"], dtype=float)
        width = len(basis.labels)
        if beta.shape != (len(species)*width,) or not np.isfinite(beta).all():
            raise ValueError("Fitted shell readout does not match the independent catalogue.")
        columns = [column for descriptor in schedule["inventory"]
                   for column in range(*descriptor["component_slice"])]
        if columns != list(range(len(basis.labels))):
            raise ValueError("Shell readout columns differ from the compiler inventory.")
        source = basis._descriptor
        program = source.programs["0"]
        primitive_indices = source.primitive_indices_0.index_select(
            0, program.input_components).tolist()
        if len(primitive_indices) != schedule["input_dimension"]:
            raise ValueError("Shell source bindings differ from the compiler schedule.")
        blocks.append({"center": None, "rank": None, "tag_count": 0,
            "effective_tag_count": 0,
            "source_realization": {"tag_realization": "pooled_all_assignments",
                                   "background_policy": "inclusive"},
            "primitive_component_indices": primitive_indices,
            "readout_columns": columns,
            "tables": freeze_cauchy_native_tables(schedule)})
        primitive_channels = basis._descriptor.channels
        radial_normalizations = basis._descriptor.radial_normalizations
        radial_source = schedule["radial_source"]
        beta_rows = beta.reshape(len(species), width).tolist()
        readout_scope = "per_species"
    return {"schema": "ye3t_lammps_canonical_linear_source_program_v1",
        "source_kind": basis.source, "species_order": list(species),
        "cutoff_A": basis.cutoff,
        "pair_cutoffs_A": basis._resolved.get("pair_cutoffs_A"),
        "primitive_channels": list(primitive_channels),
        "radial_normalizations": list(radial_normalizations),
        "radial_source": radial_source,
        "angular_real_forms": _native_real_forms(primitive_channels),
        "readout_scope": readout_scope,
        "coordinate_ids": [label.identity for label in basis.labels],
        "beta": beta_rows,
        "reference_energies": dict(model.reference_energies),
        "blocks": blocks}


def _native_pooling_terms(block):
    from ye3t.runtime.tagged_star import _weighted_partitions

    if block.get("source_lift", {}).get("realized_as") == "independent_product_moments":
        return ()
    return tuple(_weighted_partitions(int(block["effective_tag_count"])))


def _native_real_forms(channels):
    from ye3t.core.tesseral import _real_form_rows

    forms = []
    for ell in sorted({int(channel["l"]) for channel in channels}):
        width = 2*ell+1
        matrix = np.zeros((width, width), dtype=np.complex128)
        for row, entries in enumerate(_real_form_rows(ell)):
            for column, value, phase in entries:
                matrix[row, column] = float(value)*1j**phase
        inverse = matrix.conj().T
        forms.append({"l": ell, "complex_to_real": [
            [[float(value.real), float(value.imag)] for value in row]
            for row in inverse]})
    return forms
