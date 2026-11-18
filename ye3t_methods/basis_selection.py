"""Root-chemistry binding of compiler-selected scalar coordinates.

The evaluator stores one union catalogue. Each center's selected coordinates
are fixed sparse maps into that catalogue. Fitting uses the selected columns;
export preserves occurrence support when folding species-resolved weights.
"""

from copy import copy, deepcopy
import json
import numpy as np


def bind_selected_centers(basis, compiled, *, saved=None):
    from .linear import FeatureLabel, _tagged_labels
    if saved is None:
        from ye3t.couplings import count, plan, compile
        from ye3t.couplings.lifted_cauchy_scalar import _exact_scalar_from_payload
        from .config import _explicit_tagged_request
        component = basis._resolved["components"][0]
        columns, labels = [], []
        for center_index, center in enumerate(basis.elements):
            report = count(_explicit_tagged_request(basis._resolved, component, center))
            if not report.exact_image_dimension:
                continue
            selected = compile(plan(report))
            coordinates = selected.coordinates_in(compiled)
            selected_labels = _tagged_labels(selected.payload["image_coordinate_provenance"], None,
                selected.payload["raw_labels"], selected.payload["raw_from_image"])
            support = selected.occurrence_support()["alternatives_per_feature"]
            for label, terms, alternatives in zip(selected_labels, coordinates["rows"], support, strict=True):
                index = len(columns)
                columns.append({"center_index": center_index,
                    "occurrence_alternatives": alternatives,
                    "terms": [[term["feature_index"], float(_exact_scalar_from_payload(term["coefficient"]))]
                              for term in terms]})
                details = deepcopy(label._details)
                details["central_species"] = center
                identity = center + ":" + details["compiler_coordinate_provenance"]["coordinate_id"]
                labels.append(FeatureLabel(index, basis.source, identity, details).as_dict())
        saved = {"schema": "ye3t_root_selected_scalar_coordinates_v2",
                 "compiler_hash": compiled.self_hash,
                 "runtime_width": len(compiled.payload["moment_schedules"]),
                 "species": list(basis.elements), "columns": columns, "labels": labels}
        saved = json.loads(json.dumps(saved, allow_nan=False))
    _install_selection(basis, saved, compiled.self_hash, len(compiled.payload["moment_schedules"]),
        coordinate_ids=tuple(row["coordinate_id"] for row in compiled.payload["image_coordinate_provenance"]),
        runtime_support=compiled.occurrence_support()["alternatives_per_feature"])


def bind_selected_shell_centers(basis):
    """Bind existing formal shell coordinate IDs; no basis conversion is needed."""
    from .linear import FeatureLabel
    runtime_labels = basis._labels
    by_id = {label.identity: index for index, label in enumerate(runtime_labels)}
    columns, labels = [], []
    for center_index, center in enumerate(basis.elements):
        for coordinate in basis._resolved["center_coordinates"][center]:
            index = by_id[coordinate]
            label = runtime_labels[index]
            details = deepcopy(label._details)
            details["central_species"] = center
            labels.append(FeatureLabel(len(columns), basis.source, center + ":" + coordinate, details).as_dict())
            columns.append({"center_index": center_index, "terms": [[index, 1.0]]})
    saved = {"schema": "ye3t_root_selected_scalar_coordinates_v1",
        "compiler_hash": basis._shell_compiler_hash, "runtime_width": len(runtime_labels),
        "species": list(basis.elements), "columns": columns, "labels": labels}
    _install_selection(basis, json.loads(json.dumps(saved)), basis._shell_compiler_hash, len(runtime_labels))


def _install_selection(basis, saved, compiler_hash, runtime_width, *, coordinate_ids=None, runtime_support=None):
    from .linear import FeatureLabel
    saved = deepcopy(saved)
    if (saved.get("schema") not in {"ye3t_root_selected_scalar_coordinates_v1", "ye3t_root_selected_scalar_coordinates_v2"} or
            saved["compiler_hash"] != compiler_hash or
            saved["runtime_width"] != runtime_width or
            tuple(saved["species"]) != basis.elements or
            len(saved["columns"]) != len(saved["labels"])):
        raise ValueError("Saved root selection differs from the compiler catalogue.")
    for column, label in zip(saved["columns"], saved["labels"], strict=True):
        if (type(column["center_index"]) is not int or not 0 <= column["center_index"] < len(basis.elements)
                or not column["terms"] or any(type(index) is not int or
                    not 0 <= index < saved["runtime_width"] or not np.isfinite(value)
                    for index, value in column["terms"])):
            raise ValueError("Invalid root-selected coordinate map.")
        if coordinate_ids is not None:
            terms = column["terms"]
            source_id = label.get("compiler_coordinate_provenance", {}).get("coordinate_id")
            if "occurrence_alternatives" not in column:
                if (saved["schema"] != "ye3t_root_selected_scalar_coordinates_v1" or
                        len(terms) != 1 or terms[0][1] != 1.0 or source_id != coordinate_ids[terms[0][0]]):
                    raise ValueError("Root-selected coordinate conversion requires compiler occurrence support.")
                column["occurrence_alternatives"] = runtime_support[terms[0][0]]
            from .atomistic.tagged_cauchy_image import _validate_occurrence_alternatives
            _validate_occurrence_alternatives(column["occurrence_alternatives"], len(basis.elements))
    runtime = copy(basis)
    basis._runtime_basis = runtime
    basis._center_selection = deepcopy(saved)
    basis._labels = tuple(FeatureLabel(row["feature_index"], row["source"], row["identity"],
                          {key: value for key, value in row.items() if key not in {"feature_index", "source", "identity"}})
                          for row in saved["labels"])


def selected_design_rows(basis, rows):
    """Map species-separated evaluator rows to the selected fitting columns."""
    selection = basis._center_selection
    width = selection["runtime_width"]
    result = {}
    for key, values in rows.items():
        output = np.zeros((*values.shape[:-1], len(selection["columns"])), dtype=np.float64)
        for index, column in enumerate(selection["columns"]):
            start = column["center_index"] * width
            for feature, coefficient in column["terms"]:
                output[..., index] += coefficient * values[..., start + feature]
        result[key] = output
    return result


def selected_runtime_weights(basis, weights):
    """Apply the transpose map once, retaining the native artifact format."""
    selection = basis._center_selection
    values = np.zeros((len(basis.elements), selection["runtime_width"]), dtype=np.float64)
    for weight, column in zip(weights, selection["columns"], strict=True):
        for feature, coefficient in column["terms"]:
            values[column["center_index"], feature] += coefficient * weight
    return values


def selected_site_rows(basis, values, symbols, counts=None):
    """Bind the central species without treating it as a neighbor factor."""
    output = np.zeros((*values.shape[:-1], len(basis._center_selection["columns"])), dtype=np.float64)
    symbols = np.asarray(symbols)
    for index, column in enumerate(basis._center_selection["columns"]):
        mask = symbols == basis.elements[column["center_index"]]
        if "occurrence_alternatives" in column:
            if counts is None:
                raise ValueError("Selected tagged rows require actual occurrence counts.")
            mask &= np.any(np.all(counts[:, None, :] >= np.asarray(column["occurrence_alternatives"])[None, :, :], axis=-1), axis=-1)
        for feature, coefficient in column["terms"]:
            output[mask, ..., index] += coefficient * values[mask, ..., feature]
    return output


def selected_create(basis, atoms, derivatives):
    runtime = basis._runtime_basis
    if runtime.source == "tagged_cauchy_image":
        values, edges, _, gradients = selected_geometry(basis, atoms, bool(derivatives))
        if not derivatives:
            return values
        from .linear import _position_jacobian_from_edges
        mode = "summed" if derivatives == "summed" else "full"
        return values, _position_jacobian_from_edges(gradients, edges, len(atoms), mode).cpu().numpy()
    if not derivatives:
        return selected_site_rows(basis, runtime.create(atoms), atoms.get_chemical_symbols())
    import torch
    from .linear import _position_jacobian_from_edges
    values, edges, edge_derivatives = runtime._edge_position_derivatives(atoms)
    values = selected_site_rows(basis, values, atoms.get_chemical_symbols())
    center_symbols = np.asarray(atoms.get_chemical_symbols())[edges[0].cpu().numpy()]
    gradients = selected_site_rows(basis, edge_derivatives.cpu().numpy().transpose(0, 2, 1), center_symbols)
    gradients = torch.as_tensor(gradients.transpose(0, 2, 1), dtype=edge_derivatives.dtype,
                                device=edge_derivatives.device)
    mode = "summed" if derivatives == "summed" else "full"
    jacobian = _position_jacobian_from_edges(gradients, edges, len(atoms), mode)
    return values, jacobian.cpu().numpy()


def selected_geometry(basis, atoms, derivatives=True):
    """Apply compiler support on each center before any spatial reduction."""
    import torch
    runtime = basis._runtime_basis
    evaluator = (runtime._loaded_tagged_model.evaluator if hasattr(runtime, "_loaded_tagged_model")
                 else runtime._descriptor.metadata["tagged_cauchy_image_evaluator"])
    symbols = atoms.get_chemical_symbols()
    types = torch.tensor([evaluator.type_map[name] for name in symbols], dtype=torch.long)
    with torch.no_grad():
        edges, displacement, values, gradients = evaluator.materialize(
            np.asarray(atoms.positions), types, cell=np.asarray(atoms.cell),
            pbc=np.asarray(atoms.pbc), derivatives=derivatives)
        counts = evaluator._occurrence_counts(edges[0], displacement, types[edges[1]], len(atoms), types).cpu().numpy()
    values = selected_site_rows(basis, values.cpu().numpy(), symbols, counts)
    if derivatives:
        centers = edges[0].cpu().numpy()
        rows = selected_site_rows(basis, gradients.cpu().numpy().transpose(0, 2, 1),
                                  np.asarray(symbols)[centers], counts[centers])
        gradients = torch.as_tensor(rows.transpose(0, 2, 1), dtype=gradients.dtype, device=gradients.device)
    return values, edges, displacement, gradients


def selected_support_groups(basis, weights):
    """Fold selected weights only within identical source-support conditions."""
    groups = {}
    for weight, column in zip(weights, basis._center_selection["columns"], strict=True):
        key = (column["center_index"], tuple(tuple(row) for row in column["occurrence_alternatives"]))
        values = groups.setdefault(key, np.zeros(basis._center_selection["runtime_width"]))
        for feature, coefficient in column["terms"]:
            values[feature] += weight * coefficient
    return [{"center_index": center, "alternatives": [list(row) for row in alternatives],
             "terms": [[int(index), float(values[index])] for index in np.flatnonzero(values)]}
            for (center, alternatives), values in groups.items() if np.any(values)]


def selected_geometry_row(basis, atoms, forces, stress):
    """Reuse analytic edge derivatives after the selected-source mask."""
    from .atomistic.cache.linear_regression import cached_linear_geometry_row
    from .linear import _position_jacobian_from_edges
    width = len(basis.labels)
    shapes = {"energy": (width,), **({"forces": (3 * len(atoms), width)} if forces else {}),
              **({"stress": (6, width)} if stress else {})}
    identity = json.dumps({"source": "root_selected_support_rows_v1", "basis": basis.resolution.sha256,
                           "forces": forces, "stress": stress}, sort_keys=True).encode()
    def evaluate():
        values, edges, displacement, gradients = selected_geometry(basis, atoms, forces or stress)
        result = {"energy": values.sum(axis=0)}
        if forces:
            jacobian = _position_jacobian_from_edges(gradients, edges, len(atoms), "summed").cpu().numpy()
            result["forces"] = -jacobian.reshape(width, -1).T
        if stress:
            volume = atoms.get_volume()
            if volume <= 0:
                raise ValueError("Stress fitting requires positive cell volume.")
            tensor = np.einsum("ea,efb->abf", displacement.cpu().numpy(), gradients.cpu().numpy()) / volume
            result["stress"] = tensor[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        return result
    cache = getattr(basis, "_construction", {}).get("runtime", {}).get("cache", {})
    return cached_linear_geometry_row(atoms, identity, shapes, evaluate, cache)[0]
