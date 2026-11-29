"""Atom/image bindings and geometry for compiler-owned V5 tagged sources."""

from collections.abc import Mapping
import math
import json

import numpy as np
import torch


def materialize(basis):
    """Compile a source only when the compiler proves its independent count."""
    from ye3t import couplings
    from ye3t.couplings.orthogonal_shifted_jacobi import ORTHOGONAL_SHIFTED_JACOBI_SOURCE_FAMILY
    from .linear import FeatureLabel
    from ye3t.runtime.tagged_star import _TaggedStarRuntime

    groups = basis.catalogue.plan().to_dict()["request"]["components"][0]["groups"]
    # Compilation owns the exact-count gate. In particular this operation does
    # not resolve a physical image or discover numerical rank in the adapter.
    compiled = getattr(basis, "_tagged_star_compiled", None)
    if compiled is None:
        compiled = getattr(basis, "_compiled_cauchy_artifact", None)
    if compiled is None:
        records = []
        for group in groups:
            source = couplings.compile(group["request"], construction_backend=
                basis._resolved["runtime"].get("construction", {}).get("backend", "auto"))
            source = source.to_dict() if hasattr(source, "to_dict") else source
            records.append({"center": group["center"], "compiled": source})
        compiled = {"schema": "ye3t_methods_tagged_star_centers_v5", "catalogues": records}
        basis._tagged_star_artifact_validated = True
    if hasattr(compiled, "to_dict"):
        compiled = compiled.to_dict()
    if compiled.get("schema") == "ye3t_tagged_star_source_v5":
        compiled = {"schema": "ye3t_methods_tagged_star_centers_v5",
                    "catalogues": [{"center": None, "compiled": compiled}]}
    if compiled.get("schema") != "ye3t_methods_tagged_star_centers_v5" or any(
            row["compiled"].get("schema") != "ye3t_tagged_star_source_v5" for row in compiled["catalogues"]):
        raise ValueError("V5 tagged sources require canonical V5 compiler artifacts.")
    if any(record["compiled"].get("reference_only", False) or
           record["compiled"].get("certificate", {}).get("independent_per_rank") is not True
           for record in compiled["catalogues"]):
        raise ValueError("Normal V5 basis materialization requires independent_per_rank=True and rejects reference-only artifacts.")
    if not getattr(basis, "_tagged_star_artifact_validated", False):
        for record in compiled["catalogues"]:
            couplings.validate_tagged_cauchy_carriers(record["compiled"])
        basis._tagged_star_artifact_validated = True
    if (len(compiled["catalogues"]) != len(groups) or any(
            record["center"] != group["center"] or
            json.dumps(record["compiled"]["request"], sort_keys=True) != json.dumps(group["request"], sort_keys=True)
            for record, group in zip(compiled["catalogues"], groups))):
        raise ValueError("V5 embedded compiler requests differ from the configured source selection.")
    basis._tagged_star_compiled = compiled
    basis._tagged_star_blocks = tuple((catalogue["center"], block)
        for catalogue in compiled["catalogues"] for block in catalogue["compiled"]["source_blocks"])
    evaluator = basis._resolved["runtime"]["evaluator"]
    backend = "reference"
    if evaluator in {"auto", "native_cpu"}:
        from ye3t.runtime.execution_plan import _prebuilt_extension
        installed_native = _prebuilt_extension() is not None
        if evaluator == "native_cpu" and not installed_native:
            raise RuntimeError("V5 native_cpu requires the installed Core native runtime; select reference for explicit reference execution.")
        if installed_native:
            backend = "native"
    basis._tagged_star_runtimes = tuple(_TaggedStarRuntime(block, dtype=torch.float64, backend=backend)
                                      for center, block in basis._tagged_star_blocks)
    channels, offsets, indices, width = [], {}, [], 0
    for center, block in basis._tagged_star_blocks:
        payload = block["compiled"].get("payload", block["compiled"])
        selected = []
        physical_channels = block.get("source_lift", {}).get("primitive_channels", payload["factorized_schedule"]["channels"])
        for channel in physical_channels:
            identity = (channel["neighbor_species"], channel["radial_channel"], channel["l"], channel["source_family_id"])
            if identity not in offsets:
                offsets[identity] = width
                channels.append(channel)
                width += 2 * int(channel["l"]) + 1
            selected.extend(range(offsets[identity], offsets[identity] + 2 * int(channel["l"]) + 1))
        indices.append(torch.tensor(selected, dtype=torch.long))
    basis._tagged_star_channels = tuple(channels)
    basis._tagged_star_indices = tuple(indices)
    basis._tagged_star_normalizations = tuple(math.sqrt(float(couplings.shifted_jacobi_normalization_squared(
        int(channel["radial_channel"]), int(channel["l"]))))
        if channel["source_family_id"] == ORTHOGONAL_SHIFTED_JACOBI_SOURCE_FAMILY else 1.
        for channel in channels)
    descriptors, offset = [], 0
    for catalogue in compiled["catalogues"]:
        descriptors.extend((catalogue["center"], row, tuple(offset + value for value in row["component_slice"]))
                           for row in catalogue["compiled"]["descriptors"])
        offset += catalogue["compiled"]["component_count"]
    basis._labels = tuple(FeatureLabel(index, "tagged_star", (str(center) + ":" if center is not None else "") + str(row["label"]["coordinate_id"]),
                                      {"compiler_descriptor": row, "central_species": center, "component_slice": span,
                                       "N": row["label"]["rank"], "L": row["label"]["target_L"],
                                       "tag_count": row["label"]["source_tag_count"]})
                          for index, (center, row, span) in enumerate(descriptors))
    basis.source = "tagged_star"
    basis.backend = "native_cpu" if backend == "native" else "reference"


def binding_rows(atoms, bindings, tag_count, edges, shifts):
    """Translate explicit atom/image identities without selecting any tuple."""
    if not tag_count:
        return None
    if not isinstance(bindings, Mapping) or tag_count not in bindings:
        raise ValueError(f"Retained tag_count={tag_count} requires explicit bindings[{tag_count}].")
    selected = bindings[tag_count]
    if not isinstance(selected, Mapping):
        raise ValueError("Each bindings[tag_count] must map centers to ordered occurrences.")
    lookup = {(int(center), int(atom), tuple(int(x) for x in shift)): index
              for index, (center, atom, shift) in enumerate(zip(edges[0], edges[1], shifts))}
    centers, tuples = [], []
    for center, occurrences in selected.items():
        if type(center) is not int or not 0 <= center < len(atoms):
            raise ValueError("A binding center must be a valid atom index.")
        if not isinstance(occurrences, (list, tuple)) or len(occurrences) != tag_count:
            raise ValueError("Bindings need exactly one occurrence per tag.")
        identities = []
        for occurrence in occurrences:
            if (not isinstance(occurrence, (list, tuple)) or len(occurrence) != 2
                    or type(occurrence[0]) is not int or not 0 <= occurrence[0] < len(atoms)
                    or not isinstance(occurrence[1], (list, tuple)) or len(occurrence[1]) != 3
                    or any(type(value) is not int for value in occurrence[1])):
                raise ValueError("Each occurrence must be (atom_index, integer_cell_shift[3]).")
            atom, shift = occurrence[0], tuple(occurrence[1])
            if any(value and not atoms.pbc[axis] for axis, value in enumerate(shift)):
                raise ValueError("An occurrence cannot shift a nonperiodic cell axis.")
            identities.append((atom, shift))
        if len(set(identities)) != tag_count:
            raise ValueError("Retained tags require distinct atom-image identities.")
        try:
            tuples.append([lookup[(center, atom, shift)] for atom, shift in identities])
        except KeyError as error:
            raise ValueError("Bound occurrence is absent from the center's finite cutoff neighborhood.") from error
        centers.append(center)
    return {"centers": torch.tensor(centers, dtype=torch.long),
            "tag_edges": torch.tensor(tuples, dtype=torch.long).reshape(-1, tag_count)}


def geometry(basis, atoms, bindings=None, *, derivatives=False, strain=None, root_masks=None, readout=None):
    """Evaluate packed complete components and optionally position derivatives."""
    from ase.neighborlist import neighbor_list
    from .atomistic.tagged_cauchy_carriers import _TaggedCauchyOccurrenceSource

    if set(atoms.get_chemical_symbols()) - set(basis.elements):
        raise ValueError("Structure contains a species outside the tagged source.")
    i, j, shifts = neighbor_list("ijS", atoms, basis.cutoff, self_interaction=False)
    edge_index = np.stack((i, j))
    positions = torch.tensor(np.asarray(atoms.positions), dtype=torch.float64, requires_grad=bool(derivatives or readout is not None))
    cell = torch.tensor(np.asarray(atoms.cell), dtype=torch.float64)
    displacements = positions[j] + torch.tensor(shifts, dtype=torch.float64) @ cell - positions[i]
    if strain is not None:
        displacements = displacements @ (torch.eye(3, dtype=torch.float64) + strain)
    atom_types = torch.tensor([basis.elements.index(symbol) for symbol in atoms.get_chemical_symbols()])
    component = basis._resolved["components"][0]
    radial = component["single_factors"]["radial"]
    pairs = radial.get("pair_parameters", {})
    cutoffs = torch.tensor([[pairs.get(left + "-" + right, radial)["cutoff_A"]
                             for right in basis.elements] for left in basis.elements], dtype=torch.float64)
    mode = component["tag_realization"]
    if mode != "retained" and bindings is not None:
        raise ValueError("Pooled realizations do not accept retained bindings.")
    if mode == "retained" and bindings is not None:
        expected = {int(block["tag_count"]) for center, block in basis._tagged_star_blocks if int(block["tag_count"])}
        if not isinstance(bindings, Mapping) or any(type(key) is not int or key not in expected for key in bindings):
            raise ValueError("Retained binding keys must be the configured positive tag counts.")
    columns = []
    primitive = (_TaggedCauchyOccurrenceSource.evaluate_primitive_channels(
        displacements, atom_types[i], atom_types[j], basis._tagged_star_channels,
        cutoffs, basis.elements, basis._tagged_star_normalizations) if basis._tagged_star_channels else
        displacements.new_zeros((len(i), 0)))
    for (center, block), runtime, indices in zip(basis._tagged_star_blocks, basis._tagged_star_runtimes, basis._tagged_star_indices):
        phi = primitive[:, indices]
        rows = binding_rows(atoms, bindings, int(block["tag_count"]), edge_index, shifts) if mode == "retained" else None
        if mode == "retained" and rows is None:
            rows = {"centers": torch.arange(len(atoms), dtype=torch.long),
                    "tag_edges": torch.empty((len(atoms), 0), dtype=torch.long)}
        eligibility = None
        if block.get("support_groups"):
            distance = torch.linalg.vector_norm(displacements, dim=-1)
            active = (distance > 0) & (distance < cutoffs[atom_types[i], atom_types[j]])
            eligibility = torch.stack([active & (atom_types[j] == basis.elements.index(group["neighbor_species"]))
                                       for group in block["support_groups"]], dim=1)
        values = runtime(phi, torch.tensor(i, dtype=torch.long), len(atoms), bindings=rows, eligibility=eligibility)
        if mode == "retained":
            values = values.new_zeros((len(atoms), values.shape[1])).index_add(0, rows["centers"], values)
        if center is not None:
            values = values * (atom_types == basis.elements.index(center))[:, None]
        columns.append(values)
    values = torch.cat(columns, dim=1) if columns else positions.new_zeros((len(atoms), 0))
    if readout is not None:
        if derivatives or root_masks is not None:
            raise ValueError("A private scalar readout cannot also request descriptor Jacobians.")
        masks, coefficients = readout
        coefficients = torch.as_tensor(coefficients, dtype=values.dtype, device=values.device)
        if (coefficients.shape != (len(masks), values.shape[1]) or not torch.isfinite(coefficients).all()
                or any(mask.dtype != torch.bool or mask.shape != (len(atoms),) for mask in masks)):
            raise ValueError("Scalar readout coefficients and root masks must match the packed scalar features.")
        energy = (torch.stack([values[mask].sum(0) for mask in masks])*coefficients).sum() + positions.sum()*0
        inputs = (positions,) if strain is None else (positions, strain)
        gradients = torch.autograd.grad(energy, inputs, allow_unused=True)
        position_gradient = gradients[0] if gradients[0] is not None else torch.zeros_like(positions)
        strain_gradient = None if strain is None else gradients[1] if gradients[1] is not None else torch.zeros_like(strain)
        return energy, position_gradient, strain_gradient
    if not derivatives:
        return values
    jacobians = []
    for block_values in columns:
        differentiated = (torch.stack([block_values[mask].sum(0) for mask in root_masks]) if root_masks is not None else
                          block_values.sum(0) if derivatives == "summed" else block_values)
        gradients = []
        for value in differentiated.reshape(-1):
            gradient = (torch.autograd.grad(value, positions, retain_graph=True, allow_unused=True)[0]
                        if value.requires_grad else None)
            gradients.append(torch.zeros_like(positions) if gradient is None else gradient)
        jacobians.append(torch.stack(gradients).reshape(*differentiated.shape, len(atoms), 3) if gradients else
                         values.new_zeros((*differentiated.shape, len(atoms), 3)))
    component_axis = 0 if derivatives == "summed" and root_masks is None else 1
    if jacobians:
        jacobian = torch.cat(jacobians, dim=component_axis)
    else:
        shape = ((len(root_masks), 0) if root_masks is not None else
                 (0,) if derivatives == "summed" else (len(atoms), 0))
        jacobian = values.new_zeros((*shape, len(atoms), 3))
    return values, jacobian


def create(basis, atoms, bindings, derivatives):
    result = geometry(basis, atoms, bindings, derivatives=derivatives)
    if not derivatives:
        return result.detach().numpy()
    values, jacobian = result
    return values.detach().numpy(), jacobian.detach().numpy()


def _scalar_root_masks(basis, atoms):
    """Share scalar-sector validation and the existing readout column order."""
    if basis._resolved["representation"]["parent"]["L"] != 0:
        raise ValueError("Total energy requires scalar trivial retained outputs; complete nontrivial carriers remain available through Basis.create.")
    for feature in basis.labels:
        label = feature._details["compiler_descriptor"]["label"]
        partition = tuple(label.get("tag_partition", ()))
        if len(partition) > 1:
            raise ValueError("Total energy requires trivial tag Young outputs; select symmetric_only in representation.source_sectors.")
    symbols = atoms.get_chemical_symbols()
    center_selected = any(center is not None for center, block in basis._tagged_star_blocks)
    return tuple(torch.tensor([species is None or symbol == species for symbol in symbols], dtype=torch.bool)
                 for species in ((None,) if center_selected else basis.elements))


def design(basis, atoms, bindings, *, forces=False, stress=False):
    """Species-separated scalar energy and exact geometry product derivatives."""
    masks = _scalar_root_masks(basis, atoms)
    strain = torch.zeros((3, 3), dtype=torch.float64, requires_grad=True) if stress else None
    result = geometry(basis, atoms, bindings, derivatives=forces, strain=strain, root_masks=masks if forces else None)
    values, jacobian = result if forces else (result, None)
    if values.shape[1] != len(basis.labels):
        raise ValueError("Total energy requires one component per compiler multiplet.")
    energy, force_columns, stress_columns = [], [], []
    for index, mask in enumerate(masks):
        sums = values[mask].sum(0)
        energy.append(sums.detach().numpy())
        if forces:
            force_columns.append(-jacobian[index].reshape(len(basis.labels), -1).T.detach().numpy())
        if stress:
            if atoms.get_volume() <= 0:
                raise ValueError("Stress requires positive cell volume.")
            columns = []
            for value in sums:
                derivative = torch.autograd.grad(value, strain, retain_graph=True, allow_unused=True)[0] if value.requires_grad else None
                derivative = torch.zeros_like(strain) if derivative is None else derivative
                columns.append((derivative / atoms.get_volume())[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]].detach().numpy())
            stress_columns.append(np.stack(columns, axis=1))
    return {"energy": np.concatenate(energy),
            **({"forces": np.concatenate(force_columns, axis=1)} if forces else {}),
            **({"stress": np.concatenate(stress_columns, axis=1)} if stress else {})}


def fit(model, structures, bindings, regularization, method, weights, keys, *, objective="source_default"):
    """Fit the existing species-linear scalar readout with an explicit ridge."""
    from .linear import _prepared_training_structures
    from .linear_fitting import _solve_physical_ridge
    if objective != "source_default":
        raise ValueError("Configured physical_mse fitting uses the shared physical linear fitter.")
    if not model.basis.labels:
        raise ValueError("V5 scalar fitting requires a nonempty independent compiler inventory.")
    if method != "ridge":
        raise ValueError("V5 scalar fitting currently supports ridge.")
    alpha = float(regularization)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("V5 ridge regularization must be finite and positive.")
    weights = tuple(float(value) for value in weights)
    if any(not np.isfinite(value) or value < 0 for value in weights) or not any(weights):
        raise ValueError("Fit weights must be finite, nonnegative, and nonzero in total.")
    frames = tuple(structures)
    supplied = (None,) * len(frames) if bindings is None else tuple(bindings)
    if len(supplied) != len(frames):
        raise ValueError("fit bindings must contain one mapping per structure.")
    prepared = _prepared_training_structures(frames, *keys, weights[1], weights[2])
    matrices, targets = [], []
    for atoms, bound in zip(prepared, supplied):
        rows = design(model.basis, atoms, bound, forces=bool(weights[1]), stress=bool(weights[2]))
        reference = sum(model.reference_energies.get(symbol, 0.) for symbol in atoms.get_chemical_symbols())
        labels = (np.asarray([atoms.info[keys[0]] - reference]),
                  atoms.arrays.get(keys[1]), atoms.info.get(keys[2]))
        for name, weight, target in zip(("energy", "forces", "stress"), weights, labels):
            if weight:
                matrix = np.atleast_2d(rows[name])
                target = np.asarray(target, dtype=float).reshape(-1)
                if matrix.shape[0] != len(target) or not np.isfinite(target).all():
                    raise ValueError("Target shape or values differ from the scalar design.")
                scale = math.sqrt(weight)
                matrices.append(scale * matrix)
                targets.append(scale * target)
    if not matrices:
        raise ValueError("Fit requires labelled structures.")
    matrix, target = np.concatenate(matrices), np.concatenate(targets)
    factor = np.linalg.qr(np.column_stack((matrix, target)), mode="r")
    beta, _ = _solve_physical_ridge(factor, 1, matrix.shape[1], alpha)
    model._fitted = {"kind": "tagged_star_scalar_v5", "beta": beta.tolist(),
                     "regularization": alpha, "weights": weights, "keys": keys, "fit_metadata": {}}
    return model


def predict(model, atoms, bindings):
    masks = _scalar_root_masks(model.basis, atoms)
    beta = np.asarray(model._fitted["beta"], dtype=float)
    if beta.shape != (len(masks)*len(model.basis.labels),) or not np.isfinite(beta).all():
        raise ValueError("Scalar readout coefficient shape or values differ from the compiler inventory.")
    stress = bool(np.asarray(atoms.pbc).any())
    if stress and atoms.get_volume() <= 0:
        raise ValueError("Stress requires positive cell volume.")
    strain = torch.zeros((3, 3), dtype=torch.float64, requires_grad=True) if stress else None
    energy, position_gradient, strain_gradient = geometry(model.basis, atoms, bindings, strain=strain,
        readout=(masks, beta.reshape(len(masks), len(model.basis.labels))))
    reference = sum(model.reference_energies.get(symbol, 0.) for symbol in atoms.get_chemical_symbols())
    return {"energy": float(energy.detach()) + reference,
            "forces": -position_gradient.detach().numpy(),
            **({"stress": strain_gradient.detach().numpy()[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]/atoms.get_volume()}
               if stress else {})}


def calculator(model, bindings):
    """Attach the supplied retained argument mapping to an ASE evaluator."""
    from copy import deepcopy
    from ase.calculators.calculator import Calculator, all_changes

    class _TaggedStarCalculator(Calculator):
        implemented_properties = ["energy", "forces", "stress"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = predict(model, self.atoms, selected)

    selected = deepcopy(bindings)
    return _TaggedStarCalculator()


def read_model(payload):
    """Replay embedded canonical maps after one integrity validation."""
    from ye3t import YE3TRepresentation
    from ye3t.couplings import validate_tagged_cauchy_carriers
    from .linear import Basis, LinearModel

    construction = payload["construction"]
    for catalogue in payload["compiled"]["catalogues"]:
        validate_tagged_cauchy_carriers(catalogue["compiled"])
    versions = set()
    for catalogue in payload["compiled"]["catalogues"]:
        request = catalogue["compiled"]["request"]
        versions.add(request.get("catalogue", request).get("angular_basis_backend", "normalized_cg_paths_v1"))
    if len(versions) != 1:
        raise ValueError("Saved V5 catalogues must use one matching outer-tree convention.")
    version, = versions
    from copy import deepcopy
    basis_config = deepcopy(construction["basis"])
    for component in basis_config.get("components", {"main": basis_config}).values():
        if component.get("tensor_product", {}).get("tag_realization") is not None:
            settings = component.setdefault("catalogue", {})
            if settings.get("angular_basis_backend", version) != version:
                raise ValueError("Saved V5 configuration and embedded coefficient tree conventions differ.")
            settings["angular_basis_backend"] = version
    basis = Basis.from_config(basis_config,
        representation=YE3TRepresentation.from_config(construction["representation"]),
        runtime=construction["runtime"])
    basis._tagged_star_compiled = payload["compiled"]
    basis._tagged_star_artifact_validated = True
    basis._materialize_configured()
    model = LinearModel(basis, reference_energies=payload["reference_energies"])
    model._fitted = payload["fitted"]
    center_selected = any(center is not None for center, block in basis._tagged_star_blocks)
    width = len(basis.labels) * (1 if center_selected else len(basis.elements))
    beta = np.asarray(model._fitted["beta"], dtype=float)
    if (model._fitted.get("kind") != "tagged_star_scalar_v5" or
            beta.shape != (width,) or not np.isfinite(beta).all()):
        raise ValueError("Saved V5 scalar coefficient shape or values differ from the compiler inventory.")
    return model
