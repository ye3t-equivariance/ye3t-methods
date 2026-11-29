"""Compiler-owned scalar moment features and their shared linear runtime.

The energy readout uses S_q-trivial, L=0, even multiplets. Internal Cauchy
Young types remain compiler-selected. No quadratic neural readout is inserted.
Unfiltered C2 density uses the same execution and derivative path with zero
retained tags. Its source and labels remain ordinary density throughout.
"""

from copy import deepcopy
from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list

from ye3t import couplings, YE3TRepresentation
from ye3t.couplings.construction_policy import CONSTRUCTION_BACKENDS, resolve_construction_backend
from .config import (BasisResolution, CoupledFactorCataloguePreview, _keys, _rank_map,
                     _radial_config, _catalogue_limits, uses_compiler_scalar_config)


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _json_chunks(value):
    """Canonical model JSON with one compiler source resident at a time."""
    if isinstance(value, Mapping):
        if "coordinates" in value and "coefficient" in value:
            # One exact monomial record is bounded by its factor list. Encode
            # it in one call while keeping source/descriptor collections streamed.
            yield _bytes(value)
            return
        yield b"{"
        for index, key in enumerate(sorted(value)):
            if index:
                yield b","
            # Rank-indexed config maps use integer keys. Match json.dumps'
            # quoted-key convention as well as its ordering.
            name = key if isinstance(key, str) else _bytes(key).decode()
            yield _bytes(name)
            yield b":"
            yield from _json_chunks(value[key])
        yield b"}"
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if isinstance(value, (tuple, list)) and all(
                item is None or isinstance(item, (str, bool, int, float)) for item in value):
            # Numerical execution vectors need no recursive per-number encoder.
            # Bound each temporary while preserving canonical JSON exactly.
            yield b"["
            for begin in range(0, len(value), 4096):
                if begin:
                    yield b","
                yield _bytes(value[begin:begin+4096])[1:-1]
            yield b"]"
            return
        yield b"["
        for index in range(len(value)):
            if index:
                yield b","
            # Index directly: iterator/enumerate state can retain an entire
            # completed source while the following source is decoded.
            yield from _json_chunks(value[index])
        yield b"]"
    else:
        yield _bytes(value)


def _model_hash(value):
    digest = hashlib.sha256()
    for chunk in _json_chunks(value):
        digest.update(chunk)
    return digest.hexdigest()


def _catalogue_content_hash(compiled):
    """Compare exact source content across optional reference-table storage.

    Check all original hashes first. Coupling hashes include upstream storage
    choices; requests, labels, exact physical maps and validation fields must
    agree with the current canonical compiler independently of those choices.
    """
    body = {key: value for key, value in compiled.items() if key != "self_hash"}
    if _model_hash(body) != compiled["self_hash"]:
        raise ValueError("Scalar moment saved source hash differs from canonical construction.")
    sources = body.pop("sources")
    source_hashes = []
    for index in range(len(sources)):
        source = sources[index]
        physical = {key: value for key, value in source.items() if key != "self_hash"}
        if _model_hash(physical) != source["self_hash"]:
            raise ValueError("Scalar moment saved source map hash differs from canonical construction.")
        physical.pop("coupling_hash", None)
        source_hashes.append(_model_hash(physical))
        del physical, source
    body["sources"] = source_hashes
    return _model_hash(body)


def resolve_shell_basis(config, representation, runtime):
    """Normalize the source and selections without resolving coupling labels."""
    if not isinstance(representation, YE3TRepresentation):
        raise TypeError("Scalar moment basis needs ye3t.YE3TRepresentation.from_config(...).")
    _keys(config, {"single_factors", "tensor_product", "catalogue"}, "basis")
    _keys(config["tensor_product"], {"kind"}, "tensor_product")
    source_kind = config["tensor_product"]["kind"]
    if not uses_compiler_scalar_config(config):
        raise ValueError("Compiler scalar sources require shell_density or unfiltered C2 density.")
    shell = source_kind == "shell_density"
    factors = config["single_factors"]
    _keys(factors, {"species", "radial", "chemical"}, "single_factors")
    species = tuple(factors["species"])
    if not species or any(not isinstance(x, str) or not x for x in species) or len(set(species)) != len(species):
        raise ValueError("Scalar moment species must be a nonempty unique sequence.")
    if factors.get("chemical", {"kind": "explicit"}) != {"kind": "explicit"}:
        raise ValueError("Scalar moment linear models currently require explicit chemistry.")
    radial = factors["radial"]
    _keys(radial, {"family", "cutoff_A", "bonds", "directed_bonds", "shells", "orthogonalization", "include_background"}
          if shell else {"family", "cutoff_A", "bonds", "directed_bonds"}, "radial")
    # Cutoffs only rescale physical radii. Shell windows and the compiler's
    # normalized shell transform remain shared in dimensionless r/r_cut.
    radial_cutoffs = _radial_config({"family": "shifted_jacobi", **{
        key: radial[key] for key in ("cutoff_A", "bonds", "directed_bonds") if key in radial}}, species)
    cutoff = radial_cutoffs["cutoff_A"]
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Scalar moment cutoff_A must be finite and positive.")
    if (representation.group != "O3" or representation.subspace != "full"
            or representation.factorization != "cauchy" or representation.L != 0 or representation.parity != "even"):
        raise ValueError("Scalar moment linear energy requires Cauchy factorization, L=0 and even parity.")
    if any(representation.parent_partition(n) != (n,) for n in representation.ranks):
        raise ValueError("Commuting shell products require the symmetric complete-factor parent.")
    if representation.hidden_sectors is not None:
        raise ValueError("A fixed linear basis has no hidden sectors.")
    from ye3t.couplings.catalogue_inputs import _channel_partition_catalogue

    catalogue = _channel_partition_catalogue(deepcopy(config["catalogue"]))
    _keys(catalogue, {"ranks", "nmax_per_rank", "lmax_per_rank", "max_source_blocks",
        "source_block_partitions_by_rank", "shell_occupancies_by_rank", "source_contents_by_rank",
        "explicit_labels", "generated_ranks", "l_mean_max_per_rank", "role_block_partitions_by_rank"}, "catalogue")
    ranks, lmax = _catalogue_limits(catalogue, representation)
    if ranks != tuple(representation.ranks):
        raise ValueError("Scalar moment catalogue ranks must match representation.ranks.")
    nmax = _rank_map(catalogue["nmax_per_rank"], ranks, "nmax_per_rank", 1)
    explicit = None
    if "explicit_labels" in catalogue:
        if not shell or "source_contents_by_rank" in catalogue:
            raise ValueError("Friendly shell labels require shell_density and replace the advanced source_contents_by_rank input.")
        from ye3t.couplings.catalogue_inputs import normalize_explicit_labels
        explicit = normalize_explicit_labels(catalogue.pop("explicit_labels"), species=species,
            source_family_id=radial["family"])
        if any(row["rank"] not in ranks or any(channel["l"] > lmax[row["rank"]]
               for channel in row["channels"]) or any(row.get("tag_counts", (0,))) for row in explicit):
            raise ValueError("Explicit shell contents require configured ranks/angular limits and zero atom tags.")
    elif "generated_ranks" in catalogue:
        raise ValueError("generated_ranks selects the generated part of an explicit/generated union.")
    catalogue.update(ranks=list(ranks), nmax_per_rank=nmax, lmax_per_rank=lmax)
    capacity = representation.to_dict()["uncoupled_factor_inputs"]
    for rank in ranks:
        if (("eta_count_per_rank" in capacity
             and nmax[rank] > capacity["eta_count_per_rank"][rank])
                or lmax[rank] > capacity["l_max_per_rank"][rank]):
            raise ValueError("Scalar moment catalogue exceeds representation input capacity; update uncoupled_factor_inputs to cover its radial and angular channels.")
    for name in ("eta_max_per_rank", "retained_max_per_rank"):
        if name in capacity:
            catalogue[name] = capacity[name]
    _keys(runtime, {"device", "dtype", "evaluator", "neighbors", "compiled_cache_dir", "cache",
                    "construction", "resource_limits"}, "runtime")
    construction = runtime.get("construction", {})
    _keys(construction, {"backend", "coefficient_layout"}, "runtime.construction")
    layout = construction.get("coefficient_layout", "auto")
    if not isinstance(layout, str) or layout not in {"auto", "factorized", "expanded"}:
        raise ValueError("runtime.construction.coefficient_layout must be auto, factorized, or expanded.")
    if layout != "auto":
        raise ValueError("Shell density coefficient_layout overrides are not integrated; use coefficient_layout='auto'.")
    construction = {key: value for key, value in construction.items() if key != "coefficient_layout"}
    backend = construction.get("backend", "auto")
    if not isinstance(backend, str) or backend not in CONSTRUCTION_BACKENDS:
        raise ValueError("runtime.construction.backend must be auto, cpp, or python.")
    limits = runtime.get("resource_limits", {})
    _keys(limits, {"maximum_fixed_contents"}, "runtime.resource_limits")
    limit = limits.get("maximum_fixed_contents", 4096)
    if type(limit) is not int or limit < 1:
        raise ValueError("runtime.resource_limits.maximum_fixed_contents must be a positive integer.")
    cache = runtime.get("cache", {})
    if (not isinstance(cache, dict) or set(cache) - {"mode", "directory"}
            or cache.get("mode", "auto") not in {"auto", "off", "read_only", "refresh"}):
        raise ValueError("Scalar moment cache accepts directory and mode=auto/off/read_only/refresh.")
    if runtime.get("dtype", "float64") != "float64":
        raise ValueError("Scalar moment linear fitting uses float64.")
    device = str(runtime.get("device", "cpu"))
    if device != "cpu" and not device.startswith("cuda"):
        raise ValueError("Scalar moment device must be cpu or cuda.")
    evaluator = runtime.get("evaluator", "auto")
    if evaluator not in {"auto", "native", "torch"} or runtime.get("neighbors", "ase") != "ase":
        raise ValueError("Scalar moment runtime uses auto/native/torch evaluation and ASE neighbors.")
    radial_count = max(max(nmax.values()), max((channel["radial_channel"] + 1
        for row in explicit or () for channel in row["channels"]), default=0))
    source = (couplings.shell_filtered_source_plan(radial["family"], radial_count,
        max(lmax.values()), radial["shells"], radial.get("orthogonalization"),
        evaluation_coordinates="physical_shells", include_background=radial.get("include_background", False),
        cache_dir=cache.get("directory"), cache_mode=cache.get("mode"))
        if shell else None)
    selection = representation.to_dict().get("source_sectors")
    if selection is None:
        selection = {"young_lambda": "symmetric_only", "L": [0], "parity": "even"}
    from ye3t.couplings.sector_selection import normalize_sector_selection
    selection = normalize_sector_selection(selection)
    if (selection["young_lambda"] != "symmetric_only" or selection["parity"] != "even"
            or selection.get("L", [selection.get("L_max")]) != [0]):
        raise ValueError("Linear scalar energy needs shell-symmetric L=0 even source sectors; internal Young types are selected by intermediates.")
    catalogue.update(source_family_id=source["family_id"] if shell else radial["family"],
        tag_counts=[0], input_Lmax=0, source_sectors=selection,
        intermediate_selection=representation.to_dict()["intermediates"])
    if shell:
        catalogue.update(source_family_plan=source,
            basis_coordinates="formal_cauchy", shell_role_action="permutation")
    center_requests = {}
    if explicit is not None:
        def additions(center=None):
            result = {}
            for row in explicit:
                if center is not None and row["center"] != center:
                    continue
                result.setdefault(str(row["rank"]), []).append({
                    "channels": [{**channel, "source_family_id": source["family_id"]} for channel in row["channels"]],
                    "block_sizes": row["block_sizes"], "tag_counts": [0],
                    **({"intermediates": row["intermediates"]} if "intermediates" in row else {})})
            return result
        catalogue.setdefault("generated_ranks", list(ranks))
        center_requests = {center: couplings.tagged_cauchy_carriers_request(
            catalogue={**catalogue, "additional_source_contents_by_rank": additions(center)}, species=species)
            for center in species}
        catalogue["additional_source_contents_by_rank"] = additions()
    request = couplings.tagged_cauchy_carriers_request(catalogue=catalogue, species=species)
    payload = {"source": source_kind, "species": species, "cutoff_A": cutoff,
        **({"pair_cutoffs_A": {key: row["cutoff_A"] for key, row in radial_cutoffs["pair_parameters"].items()}}
           if "pair_parameters" in radial_cutoffs else {}),
        "representation": representation.to_dict(), "request": request,
        "runtime": {"device": device, "dtype": "float64", "evaluator": evaluator, "neighbors": "ase",
                    **({"construction": {"backend": backend}} if construction else {}),
                    **({"resource_limits": limits} if limits else {})},
        "components": [{"name": source_kind, "kind": source_kind}],
        "warnings": [], "capability_report": {"basis_create_available": True,
            "requested_neighbors": "ase", "component_count_status": {source_kind: "structural_preflight"}},
        **({"center_requests": center_requests} if center_requests else {})}
    encoded = _bytes(payload)
    return BasisResolution(encoded.decode(), hashlib.sha256(encoded).hexdigest())


def initialize_shell_basis(basis, config, representation, runtime):
    resolution = resolve_shell_basis(config, representation, runtime)
    basis.source = resolution.to_dict()["source"]
    basis._compiler_scalar = True
    basis.elements = tuple(resolution.to_dict()["species"])
    basis.cutoff = resolution.to_dict()["cutoff_A"]
    basis.backend = runtime.get("evaluator", "auto")
    basis._resolution = resolution
    basis._resolved = resolution.to_dict()
    basis._catalogue = CoupledFactorCataloguePreview(resolution=resolution)
    basis._construction = {"basis": deepcopy(config), "representation": representation.to_dict(),
                           "runtime": deepcopy(runtime)}
    basis._descriptor = None
    basis._labels = ()
    basis._shell_compiled = None
    basis._shell_compiler_hash = None
    return basis


def _resolve_shell_coordinates(basis):
    """Validate exact compiler coordinates at the build or saved-model boundary."""
    report = basis.catalogue._coordinate_report()
    if not report["multiplet_count"] or report["physical_image_rank"] != report["multiplet_count"]:
        raise ValueError("Scalar moment basis needs a nonempty independent physical scalar image.")
    basis._resolved["multiplet_count"] = report["multiplet_count"]
    if "center_coordinates" in report:
        basis._resolved["center_coordinates"] = report["center_coordinates"]
    # The model format records the identity of the resolved coordinate catalogue.
    # Retain the historical hash inputs for existing weights and model files.
    saved_resolution = {key: value for key, value in basis._resolved.items() if key != "center_requests"}
    saved_resolution["capability_report"] = {**saved_resolution["capability_report"],
        "component_count_status": {basis.source: "exact_compiler_count"}}
    basis._shell_resolution_sha256 = hashlib.sha256(_bytes(saved_resolution)).hexdigest()


@torch.inference_mode(False)
def materialize_shell_basis(basis, *, catalogue=False):
    # Persistent compiler tensors also serve later force/Jacobian requests.
    if basis._descriptor is not None and (not catalogue or basis._shell_compiled is not None):
        return
    from ye3t.cache.artifacts import YE3TArtifactStore

    requested = basis._resolved["runtime"].get("construction", {}).get("backend", "auto")
    backend = resolve_construction_backend(requested, family="shell" if basis.source == "shell_density" else "density_multipole")
    if not hasattr(basis, "_shell_resolution_sha256"):
        _resolve_shell_coordinates(basis)
    source_plan = basis.catalogue._union_plan()
    store = YE3TArtifactStore()
    cache_dir = basis._construction["runtime"].get("compiled_cache_dir")
    if cache_dir is None and store.mode != "off":
        cache_dir = store.directory / "source_catalogues"
    if catalogue:
        # Export and saved-map verification need the exact canonical sources.
        # Evaluation reuses the compiler's persistent numerical schedule.
        materialize_shell_basis(basis)
        compiled = source_plan.materialize(construction_backend=backend,
            cache_dir=cache_dir, stream_sources=store.mode != "off")
        # Explicit exact-map verification retains the expanded representation.
        # Its storage identity differs from the factorized execution artifact.
        basis._shell_compiled = compiled
        return
    graph = source_plan.materialize(construction_backend=backend, cache_dir=cache_dir,
        graph_options={"target_L": 0, "parity": 1, "hidden_channels": 4,
                       "support_realization": "ordered_tags"})
    plan = graph["source_plan"]
    bind_shell_runtime(basis, plan)


def bind_shell_runtime(basis, plan):
    """Bind compiler-owned execution maps without reconstructing source terms."""
    # TODO: Reduce cold/reloaded shell setup and first-use latency through
    # compatible immutable numerical bindings shared across Basis objects.
    # Preserve source coordinates, derivatives and native execution dispatch.
    from .linear import FeatureLabel
    from .atomistic.tagged_cauchy_carriers import _TaggedCauchyOccurrenceSource
    if not hasattr(basis, "_shell_resolution_sha256"):
        _resolve_shell_coordinates(basis)
    if len(plan["schedules"]) != 1:
        raise ValueError("Scalar moment energy must have one zero-tag source schedule.")
    inventory = plan["schedules"][0]["inventory"]
    if len({row["label"]["coordinate_id"] for row in inventory}) != len(inventory):
        raise ValueError("Scalar moment execution repeats an independent coordinate")
    if any(tuple(row["component_slice"]) != (i, i+1) for i, row in enumerate(inventory)):
        raise ValueError("Scalar moment execution has invalid component ordering")
    coordinate_channels = ({coordinate: record["request"]["channels"]
        for record in basis.catalogue._coordinate_report()["selected_records"]
        for coordinate in record["request"]["selected_coordinates"]}
        if basis.source == "density" else {})
    labels = []
    for row in inventory:
        label = row["label"]
        invariant_action = (tuple(label["shell_partition"]) == (label["shell_role_degree"],)
            if basis.source == "shell_density" else
            label["tag_count"] == 0 and tuple(label["tag_partition"]) == ())
        if (label["target_L"] != 0 or label["target_parity"] != 1
                or not invariant_action
                or row["component_slice"][1] - row["component_slice"][0] != 1):
            raise ValueError("Scalar moment scalar coefficient cannot weight a non-invariant multiplet.")
        fields = {"N": sum(label["block_sizes"]), "L": 0, "parity": "even", "compiler_label": label}
        if basis.source == "density":
            fields["radial_indices"] = tuple(channel["radial_channel"]
                for channel, size in zip(coordinate_channels[label["coordinate_id"]], label["block_sizes"], strict=True)
                for _ in range(size))
            fields["input_angular_momenta"] = tuple(channel["l"]
                for channel, size in zip(coordinate_channels[label["coordinate_id"]], label["block_sizes"], strict=True)
                for _ in range(size))
        labels.append(FeatureLabel(len(labels), basis.source, label["coordinate_id"], fields))
    if len(labels) != basis._resolved["multiplet_count"]:
        raise ArithmeticError("Scalar moment coefficient count differs from the independent plan.")
    device = basis._resolved["runtime"]["device"]
    if basis.backend == "auto":
        from ye3t.runtime.execution_plan import _prebuilt_extension, _NATIVE_EXECUTION_PLAN_ABI

        extension = _prebuilt_extension()
        available = (extension is not None
                     and extension.core_abi_version() >= _NATIVE_EXECUTION_PLAN_ABI
                     and (torch.device(device).type == "cpu" or extension.has_cuda()))
        basis.backend = "native" if available else "torch"
    source = _TaggedCauchyOccurrenceSource(plan["schedules"], basis.elements, basis.cutoff,
        pair_cutoffs_A=basis._resolved.get("pair_cutoffs_A"),
        backend="reference" if basis.backend == "torch" else "native", dtype=torch.float64).to(device)
    basis._descriptor = source
    basis._labels = tuple(labels)
    basis._shell_compiler_hash = plan["source_catalogue_hash"]
    basis._shell_runtime_plan = plan
    if "center_coordinates" in basis._resolved:
        from .basis_selection import bind_selected_shell_centers
        bind_selected_shell_centers(basis)


def _batched_shell_gradients(source, density, types, displacement, edges, derivatives, stress, *, edge_rows=False):
    """Native dB/dA adjoints contracted with reusable per-edge derivatives.

    The compiler supplies every polynomial coefficient. The core batched
    product-rule kernel shares its input across output seeds. Compute each
    physical factor's Cartesian derivatives once, then apply the explicit
    chain rule for positions and homogeneous strain. Periodic images retain
    their displacement in the strain term; self-image position terms cancel.
    Edge rows support full descriptor Jacobians; accumulated rows serve linear
    fitting. Contracted model inference retains its existing autograd path.
    """
    from ye3t.runtime.execution_plan import (
        _shared_monomial_output_tables, symmetric_power_shared_monomial_batched_adjoint)

    program = source.programs["0"]
    columns = source.primitive_indices_0.index_select(0, program.input_components)
    inputs = density.detach().index_select(1, columns)
    displacement = displacement.detach()
    factor_derivatives = source.edge_factor_derivatives(
        displacement, types, edges, len(types)).index_select(1, columns)
    width = program.schedule["output_dimension"]
    # Bound the dense seed and density-adjoint workspace to approximately 32 MiB.
    chunk = max(1, min(32, (32*1024**2)//max(1, len(types)*(width+density.shape[1])*density.element_size())))
    total = width*len(source.species)
    factorized = getattr(program, "factorized", None)
    tables = (tuple(factorized.buffers()) if factorized is not None else
              (program.cpu_counts_joint, program.output_offsets, program.coefficient_terms,
               program.coefficient_outputs, program.coefficient_values))
    versions = tuple(None if value.is_inference() else value._version for value in tables)
    cached = getattr(program, "_shell_gradient_chunks", None)
    if (cached is None or None in versions or cached[1:3] != (versions, chunk)
            or not all(previous is current for previous, current in zip(cached[0], tables))):
        prepared = []
        for begin in range(0, total, chunk):
            selected = torch.arange(begin, min(begin+chunk, total), device=density.device)
            outputs, inverse = torch.unique(selected % width, sorted=True, return_inverse=True)
            if factorized is not None:
                prepared.append((selected, selected % width, width, None))
            else:
                reduced = _shared_monomial_output_tables(*tables[1:], outputs)
                prepared.append((selected, inverse, len(outputs), reduced))
        # Keep original tensor identities/versions to invalidate on replacement
        # or load_state_dict. Cache only row maps, not repeated dense count tables.
        cached = (tables, versions, chunk, prepared)
        program._shell_gradient_chunks = None if None in versions else cached
    # Group edges by their center for matrix products with the center adjoint.
    # These geometry matrices serve every feature chunk; restore original
    # edge order before position/strain accumulation. During preparation,
    # their total storage is at most one additional factor-derivative array.
    edge_chunk = max(1, (32*1024**2)//max(
        1, chunk*(len(columns)+3)*density.element_size()))
    edge_blocks = []
    for first in range(0, len(displacement), edge_chunk):
        last = min(first+edge_chunk, len(displacement))
        centers, inverse_centers = torch.unique(edges[0, first:last], sorted=True, return_inverse=True)
        groups = []
        for center_index, center in enumerate(centers):
            indices = torch.nonzero(inverse_centers == center_index).flatten()
            matrix = factor_derivatives[first:last].index_select(0, indices).permute(1, 0, 2).reshape(
                len(columns), 3*len(indices))
            groups.append((int(center), indices, matrix))
        edge_blocks.append((first, last, groups))
    del factor_derivatives
    for selected, inverse, output_width, reduced in cached[3]:
        size = len(selected)
        seeds = density.new_zeros((size, len(types), output_width))
        rows = torch.arange(size, device=density.device)
        seeds[rows[:, None], torch.arange(len(types), device=density.device)[None, :],
              inverse[:, None]] = (types[None, :] == (selected//width)[:, None]).to(density.dtype)
        adjoint = (factorized.batched_adjoint(inputs, seeds) if factorized is not None else
            symmetric_power_shared_monomial_batched_adjoint(seeds, inputs,
                program.cpu_counts_joint.index_select(0, reduced[0]), *reduced[1:], backend="native"))
        position_gradient = density.new_zeros((size, len(types), 3)) if derivatives else None
        strain_gradient = density.new_zeros((size, 3, 3)) if stress else None
        for first, last, groups in edge_blocks:
            endpoints = edges[:, first:last]
            gradient = density.new_empty((size, last-first, 3))
            for center, indices, matrix in groups:
                values = (adjoint[:, center] @ matrix).reshape(size, len(indices), 3)
                gradient.index_copy_(1, indices, values)
            if edge_rows:
                yield selected, first, last, gradient
            if derivatives:
                position_gradient.index_add_(1, endpoints[0], -gradient)
                position_gradient.index_add_(1, endpoints[1], gradient)
            if stress:
                strain_gradient += torch.einsum("ea,bec->bac", displacement[first:last], gradient)
        if not edge_rows:
            yield ([position_gradient] if derivatives else []) + ([strain_gradient] if stress else [])


@torch.inference_mode(False)
@torch.enable_grad()
def shell_geometry(basis, atoms, derivatives=False, stress=False, coefficients=None):
    """Evaluate canonical site features and their total-energy design rows."""
    # TODO: Profile full-GC pauses and neighbor/primitive allocation costs in
    # repeated shell value and derivative calls. Preserve current GC behavior
    # and the resulting values, forces and stress when optimizing this path.
    materialize_shell_basis(basis)
    if len(atoms) == 0 or set(atoms.get_chemical_symbols()) - set(basis.elements):
        raise ValueError("Scalar moment structures must be nonempty and use the configured species.")
    if stress and atoms.get_volume() <= 0:
        raise ValueError("Scalar moment stress requires a positive cell volume.")
    device = basis._resolved["runtime"]["device"]
    source = basis._descriptor
    native_rows = coefficients is None and source.backend == "native" and torch.device(device).type == "cpu"
    positions = torch.tensor(atoms.positions, dtype=torch.float64, device=device,
                             requires_grad=derivatives and not native_rows)
    types = torch.tensor([basis.elements.index(s) for s in atoms.get_chemical_symbols()], device=device)
    i, j, shifts = neighbor_list("ijS", atoms, basis.cutoff)
    edges = torch.tensor(np.array([i, j]), dtype=torch.long, device=device)
    cell = torch.tensor(atoms.cell.array, dtype=torch.float64, device=device)
    displacement = positions[edges[1]] - positions[edges[0]] + torch.tensor(shifts, dtype=torch.float64, device=device) @ cell
    if len(displacement) and bool((torch.linalg.vector_norm(displacement, dim=-1) == 0).any()):
        raise ValueError("Coincident occurrences are invalid for shell angular factors.")
    strain = torch.zeros((3, 3), dtype=torch.float64, device=device,
                         requires_grad=stress and not native_rows)
    displacement = displacement @ (torch.eye(3, dtype=torch.float64, device=device) + strain)
    edge, density = source.geometry_values(displacement, types, edges, len(atoms))
    support = {"centers": torch.arange(len(atoms), device=device),
               "tag_edges": torch.empty((len(atoms), 0), dtype=torch.long, device=device)}
    values = source(0, edge, density, support, normalized=False)
    sums = torch.stack([values[types == s].sum(0) for s in range(len(basis.elements))]).reshape(-1)
    if coefficients is not None:
        # Inference contracts the linear readout before reverse differentiation.
        # Force fitting differentiates each column to construct its design rows.
        sums = (sums @ torch.as_tensor(coefficients, dtype=sums.dtype, device=sums.device)).reshape(1)
    result = {"values": values.detach().cpu().numpy(), "energy": sums.detach().cpu().numpy()}
    if derivatives or stress:
        variables = ([positions] if derivatives else []) + ([strain] if stress else [])
        force_rows, stress_rows = [], []
        if native_rows:
            for gradients in _batched_shell_gradients(
                    source, density, types, displacement, edges, derivatives, stress):
                if derivatives:
                    force_rows.extend(-gradients[0].detach().cpu().numpy().reshape(len(gradients[0]), -1))
                if stress:
                    matrix = gradients[-1].detach().cpu().numpy() / atoms.get_volume()
                    matrix = (matrix + matrix.transpose(0, 2, 1)) / 2
                    stress_rows.extend(matrix[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]])
        else:
            for component in sums:
                gradients = torch.autograd.grad(component, variables, retain_graph=True)
                if derivatives:
                    force_rows.append(-gradients[0].detach().cpu().numpy().reshape(-1))
                if stress:
                    matrix = gradients[-1].detach().cpu().numpy() / atoms.get_volume()
                    matrix = (matrix + matrix.T) / 2
                    stress_rows.append(matrix[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]])
        if derivatives:
            result["forces"] = np.stack(force_rows, axis=1)
        if stress:
            result["stress"] = np.stack(stress_rows, axis=1)
    if any(not np.isfinite(row).all() for row in result.values()):
        raise FloatingPointError("Scalar moment design rows are nonfinite.")
    return result


@torch.inference_mode(False)
@torch.enable_grad()
def shell_edge_derivatives(basis, atoms):
    """Return site features, edges and per-edge derivatives for Basis.create.

    Each site row depends only on its own edge displacements. Differentiating
    the center sum with respect to edge e therefore retains its center row.
    An explicit derivative request enables differentiation inside a caller's
    no_grad or inference_mode block.
    """
    from .linear import _edge_output_derivatives

    materialize_shell_basis(basis)
    if len(atoms) == 0 or set(atoms.get_chemical_symbols()) - set(basis.elements):
        raise ValueError("Scalar moment structures must be nonempty and use the configured species.")
    device = basis._resolved["runtime"]["device"]
    positions = torch.tensor(atoms.positions, dtype=torch.float64, device=device)
    types = torch.tensor([basis.elements.index(s) for s in atoms.get_chemical_symbols()], device=device)
    i, j, shifts = neighbor_list("ijS", atoms, basis.cutoff)
    edges = torch.tensor(np.array([i, j]), dtype=torch.long, device=device)
    cell = torch.tensor(atoms.cell.array, dtype=torch.float64, device=device)
    displacement = positions[edges[1]] - positions[edges[0]] + torch.tensor(shifts, dtype=torch.float64, device=device) @ cell
    if len(displacement) and bool((torch.linalg.vector_norm(displacement, dim=-1) == 0).any()):
        raise ValueError("Coincident occurrences are invalid for shell angular factors.")
    source = basis._descriptor
    native_rows = source.backend == "native" and torch.device(device).type == "cpu"
    displacement = displacement.detach().requires_grad_(not native_rows)
    edge, density = source.geometry_values(displacement, types, edges, len(atoms))
    support = {"centers": torch.arange(len(atoms), device=device),
               "tag_edges": torch.empty((len(atoms), 0), dtype=torch.long, device=device)}
    values = source(0, edge, density, support, normalized=False)
    if native_rows:
        edge_derivatives = density.new_zeros((len(displacement), values.shape[1], 3))
        for selected, first, last, gradient in _batched_shell_gradients(
                source, density, types, displacement, edges, False, False, edge_rows=True):
            # Central-species design columns have disjoint edge support. Sum
            # them onto the common descriptor axis while retaining edge centers.
            edge_derivatives[first:last].index_add_(1, selected % values.shape[1],
                                                    gradient.permute(1, 0, 2))
    else:
        edge_derivatives = _edge_output_derivatives(values, displacement).detach()
    rows = values.detach().cpu().numpy()
    if not np.isfinite(rows).all() or not bool(torch.isfinite(edge_derivatives).all()):
        raise FloatingPointError("Scalar moment position derivatives are nonfinite.")
    return rows, edges, edge_derivatives


def fit_shell_model(model, frames, regularization, method, sklearn_params,
                    weights, keys, fit_E0):
    from .linear import _fit_sklearn_design

    basis = model.basis
    materialize_shell_basis(basis)
    if not np.isfinite(regularization) or regularization < 0:
        raise ValueError("regularization must be finite and nonnegative.")
    if any(not np.isfinite(w) or w < 0 for w in weights) or not any(weights):
        raise ValueError("Fit weights must be finite and nonnegative with a positive target.")
    if fit_E0 is None:
        fit_E0 = not bool(model.reference_energies)
    if type(fit_E0) is not bool or (fit_E0 and not weights[0]):
        raise ValueError("fit_E0 must be boolean and requires energy targets.")
    species = basis.elements
    offsets = {s: float(model.reference_energies.get(s, 0)) for s in species}
    if set(model.reference_energies) - set(species) or not all(np.isfinite(list(offsets.values()))):
        raise ValueError("Invalid shell reference energies.")
    counts = np.array([[atoms.get_chemical_symbols().count(s) for s in species] for atoms in frames], dtype=float)
    if fit_E0 and np.linalg.matrix_rank(counts) != len(species):
        raise ValueError("Fitting species offsets requires independent training compositions.")
    nf = len(species) * len(basis.labels)
    width = nf + (len(species) if fit_E0 else 0)
    gram, rhs = np.zeros((width, width)), np.zeros(width)
    blocks, nrows, cache_hits = [], 0, 0
    from .atomistic.cache.linear_regression import cached_linear_geometry_row
    identity = _bytes({"source": "shell_linear_design_v1", "cutoff_A": basis.cutoff,
        **({"pair_cutoffs_A": basis._resolved["pair_cutoffs_A"]}
           if "pair_cutoffs_A" in basis._resolved else {}),
        "species": species, "compiler": basis._shell_compiler_hash,
        "forces": bool(weights[1]), "stress": bool(weights[2])})
    for atoms, composition in zip(frames, counts):
        shapes = {"values": (len(atoms), len(basis.labels)), "energy": (nf,)}
        if weights[1]:
            shapes["forces"] = (3*len(atoms), nf)
        if weights[2]:
            shapes["stress"] = (6, nf)
        rows, hit = cached_linear_geometry_row(atoms, identity, shapes,
            lambda: shell_geometry(basis, atoms, bool(weights[1]), bool(weights[2])),
            basis._construction["runtime"].get("cache", {}))
        cache_hits += int(hit)
        for name, weight, key in zip(("energy", "forces", "stress"), weights, keys):
            if not weight:
                continue
            design = rows[name].reshape(-1, nf)
            target = np.asarray(atoms.arrays[key] if name == "forces" else atoms.info[key]).reshape(-1)
            if name == "energy":
                target = target - composition @ np.array(list(offsets.values()))
            if fit_E0:
                extra = composition[None, :] if name == "energy" else np.zeros((len(target), len(species)))
                design = np.column_stack((design, extra))
            design, target = np.sqrt(weight) * design, np.sqrt(weight) * target
            gram += design.T @ design
            rhs += design.T @ target
            nrows += len(target)
            if method != "ridge":
                blocks.append((design, target))
    if method == "ridge":
        penalty = np.r_[np.full(nf, regularization), np.zeros(width-nf)]
        beta = np.linalg.lstsq(gram + np.diag(penalty), rhs, rcond=None)[0]
        metadata = {"fit_method": method, "alpha": regularization, "n_rows": nrows, "n_cols": width}
    else:
        beta, metadata = _fit_sklearn_design(blocks, method, sklearn_params, "species_then_compiler_coordinates_then_offsets")
    if beta.shape != (width,) or not np.isfinite(beta).all():
        raise FloatingPointError("Invalid scalar moment coefficients.")
    model.reference_energies = {s: offsets[s] + (float(beta[nf+k]) if fit_E0 else 0.) for k, s in enumerate(species)}
    metadata.update(fit_E0=fit_E0, compiler_hash=basis._shell_compiler_hash,
        geometry_cache={"hits": cache_hits, "computed": len(frames)-cache_hits},
        design_column_order="species_then_compiler_coordinates", weights=dict(zip(("energy", "forces", "stress"), weights)),
        coordinate_penalty_metric="euclidean_in_saved_compiler_coordinates")
    model._fitted = {"beta": beta[:nf], "fit_metadata": metadata}
    return model


class _ShellLinearCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, model):
        super().__init__()
        self.model = model

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        requested = set(properties or ("energy", "forces"))
        if "stress" in requested and atoms.cell.rank != 3:
            raise ValueError("Scalar moment linear stress requires a three-dimensional cell")
        beta = self.model._fitted["beta"]
        rows = shell_geometry(self.model.basis, atoms, "forces" in requested, "stress" in requested, coefficients=beta)
        energy = float(rows["energy"][0]) + sum(self.model.reference_energies.get(s, 0) for s in atoms.get_chemical_symbols())
        self.results = {"energy": energy, "free_energy": energy}
        if "forces" in rows:
            self.results["forces"] = rows["forces"].reshape(-1, 3)
        if "stress" in rows:
            self.results["stress"] = rows["stress"][:, 0]


def shell_calculator(model, device=None, evaluator=None):
    """Choose inference hardware while preserving source and coefficient identity."""
    from .linear import Basis, LinearModel
    runtime = deepcopy(model.basis._construction["runtime"])
    if device is not None:
        runtime["device"] = device
    if evaluator is not None:
        runtime["evaluator"] = evaluator
    if runtime != model.basis._construction["runtime"]:
        materialize_shell_basis(model.basis)
        construction = model.basis._construction
        basis = Basis.from_config(construction["basis"],
            representation=YE3TRepresentation.from_config(construction["representation"]), runtime=runtime)
        _restore_saved_coefficient_request(basis, model.basis._resolved["request"])
        bind_shell_runtime(basis, model.basis._shell_runtime_plan)
        selected = LinearModel(basis, reference_energies=model.reference_energies)
        selected._fitted = model._fitted
        model = selected
    return _ShellLinearCalculator(model)


def write_shell_model(model, path):
    materialize_shell_basis(model.basis)
    target = Path(path)
    if not target.suffix:
        target = target.with_suffix(".ye3t.json")
    if not target.name.endswith(".ye3t.json"):
        raise ValueError("Scalar moment linear models use .ye3t.json files.")
    construction = deepcopy(model.basis._construction)
    construction["runtime"].pop("compiled_cache_dir", None)
    if "cache" in construction["runtime"]:
        construction["runtime"]["cache"].pop("directory", None)
    execution = {"schema": "ye3t_compiler_scalar_execution_v1",
        "request": model.basis._resolved["request"], "source_plan": model.basis._shell_runtime_plan}
    execution["self_hash"] = _model_hash(execution)
    payload = {"schema": ("ye3t_methods_shell_linear_v2" if model.basis.source == "shell_density"
                          else "ye3t_methods_compiler_scalar_linear_v2"), "construction": construction,
        "resolution_sha256": model.basis._shell_resolution_sha256,
        "compiler_sha256": execution["self_hash"],
        "compiled_catalogue": execution,
        "coordinate_ids": [x.identity for x in model.labels],
        "beta": np.asarray(model._fitted["beta"]).tolist(),
        "reference_energies": model.reference_energies,
        "fit_metadata": deepcopy(model._fitted["fit_metadata"])}
    resolved_fit = payload["fit_metadata"].get("resolved_fit_config")
    if resolved_fit is not None:
        resolved_fit["construction"]["runtime"].pop("compiled_cache_dir", None)
        if "cache" in resolved_fit["construction"]["runtime"]:
            resolved_fit["construction"]["runtime"]["cache"].pop("directory", None)
        payload["fit_metadata"]["resolved_fit_config_sha256"] = hashlib.sha256(_bytes(resolved_fit)).hexdigest()
    payload["self_hash"] = _model_hash(payload)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as stream:
        for chunk in _json_chunks(payload):
            stream.write(chunk)
        stream.write(b"\n")
    return target


def read_shell_model(payload):
    """Consume the reader-owned JSON payload after verifying its exact maps."""
    from .linear import Basis, LinearModel

    if set(payload) != {"schema", "construction", "resolution_sha256", "compiler_sha256", "compiled_catalogue",
                        "coordinate_ids", "beta", "reference_energies", "fit_metadata", "self_hash"}:
        raise ValueError("Scalar moment saved model has unsupported or missing fields.")
    body = {k: v for k, v in payload.items() if k != "self_hash"}
    if _model_hash(body) != payload.get("self_hash"):
        raise ValueError("Scalar moment model hash mismatch.")
    if payload["compiled_catalogue"]["self_hash"] != payload["compiler_sha256"]:
        raise ValueError("Scalar moment saved source, coordinates or compiler identity differs from canonical construction.")
    runtime_saved = payload["schema"].endswith("_v2")
    saved_request = deepcopy(payload["compiled_catalogue"]["request"])
    execution = payload["compiled_catalogue"] if runtime_saved else None
    saved_content = (None if runtime_saved else _catalogue_content_hash(payload["compiled_catalogue"]))
    if runtime_saved and (execution.get("schema") != "ye3t_compiler_scalar_execution_v1" or
            _model_hash({key: value for key, value in execution.items() if key != "self_hash"}) != execution["self_hash"]):
        raise ValueError("Scalar moment execution differs from canonical construction.")
    # LinearModel.read owns this decoded object. Release both references before
    # reconstructing canonical sources, retaining the checked content digest.
    del body
    del payload["compiled_catalogue"]
    construction = deepcopy(payload["construction"])
    version = "v2" if runtime_saved else "v1"
    expected_schema = ("ye3t_methods_shell_linear_"+version
        if construction["basis"]["tensor_product"]["kind"] == "shell_density"
        else "ye3t_methods_compiler_scalar_linear_"+version)
    if payload["schema"] != expected_schema:
        raise ValueError("Saved scalar model schema differs from its physical source.")
    basis = Basis.from_config(construction["basis"],
        representation=YE3TRepresentation.from_config(construction["representation"]), runtime=construction["runtime"])
    _restore_saved_coefficient_request(basis, saved_request)
    _resolve_shell_coordinates(basis)
    saved_resolution = basis._shell_resolution_sha256
    # Verify the saved training/runtime identity before choosing portable CPU
    # inference. CUDA can be selected explicitly on the ASE calculator.
    if construction["runtime"].get("device", "cpu") != "cpu":
        construction["runtime"]["device"] = "cpu"
        basis = Basis.from_config(construction["basis"],
            representation=YE3TRepresentation.from_config(construction["representation"]), runtime=construction["runtime"])
        _restore_saved_coefficient_request(basis, saved_request)
        _resolve_shell_coordinates(basis)
    if runtime_saved:
        if _bytes(execution["request"]) != _bytes(basis._resolved["request"]):
            raise ValueError("Scalar moment execution request differs from canonical construction.")
        expected = {label["coordinate_id"]: label for label in basis.catalogue._union_plan().iter_labels()}
        inventory = [row for schedule in execution["source_plan"]["schedules"] for row in schedule["inventory"]]
        if (len(inventory) != len(expected) or
                {row["label"]["coordinate_id"] for row in inventory} != set(expected) or
                any(row["label"]["coordinate_id"] not in expected or
                _bytes(row["label"]) != _bytes(expected[row["label"]["coordinate_id"]]) for row in inventory)):
            raise ValueError("Scalar moment execution labels differ from canonical construction.")
        bind_shell_runtime(basis, execution["source_plan"])
    else:
        materialize_shell_basis(basis, catalogue=True)
    if (saved_resolution != payload["resolution_sha256"]
            or (not runtime_saved and _catalogue_content_hash(basis._shell_compiled) != saved_content)
            or [x.identity for x in basis.labels] != payload["coordinate_ids"]):
        raise ValueError("Scalar moment saved source, coordinates or compiler identity differs from canonical construction.")
    beta = np.asarray(payload["beta"], dtype=float)
    offsets = payload["reference_energies"]
    runtime_width = len(getattr(basis, "_runtime_basis", basis).labels)
    if (beta.shape != (len(basis.elements)*runtime_width,) or not np.isfinite(beta).all()
            or set(offsets) != set(basis.elements) or not np.isfinite(list(offsets.values())).all()):
        raise ValueError("Invalid saved shell weights or species offsets.")
    model = LinearModel(basis, reference_energies=offsets)
    model._fitted = {"beta": beta, "fit_metadata": deepcopy(payload["fit_metadata"])}
    return model


def _restore_saved_coefficient_request(basis, saved_request):
    """Retain a stored copy convention while checking the complete source request."""
    current = basis._resolved["request"]
    if _bytes(current) == _bytes(saved_request):
        return
    if basis.source != "shell_density":
        raise ValueError("Saved scalar request differs from canonical construction.")
    # Only the explicitly stored angular convention may differ from the new
    # default. Every physical/source/selection field must still match.
    catalogue = deepcopy(current["catalogue"])
    historical = saved_request.get("catalogue", {})
    if "angular_basis_backend" in historical:
        catalogue["angular_basis_backend"] = historical["angular_basis_backend"]
    else:
        catalogue.pop("angular_basis_backend", None)
    request = couplings.tagged_cauchy_carriers_request(catalogue=catalogue, species=basis.elements)
    if _bytes(request) != _bytes(saved_request):
        raise ValueError("Saved scalar request differs from canonical construction.")
    resolved = dict(basis._resolved, request=request)
    encoded = _bytes(resolved)
    basis._resolved = resolved
    basis._resolution = BasisResolution(encoded.decode(), hashlib.sha256(encoded).hexdigest())
    basis._catalogue = CoupledFactorCataloguePreview(resolution=basis._resolution)
