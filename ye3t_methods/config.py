"""Shared resolver for standardized representation and basis inputs."""

from collections import namedtuple
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import math
from numbers import Integral
import numpy as np

from ye3t import YE3TRepresentation
from ye3t.core.basis.validation import (
    count_canonical_leaf_labelings,
    iter_canonical_leaf_labelings,
)
from ye3t.couplings.construction_policy import CONSTRUCTION_BACKENDS


def preset_config(kind, *, species, cutoff_A):
    """Purpose: Return an editable seven-section rank-one-to-four configuration.

    Mathematical condition: The existing resolver and compiler own admissibility.
    Inputs: Basis kind, ordered chemical species and a positive global cutoff.
    Outputs: A detached dictionary with editable pair and rank settings.
    Does not: Construct coefficients or select fitted hyperparameters.

    ``kind`` is ``density``, ``tagged`` or ``shell_density``. These are finite
    starting catalogues, with explicit nonuniform limits and no feature-count
    clipping. Edit the returned dictionary before constructing the public
    representation and Basis objects. Pair cutoffs initially share cutoff_A;
    edit individual bonds for the intended system. No coefficients are built.
    """
    if kind not in {"density", "tagged", "shell_density"}:
        raise ValueError("preset kind must be density, tagged, or shell_density.")
    if (not isinstance(species, (tuple, list)) or not species or
            any(not isinstance(value, str) or not value for value in species) or
            len(set(species)) != len(species)):
        raise ValueError("preset species must be a nonempty sequence of unique names.")
    cutoff = float(cutoff_A)
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("preset cutoff_A must be finite and positive.")
    radial = {
        "family": "shifted_jacobi", "cutoff_A": cutoff,
        "bonds": {left + "-" + right: {"cutoff_A": cutoff}
                  for index, left in enumerate(species) for right in species[index:]},
    }
    product = {"kind": kind}
    catalogue = {
        "nmax_per_rank": {1: 3, 2: 2, 3: 1, 4: 1},
        "source_block_partitions_by_rank": {
            1: [[1]], 2: [[2], [1, 1]], 3: [[3], [2, 1]], 4: [[4], [2, 2]],
        },
    }
    if kind == "tagged":
        product.update(tag_realization="pooled_all_assignments", background_policy="inclusive",
                       pooling_normalization="ordered",
                       tag_counts_per_rank={1: [1], 2: [2], 3: [2], 4: [2]})
    elif kind == "shell_density":
        radial.update(
            family="shell_filtered_chebyshev_c2_v1",
            shells={"kind": "softmax_gaussian", "centers": [0.4, 0.75], "width": 0.18},
            orthogonalization={"scope": "joint_source", "factorization": "cholesky"},
        )
    return {
        "metadata": {"schema": "ye3t_config_v1", "name": kind + "_preset",
                     "status": "experimental"},
        "representation": {
            "group": "O3", "ranks": [1, 2, 3, 4],
            "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
            "factorization": "cauchy", "subspace": "full",
            "uncoupled_factor_inputs": {
                "eta_max_per_rank": {1: 1, 2: 2, 3: 2, 4: 2},
                "l_max_per_rank": {1: 0, 2: 2, 3: 1, 4: 1},
            },
            "intermediates": {"young_kappa": "all_valid",
                              "block_rotation": {"policy": "all_valid"}},
            **({"source_sectors": {"young_lambda": "symmetric_only", "L": [0]}}
               if kind == "tagged" else {}),
        },
        "basis": {
            "single_factors": {"species": list(species), "radial": radial,
                               "chemical": {"kind": "explicit"}},
            "tensor_product": product, "catalogue": catalogue,
        },
        "runtime": {"construction": {"backend": "auto"},
                    "evaluator": "auto", "neighbors": "ase", "device": "cpu",
                    "dtype": "float64", "cache": {"mode": "auto"}},
        "model": {
            "kind": "linear",
            "fit": {"solver": "ridge", "objective": "physical_mse", "alpha": 1e-8,
                    "coefficient_penalty": "training_normalized",
                    "weights": {"energy": 0.1, "forces": 1.0}},
            "reference_energy": {"per_species_E0_eV": {name: 0.0 for name in species},
                                 "fit_E0": True},
        },
        "targets": {"energy": "energy", "forces": "forces", "stress": None},
        "validation": {"checks": ["force_fd", "round_trip"]},
    }


class BasisResolution(namedtuple("BasisResolutionFields", "payload_json sha256")):
    """Purpose: Hold a frozen normalized basis request and capability report.

    Mathematical contract: The hash binds physical source records and the
    rank-resolved representation before descriptor compilation.
    Inputs: Canonical JSON and its SHA-256 identity from the resolver.
    Outputs: Detached decoded views, warnings, and capability status.
    Does not: Materialize coefficients during resolution.
    """

    def to_dict(self):
        return json.loads(self.payload_json)

    @property
    def warnings(self):
        return tuple(self.to_dict()["warnings"])

    @property
    def capability_report(self):
        """Frozen resolution capabilities; Basis.resolved reports current readiness."""
        return self.to_dict()["capability_report"]

    def __repr__(self):
        payload = self.to_dict()
        names = tuple(row["name"] for row in payload["components"])
        return (f"BasisResolution(sha256={self.sha256}, components={names}, "
                f"warnings={len(payload['warnings'])}, "
                f"snapshot_create_available={payload['capability_report']['basis_create_available']})")

    __str__ = __repr__


def _keys(value, allowed, name):
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"{name} has unsupported fields: {sorted(unknown)!r}.")


def _integer(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not a boolean.")
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    raise TypeError(f"{name} must be an integer.")


def _integer_key_map(value, name):
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    result = {}
    for raw_key, item in value.items():
        key = _integer(raw_key, f"{name} key")
        if key in result:
            raise ValueError(f"{name} contains duplicate normalized key {key}.")
        result[key] = item
    return result


def _rank_map(value, ranks, name, minimum):
    from ye3t.representation_config import _rank_map as resolve_rank_map
    return dict(resolve_rank_map(value, tuple(ranks), name, minimum))


def _radial_config(raw, species=None):
    # Pair entries override global defaults. Resolve once in species order;
    # adapters consume the same directed table for evaluation and export.
    if isinstance(raw, Mapping) and ("bonds" in raw or "directed_bonds" in raw):
        if species is None or ("bonds" in raw and "directed_bonds" in raw):
            raise ValueError("radial requires species and one of bonds or directed_bonds.")
        field = "bonds" if "bonds" in raw else "directed_bonds"
        overrides = raw[field]
        if not isinstance(overrides, Mapping) or not overrides:
            raise ValueError(f"radial.{field} must be a nonempty species-pair mapping.")
        defaults = {key: value for key, value in raw.items() if key != field}
        directed = {}
        for key, values in overrides.items():
            pair = key.split("-") if isinstance(key, str) else ()
            if len(pair) != 2 or any(value not in species for value in pair):
                raise ValueError(f"radial.{field}.{key}: use configured species as 'center-neighbor'.")
            _keys(values, {"cutoff_A", "cutoff_width_A", "lambda"}, f"radial.{field}.{key}")
            pairs = [tuple(pair)] if field == "directed_bonds" else {tuple(pair), tuple(reversed(pair))}
            for left, right in pairs:
                name = left + "-" + right
                if name in directed and directed[name] != values:
                    raise ValueError(f"Conflicting radial.bonds entries for {name}; use directed_bonds for asymmetric parameters.")
                directed[name] = dict(values)
        table = {}
        for left in species:
            for right in species:
                key = left + "-" + right
                try:
                    table[key] = _radial_config({**defaults, **directed.get(key, {})})
                except (KeyError, ValueError) as error:
                    raise ValueError(f"radial.{field}.{key}: {error}; provide this pair or global defaults.") from error
        resolved = dict(next(iter(table.values())))
        resolved["cutoff_A"] = max(row["cutoff_A"] for row in table.values())
        resolved["pair_parameters"] = table
        return resolved
    _keys(raw, {"family", "cutoff_A", "cutoff_width_A", "lambda"}, "single_factors.radial")
    family = raw.get("family")
    if family == "pace_chebexp_cos":
        if set(raw) != {"family", "cutoff_A", "cutoff_width_A", "lambda"}:
            raise ValueError("pace_chebexp_cos requires cutoff_A, cutoff_width_A, and lambda.")
        values = {key: float(raw[key]) for key in ("cutoff_A", "cutoff_width_A", "lambda")}
        if not all(math.isfinite(value) and value > 0 for value in values.values()):
            raise ValueError("PACE radial parameters must be finite and positive.")
        if values["cutoff_width_A"] >= values["cutoff_A"]:
            raise ValueError("cutoff_width_A must be smaller than cutoff_A.")
        return {"family": family, **values, "units": "Angstrom", "public_radial_index_origin": 0,
                "native_pace_n_offset": 1}
    if family == "shifted_jacobi":
        if set(raw) != {"family", "cutoff_A"}:
            raise ValueError("shifted_jacobi accepts cutoff_A and no PACE lambda or cutoff width.")
        cutoff = float(raw["cutoff_A"])
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("shifted_jacobi cutoff_A must be finite and positive.")
        from ye3t.couplings.orthogonal_shifted_jacobi import (
            ORTHOGONAL_SHIFTED_JACOBI_SOURCE_FAMILY,
        )
        return {"family": family, "cutoff_A": cutoff, "units": "Angstrom",
                "public_radial_index_origin": 0,
                "source_family_id": ORTHOGONAL_SHIFTED_JACOBI_SOURCE_FAMILY}
    raise ValueError(f"Unsupported radial family {family!r}.")


def _catalogue_limits(catalogue, representation, name="catalogue"):
    """Inherit rank/angular limits; explicit component selections may narrow them."""
    raw_ranks = catalogue.get("ranks", representation.ranks)
    if not isinstance(raw_ranks, (tuple, list)):
        raise TypeError(f"{name}.ranks must be a sequence.")
    ranks = tuple(_integer(rank, f"{name} rank") for rank in raw_ranks)
    if not ranks or tuple(sorted(set(ranks))) != ranks or not set(ranks).issubset(representation.ranks):
        raise ValueError(f"{name}.ranks must be ascending, unique, and selected by representation.ranks.")
    inputs = representation.to_dict()["uncoupled_factor_inputs"]
    angular = inputs["l_max_per_rank"]
    lmax = _rank_map(catalogue.get("lmax_per_rank", {rank: angular[rank] for rank in ranks}),
                     ranks, f"{name}.lmax_per_rank", 0)
    legacy_capacity = "eta_count_per_rank" in inputs and "eta_max_per_rank" not in inputs
    if not legacy_capacity and any(lmax[rank] > angular[rank] for rank in ranks):
        raise ValueError(f"{name}.lmax_per_rank exceeds representation.uncoupled_factor_inputs.l_max_per_rank; "
                         "set the angular limit in representation and omit the duplicate catalogue field.")
    return ranks, lmax


def _chemical_config(raw, species):
    _keys(raw, {"kind", "species_order", "matrix"}, "single_factors.chemical")
    kind = raw.get("kind", "explicit")
    if kind in {"explicit", "one_hot"}:
        if set(raw) - {"kind"}:
            raise ValueError(f"{kind} chemistry does not accept an embedding matrix.")
        channels = tuple({"kind": kind, "neighbor_species": name, "chemical_index": index}
                         for index, name in enumerate(species))
        return {"kind": kind}, channels
    if kind != "fixed_embedding":
        raise ValueError("chemical.kind must be explicit, one_hot, or fixed_embedding.")
    if set(raw) != {"kind", "species_order", "matrix"}:
        raise ValueError("fixed_embedding requires species_order and matrix.")
    if not isinstance(raw["species_order"], (tuple, list)):
        raise TypeError("fixed_embedding.species_order must be a sequence of species names.")
    order = tuple(str(name) for name in raw["species_order"])
    if order != species:
        raise ValueError("fixed_embedding.species_order must match single_factors.species exactly.")
    matrix = tuple(tuple(float(value) for value in row) for row in raw["matrix"])
    if len(matrix) != len(species) or not matrix or not matrix[0]:
        raise ValueError("fixed_embedding.matrix must have one nonempty row per species.")
    width = len(matrix[0])
    if any(len(row) != width or any(not math.isfinite(value) for value in row) for row in matrix):
        raise ValueError("fixed_embedding.matrix must be finite and rectangular.")
    if any(all(row[column] == 0 for row in matrix) for column in range(width)):
        raise ValueError("fixed_embedding.matrix cannot contain an inactive zero column.")
    singular_values = np.linalg.svd(np.asarray(matrix, dtype=float), compute_uv=False)
    rank_tolerance = max(len(species), width) * np.finfo(float).eps * float(singular_values[0])
    if width > len(species) or int(np.count_nonzero(singular_values > rank_tolerance)) != width:
        raise ValueError("fixed_embedding.matrix must have full independent column rank.")
    channels = tuple({"kind": kind, "embedding_column": column, "chemical_index": column}
                     for column in range(width))
    return {
        "kind": kind, "species_order": list(order), "matrix": [list(row) for row in matrix],
        "verified_column_rank": width, "rank_tolerance": rank_tolerance,
    }, channels


def _component(name, raw, representation, chemical_channels, species, radial, *, input_species=None):
    _keys(raw, {"tensor_product", "catalogue", "single_factors"},
          f"basis.components.{name}")
    product = raw["tensor_product"]
    _keys(product, {"kind", "tag_counts_per_rank", "source_profile", "tag_realization",
                    "background_policy", "pooling_normalization"}, f"{name}.tensor_product")
    kind = product.get("kind")
    realization = product.get("tag_realization")
    source_settings = {}
    if realization is not None:
        if kind != "tagged" or realization not in {"retained", "pooled_distinct", "pooled_all_assignments"}:
            raise ValueError("tag_realization requires tagged products and retained, pooled_distinct, or pooled_all_assignments.")
        background = product.get("background_policy", "inclusive")
        pooling = product.get("pooling_normalization", "ordered")
        if background not in {"inclusive", "tag_excluded", "fully_distinct"}:
            raise ValueError("Unknown tagged background_policy.")
        if pooling not in {"ordered", "unordered"}:
            raise ValueError("pooling_normalization must be ordered or unordered.")
        if realization == "pooled_all_assignments" and background != "inclusive":
            raise ValueError("pooled_all_assignments requires inclusive background.")
        if "source_profile" in product:
            raise ValueError("Explicit tag_realization uses background_policy; omit historical source_profile.")
        source_settings = {"tag_realization": realization, "background_policy": background,
                           "pooling_normalization": pooling}
    elif "background_policy" in product or "pooling_normalization" in product:
        raise ValueError("background_policy and pooling_normalization require explicit tag_realization.")
    profile = product.get("source_profile", "inclusive_moments")
    profiles = {"inclusive_moments": "B", "distinct_occurrences": "A", "A": "A", "B": "B"}
    if not isinstance(profile, str) or profile not in profiles:
        raise ValueError("source_profile must be inclusive_moments or distinct_occurrences (A/B aliases are accepted).")
    profile = profiles[profile]
    if profile == "A" and kind != "tagged":
        raise ValueError("Profile A requires tensor_product.kind='tagged'; ordinary density stays inclusive.")
    if profile == "A" and (representation.L != 0 or radial["family"] != "shifted_jacobi"):
        raise NotImplementedError("Profile A currently supports pooled scalar shifted-Jacobi sources; retained outputs and other radial sources need their own source integration.")
    density_zero_tags = kind == "density" and radial["family"] == "shifted_jacobi"
    if density_zero_tags:
        if "tag_counts_per_rank" in product or representation.L != 0:
            raise ValueError("Shifted-Jacobi density currently requires scalar output and no tag count setting.")
        kind = "tagged"
        product = {"kind": "tagged", "tag_counts_per_rank": {
            rank: [0] for rank in raw["catalogue"].get("ranks", representation.ranks)}}
    if kind not in {"density", "tagged"}:
        raise ValueError(f"Unsupported tensor_product.kind {kind!r} in P1 config resolver.")
    from ye3t.couplings.catalogue_inputs import _channel_partition_catalogue

    catalogue = _channel_partition_catalogue(raw["catalogue"])
    _keys(catalogue, {"ranks", "nmax_per_rank", "lmax_per_rank",
                      "source_block_partitions_by_rank", "angular_patterns_by_rank",
                      "selection", "chemical_patterns_by_rank", "explicit_labels",
                      "generated_ranks", "l_mean_max_per_rank", "role_block_partitions_by_rank",
                      "angular_basis_backend"}, f"{name}.catalogue")
    if realization is not None or "angular_basis_backend" in catalogue:
        backend = catalogue.get("angular_basis_backend", "normalized_cg_paths_v2")
        if realization is None or backend not in {"normalized_cg_paths_v1", "normalized_cg_paths_v2"}:
            raise ValueError("catalogue.angular_basis_backend requires explicit tag_realization and normalized_cg_paths_v1 or normalized_cg_paths_v2.")
        source_settings["angular_basis_backend"] = backend
    ranks, lmax = _catalogue_limits(catalogue, representation, f"{name}.catalogue")
    mean_limits = None
    if "l_mean_max_per_rank" in catalogue:
        from ye3t.couplings.catalogue_inputs import _angular_mean_limits

        mean_limits = _angular_mean_limits(catalogue["l_mean_max_per_rank"], ranks)
    nmax = _rank_map(catalogue["nmax_per_rank"], ranks, f"{name}.nmax_per_rank", 1)
    role_partitions = None
    if "role_block_partitions_by_rank" in catalogue:
        from ye3t.couplings.catalogue_inputs import _role_partition_limits

        role_partitions = _role_partition_limits(catalogue["role_block_partitions_by_rank"], ranks)
        if kind == "density" and any(pattern for patterns in role_partitions.values() for pattern in patterns):
            raise ValueError("Ordinary density has no retained roles; use [[]] for background-only role blocks.")
        if profile == "A" and any(size != 1 for patterns in role_partitions.values()
                                   for pattern in patterns for size in pattern):
            raise ValueError("distinct_occurrences uses singleton tags; retained role block sizes must be one.")
        if realization is not None and any(size != 1 for patterns in role_partitions.values()
                                           for pattern in patterns for size in pattern):
            raise ValueError("V5 tagged realizations require one primitive factor per tag.")
    explicit = None
    generated = tuple(catalogue.get("generated_ranks", ranks))
    if (any(type(rank) is not int for rank in generated) or
            len(set(generated)) != len(generated) or not set(generated) <= set(ranks)):
        raise ValueError("catalogue.generated_ranks must be distinct configured ranks.")
    if "generated_ranks" in catalogue and "explicit_labels" not in catalogue:
        raise ValueError("generated_ranks selects the generated part of an explicit/generated union.")
    if "explicit_labels" in catalogue:
        if kind != "tagged" or (realization is None and representation.L != 0) or radial["family"] != "shifted_jacobi":
            raise NotImplementedError("Aligned explicit labels currently require scalar shifted-Jacobi density or tagged products.")
        if any("neighbor_species" not in channel for channel in chemical_channels):
            raise ValueError("Explicit chemical labels require explicit or one-hot chemistry.")
        from ye3t.couplings.catalogue_inputs import normalize_explicit_labels
        from ye3t.couplings.orthogonal_shifted_jacobi import ORTHOGONAL_SHIFTED_JACOBI_SOURCE_FAMILY
        explicit = normalize_explicit_labels(catalogue["explicit_labels"], species=input_species or species,
            source_family_id=ORTHOGONAL_SHIFTED_JACOBI_SOURCE_FAMILY)
        for record in explicit:
            rank = record["rank"]
            if rank not in ranks or max(channel["l"] for channel in record["channels"]) > lmax[rank]:
                raise ValueError("Explicit labels must fit the configured representation ranks and angular limits.")
            if density_zero_tags and any(record.get("tag_counts", (0,))):
                raise ValueError("Density explicit labels require zero retained tags.")
    raw_partitions = _integer_key_map(catalogue["source_block_partitions_by_rank"],
                                     f"{name}.source_block_partitions_by_rank")
    if set(raw_partitions) != set(ranks):
        raise ValueError(f"{name}.source_block_partitions_by_rank must cover its ranks.")
    partitions = {}
    for rank in ranks:
        values = raw_partitions[rank]
        rows = tuple(tuple(_integer(size, "source block size") for size in row) for row in values)
        if not rows or len(set(rows)) != len(rows) or any(
            not row or min(row) < 1 or sum(row) != rank or tuple(sorted(row, reverse=True)) != row
            for row in rows
        ):
            raise ValueError(f"{name} source block partitions at rank {rank} must be unique valid partitions.")
        partitions[rank] = rows
    selection = catalogue.get("selection", {})
    _keys(selection, {"repeated_content_min"}, f"{name}.selection")
    repeated = selection.get("repeated_content_min", 1)
    if isinstance(repeated, Mapping):
        repeated = _rank_map(repeated, ranks, f"{name}.repeated_content_min", 1)
    else:
        repeated = {rank: _integer(repeated, f"{name}.repeated_content_min") for rank in ranks}
    if any(repeated[rank] > rank for rank in ranks):
        raise ValueError("repeated_content_min cannot exceed its rank.")
    partitions = {rank: tuple(row for row in partitions[rank] if row[0] >= repeated[rank]) for rank in ranks}
    if any(not partitions[rank] for rank in ranks):
        raise ValueError("repeated_content_min removed every requested source partition.")

    angular_patterns = None
    if "angular_patterns_by_rank" in catalogue:
        if kind != "tagged" or (realization is None and representation.L != 0):
            raise ValueError("Explicit angular patterns currently require a scalar tagged basis.")
        raw_patterns = _integer_key_map(catalogue["angular_patterns_by_rank"],
                                        f"{name}.angular_patterns_by_rank")
        if set(raw_patterns) != set(ranks):
            raise ValueError("angular_patterns_by_rank must cover each selected rank.")
        angular_patterns = {}
        for rank in ranks:
            values = raw_patterns[rank]
            if not isinstance(values, (tuple, list)) or not values:
                raise ValueError("angular_patterns_by_rank values must be nonempty sequences.")
            patterns = tuple(tuple(_integer(value, "angular degree") for value in pattern)
                             for pattern in values)
            if (len(set(patterns)) != len(patterns) or
                    any(len(pattern) != rank or min(pattern) < 0 or
                        max(pattern) > lmax[rank] for pattern in patterns)):
                raise ValueError("Angular patterns must be unique rank-length tuples in 0..lmax.")
            angular_patterns[rank] = [list(pattern) for pattern in patterns]

    if kind == "density":
        if "tag_counts_per_rank" in product:
            raise ValueError("density cannot request tag_counts_per_rank.")
        if any(representation.parent_partition(rank) != (rank,) for rank in ranks):
            raise ValueError("Commutative density cannot realize a nontrivial global Young parent.")
        if representation.young_kappa[0] == "explicit" and any(
            part != (size,) for size, parts in representation.young_kappa[1] for part in parts
        ):
            raise ValueError("Commutative density cannot realize explicit nontrivial block Young sectors.")
        tags = {}
    else:
        if any(representation.parent_partition(rank) != (rank,) for rank in ranks):
            raise ValueError("Pooled tagged density cannot realize a nontrivial global Young parent.")
        raw_tags = _integer_key_map(product.get("tag_counts_per_rank"),
                                    f"{name}.tag_counts_per_rank")
        if set(raw_tags) != set(ranks):
            raise TypeError("tag_counts_per_rank must be a rank map of lists.")
        tags = {}
        for rank in ranks:
            if not isinstance(raw_tags[rank], (tuple, list)):
                raise TypeError("tag_counts_per_rank values must be sequences.")
            values = tuple(_integer(value, "tag count") for value in raw_tags[rank])
            if not values or len(set(values)) != len(values) or min(values) < 0 or max(values) > rank:
                raise ValueError("tag_counts_per_rank must contain unique counts in 0..rank.")
            tags[rank] = list(values)

    chemical_patterns = None
    if "chemical_patterns_by_rank" in catalogue:
        if kind != "tagged" or (realization is None and representation.L != 0):
            raise ValueError("chemical_patterns_by_rank currently requires a scalar tagged catalogue; zero tags selects density products.")
        chemical_patterns = {}
        for key, rows in catalogue["chemical_patterns_by_rank"].items():
            rank = _integer(key, "chemical pattern rank")
            patterns = sorted({tuple(sorted(str(value) for value in row)) for row in rows})
            if (rank not in ranks or not patterns or any(
                    len(row) != rank or not set(row).issubset(species) for row in patterns)):
                raise ValueError("chemical_patterns_by_rank requires rank-length patterns of configured neighbor species.")
            chemical_patterns[rank] = [list(row) for row in patterns]

    maximum_radial = max(max(nmax.values()), max((channel["radial_channel"] + 1
        for row in explicit or () for channel in row["channels"]), default=0))
    if kind == "tagged" and all("neighbor_species" in channel for channel in chemical_channels):
        ordered_channels = tuple(
            {**channel, "chemical_index": index}
            for index, channel in enumerate(sorted(
                chemical_channels, key=lambda channel: channel["neighbor_species"]))
        )
        eta_coordinates = tuple(
            (channel, radial_index)
            for radial_index in range(maximum_radial)
            for channel in ordered_channels
        )
    else:
        eta_coordinates = tuple(
            (channel, radial_index)
            for radial_index in range(maximum_radial)
            for channel in chemical_channels
        )
    eta_by_center = {}
    for center in species:
        eta_by_center[center] = [
            {"eta_index": index, "compiler_content_id": index + 1,
             "central_species": center,
             "chemical": channel, "radial_index": radial_index,
             **({"native_pace_n": radial_index + 1} if radial["family"] == "pace_chebexp_cos" else {})}
            for index, (channel, radial_index) in enumerate(eta_coordinates)
        ]
    active_content_ids = {
        rank: [index + 1 for index, (_channel, radial_index)
               in enumerate(eta_coordinates) if radial_index < nmax[rank]]
        for rank in ranks
    }
    if kind == "tagged":
        for rank in ranks:
            if rank not in generated:
                continue
            candidates = sum(count_canonical_leaf_labelings(
                rank, active_content_ids[rank], range(lmax[rank] + 1),
                multiplicity_partitions=(partition,),
                eta_max=dict(representation.eta_max_per_rank or ()).get(rank),
                l_mean_max=None if mean_limits is None else mean_limits[str(rank)])
                for partition in partitions[rank])
            if candidates == 0:
                raise ValueError(
                    f"Tagged rank {rank} has no complete-channel source records "
                    "for its selected partitions and physical channels.")
    return {
        "name": str(name), "kind": kind, "ranks": list(ranks),
        **({"physical_source_kind": "density", "density_realization": "zero_retained_tags"}
           if density_zero_tags else {}),
        "nmax_per_rank": nmax, "lmax_per_rank": lmax,
        **({"l_mean_max_per_rank": mean_limits} if mean_limits is not None else {}),
        **({"role_block_partitions_by_rank": role_partitions} if role_partitions is not None else {}),
        **({"eta_max_per_rank": {rank: dict(representation.eta_max_per_rank)[rank] for rank in ranks}}
           if representation.eta_max_per_rank is not None else {}),
        "source_block_partitions_by_rank": {rank: [list(row) for row in partitions[rank]] for rank in ranks},
        "repeated_content_min": repeated,
        "tag_counts_per_rank": tags,
        **source_settings,
        **({"source_profile": profile} if profile != "B" else {}),
        **({"chemical_patterns_by_rank": chemical_patterns} if chemical_patterns is not None else {}),
        **({"angular_patterns_by_rank": angular_patterns}
           if angular_patterns is not None else {}),
        "physical_eta_by_center": eta_by_center,
        "active_compiler_content_ids_by_rank": active_content_ids,
        "chemical_channel_count": len(chemical_channels),
        "radial_family": radial["family"],
        **({"explicit_contents": explicit, "generated_ranks": sorted(generated)}
           if explicit is not None else {}),
    }


def _explicit_tagged_request(payload, component, center=None):
    """Adapt resolved factor identities to the same compiler catalogue API."""
    from ye3t.couplings import tagged_cauchy_image_request
    records = [row for row in component["explicit_contents"]
               if center is None or row["center"] == center]
    additions = {}
    for row in records:
        additions.setdefault(str(row["rank"]), []).append(
            {key: value for key, value in row.items() if key not in {"rank", "center"}})
    catalogue = {key: component[key] for key in (
        "nmax_per_rank", "lmax_per_rank", "source_block_partitions_by_rank",
        "eta_max_per_rank", "source_profile", "angular_patterns_by_rank",
        "chemical_patterns_by_rank", "generated_ranks", "l_mean_max_per_rank",
        "role_block_partitions_by_rank") if key in component}
    catalogue.update(tag_counts_by_rank=component["tag_counts_per_rank"],
                     additional_source_contents_by_rank=additions,
                     max_features_per_rank="all", angular_basis_backend="exact_weight_space_v1")
    limits = payload["representation"]["uncoupled_factor_inputs"]
    if "retained_max_per_rank" in limits:
        catalogue["retained_max_per_rank"] = {
            str(rank): limits["retained_max_per_rank"][str(rank)] for rank in component["ranks"]}
    catalogue["intermediate_selection"] = payload["representation"]["intermediates"]
    catalogue["max_records_per_rank"] = {
        str(rank): max(1, sum(count_canonical_leaf_labelings(
            rank, component["active_compiler_content_ids_by_rank"][str(rank)],
            range(component["lmax_per_rank"][str(rank)] + 1),
            multiplicity_partitions=(partition,),
            eta_max=component.get("eta_max_per_rank", {}).get(str(rank)),
            l_mean_max=component.get("l_mean_max_per_rank", {}).get(str(rank)))
            for partition in component["source_block_partitions_by_rank"][str(rank)]))
        if rank in component["generated_ranks"] else 1 for rank in component["ranks"]}
    return tagged_cauchy_image_request(catalogue=catalogue, species=payload["species"])


def uses_compiler_scalar_config(config):
    """Select the existing moment-source evaluator from the physical config."""
    if not isinstance(config, Mapping):
        return False
    kind = config.get("tensor_product", {}).get("kind")
    family = config.get("single_factors", {}).get("radial", {}).get("family")
    return kind == "shell_density" or (
        kind == "density" and family == "chebyshev_c2_origin_regular_v1")


def resolve_basis_config(config, representation, runtime, *,
                         check_optional_dependencies=True):
    """Purpose: Resolve one public basis request before materialization.

    Mathematical contract: Physical eta identities include chemistry and
    radial channels; Young and rotation restrictions stay compiler-owned.
    Inputs: Basis section, core YE3TRepresentation, and runtime section.
    Outputs: Frozen BasisResolution with source and capability records.
    Does not: Create descriptor labels, coupling coefficients, or evaluators.
    """
    construction = runtime.get("construction", {})
    _keys(construction, {"backend", "coefficient_layout"}, "runtime.construction")
    coefficient_layout = construction.get("coefficient_layout", "auto")
    if (not isinstance(coefficient_layout, str)
            or coefficient_layout not in {"auto", "factorized", "expanded"}):
        raise ValueError("runtime.construction.coefficient_layout must be auto, factorized, or expanded.")
    if "coefficient_layout" in construction and coefficient_layout == "auto":
        # Explicit auto has the same meaning and saved resolution as omission.
        runtime = deepcopy(runtime)
        runtime["construction"].pop("coefficient_layout")
        if not runtime["construction"]:
            runtime.pop("construction")
    if uses_compiler_scalar_config(config):
        if coefficient_layout != "auto":
            raise ValueError("Shell density coefficient_layout overrides are not integrated; use coefficient_layout='auto'.")
        from .shell_linear import resolve_shell_basis
        return resolve_shell_basis(config, representation, runtime)
    if not isinstance(representation, YE3TRepresentation):
        raise TypeError("representation must be ye3t.YE3TRepresentation.from_config(...).")
    if (isinstance(config, Mapping)
            and isinstance(config.get("tensor_product"), Mapping)
            and config["tensor_product"].get("kind") == "explicit_phi"):
        if coefficient_layout != "auto":
            raise ValueError("Ordered Phi coefficient_layout overrides are not integrated; use coefficient_layout='auto'.")
        return _resolve_ordered_phi_star_config(config, representation, runtime)
    _keys(config, {"single_factors", "components", "tensor_product", "catalogue"}, "basis")
    factors = config["single_factors"]
    _keys(factors, {"species", "radial", "chemical"}, "basis.single_factors")
    if not isinstance(factors["species"], (tuple, list)):
        raise TypeError("single_factors.species must be a sequence of species names.")
    species = tuple(str(name) for name in factors["species"])
    if not species or any(not name for name in species) or len(set(species)) != len(species):
        raise ValueError("single_factors.species must be a nonempty unique ordered list.")
    radial = _radial_config(factors["radial"], species)
    has_components = "components" in config
    if has_components == ("tensor_product" in config or "catalogue" in config):
        raise ValueError("basis requires components or sibling tensor_product and catalogue.")
    if has_components:
        raw_components = config["components"]
        if not isinstance(raw_components, Mapping) or not raw_components:
            raise ValueError("basis.components must be a nonempty mapping.")
        if any(not isinstance(name, str) or not name for name in raw_components):
            raise ValueError("basis.components names must be nonempty strings.")
    else:
        if "tensor_product" not in config or "catalogue" not in config:
            raise ValueError("Single-component basis needs tensor_product and catalogue.")
        raw_components = {"main": {"tensor_product": config["tensor_product"],
                                   "catalogue": config["catalogue"]}}
    requested_species = species
    requested_chemistry = factors.get("chemical", {"kind": "explicit"})
    has_tagged = any(isinstance(row, Mapping) and
                     isinstance(row.get("tensor_product"), Mapping) and
                     (row["tensor_product"].get("kind") == "tagged" or
                      row["tensor_product"].get("kind") == "density" and
                      row.get("single_factors", factors)["radial"].get("family") == "shifted_jacobi")
                     for row in raw_components.values())
    if (isinstance(requested_chemistry, Mapping)
            and has_tagged
            and requested_chemistry.get("kind", "explicit") in {"explicit", "one_hot"}):
        species = tuple(sorted(species))
    chemical, _channels = _chemical_config(requested_chemistry, species)
    components = []
    for name, raw in raw_components.items():
        local = raw.get("single_factors", factors)
        _keys(local, {"species", "radial", "chemical"},
              f"basis.components.{name}.single_factors")
        if tuple(str(value) for value in local["species"]) != requested_species:
            raise ValueError("Component-local species must match the ordered basis species.")
        local_radial = _radial_config(local["radial"], species)
        local_chemical, local_channels = _chemical_config(
            local.get("chemical", {"kind": "explicit"}), species)
        component = _component(name, raw, representation, local_channels,
                               species, local_radial, input_species=requested_species)
        component["single_factors"] = {
            "species": list(species), "radial": local_radial,
            "chemical": local_chemical}
        component["chemical_kind"] = local_chemical["kind"]
        components.append(component)

    if len(components) > 1 and any("explicit_contents" in row for row in components):
        raise NotImplementedError("Root-selected explicit labels currently use one scalar basis component; combined-component fitting needs its selected readout integration.")

    _keys(runtime, {"evaluator", "neighbors", "cache", "dtype", "device", "resource_limits",
                    "construction"}, "runtime")
    construction = runtime.get("construction", {})
    _keys(construction, {"backend", "coefficient_layout"}, "runtime.construction")
    constructor_backend = construction.get("backend", "auto")
    if not isinstance(constructor_backend, str) or constructor_backend not in CONSTRUCTION_BACKENDS:
        raise ValueError("runtime.construction.backend must be auto, cpp, or python.")
    if coefficient_layout != "auto":
        if (len(components) != 1 or components[0]["kind"] != "density"
                or components[0]["radial_family"] != "pace_chebexp_cos"):
            raise ValueError("coefficient_layout overrides currently support one ordinary PACE density component; use coefficient_layout='auto' for tagged, shell, Phi, or combined sources.")
        if runtime.get("evaluator", "auto") == "native_cpu":
            raise ValueError("Canonical coefficient_layout overrides require runtime.evaluator='torch' or 'auto'; native_cpu canonical binding is not integrated.")
    evaluator = runtime.get("evaluator", "auto")
    neighbors = runtime.get("neighbors", "auto")
    device = runtime.get("device", "cpu")
    dtype = runtime.get("dtype", "float64")
    cache = runtime.get("cache", {"mode": "auto"})
    _keys(cache, {"mode", "directory"}, "runtime.cache")
    # Resource guards do not change the basis, so they stay out of its resolution identity.
    resource_limits = runtime.get("resource_limits", {})
    _keys(resource_limits, {"maximum_fixed_contents"}, "runtime.resource_limits")
    if "maximum_fixed_contents" in resource_limits and (
            type(resource_limits["maximum_fixed_contents"]) is not int
            or resource_limits["maximum_fixed_contents"] < 1):
        raise ValueError("runtime.resource_limits.maximum_fixed_contents must be a positive integer.")
    if cache.get("directory") is not None and not isinstance(cache["directory"], str):
        raise ValueError("runtime.cache.directory must be a path string or None.")
    if evaluator not in {"auto", "native_cpu", "torch", "reference"}:
        raise ValueError("Unsupported runtime.evaluator.")
    if neighbors not in {"auto", "ase", "matscipy"}:
        raise ValueError("Unsupported runtime.neighbors.")
    if cache.get("mode", "auto") not in {"auto", "read_only", "refresh", "off"}:
        raise ValueError("Unsupported runtime.cache.mode.")
    if dtype != "float64":
        raise ValueError("Only float64 has a validated P1 config contract.")
    if device != "cpu" and not str(device).startswith("cuda"):
        raise ValueError("runtime.device must be cpu or a CUDA device.")
    if evaluator == "native_cpu" and device != "cpu":
        raise ValueError("native_cpu evaluator requires runtime.device='cpu'.")
    if neighbors == "matscipy" and check_optional_dependencies:
        import importlib.util
        if importlib.util.find_spec("matscipy") is None:
            raise ImportError("runtime.neighbors='matscipy' requires the optional matscipy dependency.")

    warnings = []
    if species != requested_species:
        warnings.append("tagged species order normalized to compiler lexical order")
    rep_config = representation.to_dict()
    capacity = rep_config["uncoupled_factor_inputs"]
    for rank in representation.ranks:
        required_eta = max((component["chemical_channel_count"] * component["nmax_per_rank"][rank]
                            for component in components if rank in component["ranks"]), default=0)
        hint_eta = capacity.get("eta_count_per_rank", {}).get(rank)
        if hint_eta is not None and required_eta > hint_eta:
            warnings.append(f"rank {rank}: eta capacity expanded from {hint_eta} to {required_eta} physical channels per center")
            capacity["eta_count_per_rank"][rank] = required_eta
        # Historical eta_count configurations stored capacity hints, including
        # angular hints. Retain their resolved meaning and artifact identities.
        # New eta_max configurations use the authoritative representation limit.
        required_l = max((component["lmax_per_rank"][rank]
                          for component in components if rank in component["ranks"]), default=0)
        hint_l = capacity["l_max_per_rank"][rank]
        if required_l > hint_l:
            warnings.append(f"rank {rank}: l_max capacity expanded from {hint_l} to {required_l}")
            capacity["l_max_per_rank"][rank] = required_l
    resolved_rep = YE3TRepresentation.from_config(rep_config)
    if resolved_rep.subspace != "full" or resolved_rep.block_rotation[0] != "all_valid":
        warnings.append("restricted subspace or block rotation has no P1 catalogue count route")
    if any(component["kind"] == "density" for component in components):
        warnings.append("commutative density resolves all_valid Young blocks to physically trivial block sectors")

    component_status = {}
    for component in components:
        if component["kind"] == "density":
            component_status[component["name"]] = (
                "exact_density_fixed_content" if resolved_rep.subspace == "full"
                and resolved_rep.young_kappa[0] in {"all_valid", "symmetric_only"}
                and resolved_rep.block_rotation[0] == "all_valid"
                else "restricted_compiler_plan_pending"
            )
        elif component["radial_family"] != "shifted_jacobi":
            # TODO(LINEAR-CHEB-C2): enable the existing Chebyshev C2 family after
            # pooled compiler, source-plan, fit/reload and native export coverage.
            # Preserve pair cutoffs and Jacobi compatibility in the shared resolver.
            component_status[component["name"]] = "unsupported_tagged_source_family"
        elif component["chemical_kind"] not in {"explicit", "one_hot"}:
            component_status[component["name"]] = "unsupported_tagged_chemistry"
        elif component.get("tag_realization") is not None:
            component_status[component["name"]] = (
                "tagged_star_v5_available" if resolved_rep.group in {"O3", "SO3"}
                and resolved_rep.factorization == "cauchy" and resolved_rep.subspace == "full"
                else "unsupported_tagged_symmetry_or_factorization")
        elif (resolved_rep.group != "O3"
              or (resolved_rep.L == 0 and resolved_rep.parity != "even")
              or resolved_rep.factorization != "cauchy" or resolved_rep.subspace != "full"
              or resolved_rep.L > 0 and (resolved_rep.young_kappa[0] != "all_valid"
                                        or resolved_rep.block_rotation[0] != "all_valid")):
            component_status[component["name"]] = "unsupported_tagged_symmetry_or_factorization"
        elif resolved_rep.L > 0:
            component_status[component["name"]] = "tagged_carrier_raw_opportunities_available"
        else:
            component_status[component["name"]] = "tagged_raw_upper_bound_available"
    tagged_scalar_available = (
        len(components) == 1 and
        components[0]["kind"] == "tagged" and
        component_status[components[0]["name"]] == "tagged_raw_upper_bound_available" and
        device == "cpu" and cache.get("mode", "auto") in {"auto", "off"} and
        ((evaluator in {"auto", "torch", "reference"} and neighbors in {"auto", "ase"}) or
         (evaluator == "native_cpu" and neighbors in {"auto", "ase", "matscipy"}))
    )
    tagged_multipole_available = (
        len(components) == 1 and components[0]["kind"] == "tagged" and
        all(max(tags) <= 2 for tags in
            components[0]["tag_counts_per_rank"].values()) and
        component_status[components[0]["name"]] == "tagged_carrier_raw_opportunities_available" and
        device == "cpu" and cache.get("mode", "auto") in {"auto", "off"} and
        evaluator in {"auto", "reference"} and neighbors in {"auto", "ase"}
    )
    ordinary_pace_base = (
        len(components) == 1 and
        components[0]["kind"] == "density" and
        components[0]["radial_family"] == "pace_chebexp_cos" and
        component_status[components[0]["name"]] == "exact_density_fixed_content" and
        resolved_rep.group == "O3" and resolved_rep.L == 0 and
        resolved_rep.parity == "even" and resolved_rep.factorization == "cauchy" and
        device == "cpu" and
        cache.get("mode", "auto") in {"auto", "read_only", "refresh", "off"}
    )
    ordinary_pace_available = ordinary_pace_base and (
        (len(species) == 1 and
         components[0]["chemical_kind"] in {"explicit", "one_hot"} and
         evaluator in {"auto", "torch", "native_cpu"} and
        (neighbors in {"auto", "ase"} or
         evaluator == "native_cpu" and neighbors == "matscipy")) or
        ((components[0]["chemical_kind"] == "fixed_embedding" or
          len(species) > 1 and components[0]["chemical_kind"] in {"explicit", "one_hot"}) and
         evaluator in {"auto", "torch"} and neighbors in {"auto", "ase"})
    )
    ordinary_covariant_available = (
        len(components) == 1 and components[0]["kind"] == "density" and
        components[0]["radial_family"] == "pace_chebexp_cos" and
        component_status[components[0]["name"]] == "exact_density_fixed_content" and
        resolved_rep.group == "O3" and
        resolved_rep.L > 0 and
        resolved_rep.factorization == "cauchy" and device == "cpu" and
        cache.get("mode", "auto") in {"auto", "off"} and
        evaluator in {"auto", "torch"} and neighbors in {"auto", "ase"} and
        components[0]["chemical_kind"] in {"explicit", "one_hot", "fixed_embedding"}
    )
    tagged_star_available = (len(components) == 1 and
                             component_status[components[0]["name"]] == "tagged_star_v5_available" and
                             device == "cpu" and evaluator in {"auto", "reference", "native_cpu"} and
                             cache.get("mode", "auto") in {"auto", "off"} and
                             neighbors in {"auto", "ase"})
    create_available = (tagged_star_available or
                        tagged_scalar_available or tagged_multipole_available or
                        ordinary_pace_available or ordinary_covariant_available)
    component_runtime = {}
    if len(components) > 1:
        component_capabilities = []
        for name, raw in raw_components.items():
            local_config = {
                "single_factors": raw.get("single_factors", factors),
                "tensor_product": raw["tensor_product"],
                "catalogue": raw["catalogue"],
            }
            local_capability = resolve_basis_config(
                local_config, representation, runtime,
                check_optional_dependencies=check_optional_dependencies).capability_report
            component_capabilities.append(local_capability)
            component_runtime[name] = {
                "selected_evaluator": local_capability["selected_evaluator"],
                "selected_neighbors": local_capability["selected_neighbors"],
                "basis_create_available": local_capability["basis_create_available"],
            }
        create_available = (resolved_rep.L == 0 and resolved_rep.parity == "even" and
                            not any("tag_realization" in row for row in components) and
                            any(row["kind"] == "density" for row in components) and
                            any(row["kind"] == "tagged" for row in components) and
                            all(row["basis_create_available"] for row in component_capabilities))
    selected_evaluator = ("native_cpu" if evaluator == "native_cpu" and create_available else
                          "auto" if tagged_star_available and evaluator == "auto" else
                          "reference" if tagged_star_available else
                          "torch" if ordinary_pace_available or ordinary_covariant_available else
                          "reference" if tagged_multipole_available else
                          "reference" if tagged_scalar_available else
                          "component_local" if len(components) > 1 and create_available else None)
    selected_neighbors = (neighbors if ordinary_pace_available and evaluator == "native_cpu" else
                          "ase" if tagged_star_available else
                          "ase" if ordinary_pace_available or ordinary_covariant_available else
                          "ase" if tagged_multipole_available else
                          neighbors if tagged_scalar_available and (evaluator == "native_cpu" or neighbors == "ase") else
                          "directed_edges_all_images_bruteforce"
                          if tagged_scalar_available else
                          "component_local" if len(components) > 1 and create_available else None)
    if len(components) == 1:
        component_runtime[components[0]["name"]] = {
            "selected_evaluator": selected_evaluator,
            "selected_neighbors": selected_neighbors,
            "basis_create_available": create_available,
        }
    capabilities = {
        "compiler_count_api": "ye3t.couplings.count",
        "coefficient_materialization_performed": False,
        "basis_create_available": create_available,
        "basis_create_reason": None if create_available else
            "Combining explicit V5 tagged source components requires combined readout integration"
            if len(components) > 1 and any("tag_realization" in row for row in components) else
            "V5 tagged sources require CPU auto/reference/native_cpu evaluation, ASE neighbors and cache auto/off"
            if "tagged_star_v5_available" in component_status.values() else
            "Multi-component covariant combination is not supported by Basis.combine"
            if len(components) > 1 and resolved_rep.L > 0
            else
            "Tagged L>0 physical-image evaluation currently requires 0/1/2 tags, "
            "reference CPU, ASE neighbors, and cache auto/off" if any(
                row["kind"] == "tagged" for row in components) and resolved_rep.L > 0
            else "P2 evaluator integration is pending for this resolved config",
        "requested_evaluator": evaluator,
        "selected_evaluator": selected_evaluator,
        "requested_neighbors": neighbors,
        "selected_neighbors": selected_neighbors,
        "component_runtime": component_runtime,
        "component_count_status": component_status,
        "resolved_young_kappa_by_component": {
            component["name"]: (
                "symmetric_only_physical_density" if component["kind"] == "density"
                else resolved_rep.young_kappa[0]
            ) for component in components
        },
    }
    payload = {
        "schema": "ye3t_basis_resolution_v1",
        "species": list(species),
        "single_factors": {"species": list(species), "radial": radial, "chemical": chemical},
        "representation": resolved_rep.to_dict(),
        "components": components,
        "runtime": {"evaluator": evaluator, "neighbors": neighbors,
                    "cache": {"mode": cache.get("mode", "auto")}, "dtype": dtype, "device": device,
                    **({"construction": {
                        **({"backend": constructor_backend} if "backend" in construction else {}),
                        **({"coefficient_layout": coefficient_layout} if coefficient_layout != "auto" else {})}}
                       if "backend" in construction or coefficient_layout != "auto" else {})},
        "warnings": warnings,
        "capability_report": capabilities,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return BasisResolution(encoded, digest)


def _resolve_ordered_phi_star_config(config, representation, runtime):
    """Resolve the fixed ordered Phi star by its compiler multiplicity range."""

    import torch
    from ye3t.couplings import plan
    from ye3t.core.tesseral import real_tesseral_to_complex_multiplet

    _keys(config, {"single_factors", "tensor_product", "catalogue"}, "basis")
    factors = config["single_factors"]
    _keys(factors, {"species", "radial", "chemical"}, "basis.single_factors")
    species = tuple(str(value) for value in factors["species"])
    if len(species) != 1 or not species[0]:
        raise ValueError("The first ordered Phi star requires one physical species.")
    radial = _radial_config(factors["radial"], species)
    if radial["family"] != "pace_chebexp_cos":
        raise ValueError("The first ordered Phi star requires the PACE ChebExpCos source.")
    chemical, _channels = _chemical_config(factors.get("chemical", {"kind": "explicit"}), species)
    if chemical["kind"] != "explicit":
        raise ValueError("The first ordered Phi star requires explicit one-species chemistry.")
    product = config["tensor_product"]
    _keys(product, {"kind", "motif"}, "basis.tensor_product")
    motif = product["motif"]
    _keys(motif, {"kind", "ordered_factors", "ordered_slots", "leaf_edges"}, "basis.tensor_product.motif")
    if "ordered_factors" in motif and "ordered_slots" in motif:
        raise ValueError("Specify ordered_factors once; ordered_slots is its legacy spelling.")
    # Keep the serialized legacy spelling stable while public inputs use factors.
    if "ordered_factors" in motif:
        motif = {**motif, "ordered_slots": motif["ordered_factors"]}
        del motif["ordered_factors"]
    if (motif.get("kind") != "rooted_star" or motif.get("ordered_slots") is not True
            or motif.get("leaf_edges") != []):
        raise ValueError("The first ordered Phi motif must be an ordered rooted star without leaf edges.")
    if (representation.ranks != (8,) or representation.parent_partition(8) != (4, 4)
            or representation.L != 2 or representation.parity != "even"
            or representation.group != "O3" or representation.factorization != "cauchy"
            or representation.subspace != "full"):
        raise ValueError("The first ordered Phi star requires rank 8, Young (4,4), L=2 even O3 full Cauchy.")
    rep_payload = representation.to_dict()
    young = rep_payload["intermediates"]["young_kappa"]
    rotation = rep_payload["intermediates"]["block_rotation"]
    if (young != {"policy": "explicit", "by_block_size": {4: [[4]]}}
            or rotation.get("policy") != "explicit"
            or set(rotation.get("Lambda_values_by_block_size", {}).get(4, ())) != {0, 2, 4}):
        raise ValueError("The first ordered Phi star requires explicit kappa=(4) and block L=0,2,4.")
    catalogue = config["catalogue"]
    _keys(catalogue, {"ranks", "nmax_per_rank", "lmax_per_rank",
                      "source_block_partitions_by_rank", "fixed_content", "selection"},
          "basis.catalogue")
    if tuple(catalogue["ranks"]) != (8,):
        raise ValueError("The ordered Phi catalogue must select rank eight only.")
    if (_rank_map(catalogue["nmax_per_rank"], (8,), "nmax_per_rank", 1) != {8: 2}
            or _rank_map(catalogue["lmax_per_rank"], (8,), "lmax_per_rank", 0) != {8: 1}):
        raise ValueError("The first ordered Phi star requires two radial and l=1 source channels.")
    blocks = _integer_key_map(catalogue["source_block_partitions_by_rank"],
                              "source_block_partitions_by_rank")
    if blocks != {8: [[4, 4]]}:
        raise ValueError("The first ordered Phi star requires the [4,4] source blocks.")
    fixed = catalogue["fixed_content"]
    if not isinstance(fixed, (tuple, list)) or len(fixed) != 2:
        raise ValueError("The ordered Phi star requires exactly two fixed-content records.")
    for radial_index, record in enumerate(fixed):
        _keys(record, {"factor", "copies"}, "basis.catalogue.fixed_content")
        _keys(record["factor"], {"species", "radial_index", "l"},
              "basis.catalogue.fixed_content.factor")
        if (record["factor"] != {"species": species[0], "radial_index": radial_index, "l": 1}
                or _integer(record["copies"], "fixed-content copies") != 4):
            raise ValueError("Ordered Phi fixed content must have four n=0,l=1 then four n=1,l=1 factors.")
    selection = catalogue["selection"]
    _keys(selection, {"coupling_paths"}, "basis.catalogue.selection")
    paths = selection["coupling_paths"]
    if (not isinstance(paths, (tuple, list)) or len(paths) != 1
            or paths[0] != {"young_kappa": ["(4)", "(4)"], "Lambda": [0, 2]}):
        raise ValueError("The first ordered Phi star selects only kappa=(4),(4), block L=(0,2).")
    _keys(runtime, {"evaluator", "neighbors", "cache", "dtype", "device",
                    "construction", "resource_limits"}, "runtime")
    _factor_construction_options(runtime)
    cache = runtime.get("cache", {"mode": "auto"})
    _keys(cache, {"mode"}, "runtime.cache")
    if (runtime.get("evaluator") != "torch" or runtime.get("dtype") != "float64"
            or runtime.get("device") != "cpu" or runtime.get("neighbors") not in {"ase", "auto"}
            or cache.get("mode", "auto") not in {"auto", "off"}):
        raise ValueError("The first ordered Phi star requires torch float64 CPU and auto/off cache.")
    request = {
        "content": [1, 1, 1, 1, 2, 2, 2, 2], "input_Ls": [1] * 8,
        "target_L": 2, "target_permutation": "young:4,4", "carrier": "Phi",
        "carrier_options": {
            "slot_count": 8, "permuted_slot_count": 8,
            "factor_action": "permute_explicit_phi_tensor_product_factors",
        },
    }
    structural = plan(request, work_policy="no_coefficients")
    screen = structural.preflight_counts(kind="abstract")
    families = structural.to_dict()["route_inventory"]["families"]
    symmetric_families = tuple(row for row in families
                               if row["block_partitions"] == ((4,), (4,)))
    selected = [row for row in symmetric_families if row["block_Ls"] == (0, 2)]
    full = screen["count"]
    symmetric_count = sum(row["count"] for row in symmetric_families)
    if full != 18 or symmetric_count != 6 or len(selected) != 1 or selected[0]["count"] != 1:
        raise ArithmeticError("The first ordered Phi source disagrees with the compiler route count.")
    compiler_plan = plan(structural._report())
    real_to_complex = real_tesseral_to_complex_multiplet(
        torch.eye(5, dtype=torch.float64), 2,
    ).numpy()
    output_convention = {
        "basis": "real_tesseral", "signed_M_order": list(range(-2, 3)),
        "conversion": "ye3t.core.tesseral.real_tesseral_to_complex_multiplet",
        "real_to_complex_sha256": hashlib.sha256(
            np.ascontiguousarray(real_to_complex, dtype="<c16").view("<f8").tobytes()
        ).hexdigest(),
    }
    component = {
        "name": "main", "kind": "explicit_phi", "ranks": [8],
        "nmax_per_rank": {8: 2}, "lmax_per_rank": {8: 1},
        "source_block_partitions_by_rank": {8: [[4, 4]]},
        "active_compiler_content_ids_by_rank": {8: [1, 2]},
        "single_factors": {"species": list(species), "radial": radial, "chemical": chemical},
        "compiler_request": request,
        "selected_typed_alpha": int(selected[0]["offset"]),
        "full_multiplicity_count": full,
        "selected_block_path_count": symmetric_count,
        "compiler_plan_hash": compiler_plan.convention_hash,
        "output_convention": output_convention,
    }
    payload = {
        "schema": "ye3t_basis_resolution_v1", "species": list(species),
        "components": [component], "representation": rep_payload,
        "runtime": {key: value for key, value in runtime.items() if key != "resource_limits"},
        "warnings": [],
        "capability_report": {
            "basis_create_available": True, "basis_create_reason": "ordered_cluster_only",
            "component_count_status": {"main": "exact_selected_phi_route"},
            "component_materialization_status": {"main": "experimental_ordered_phi_star"},
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return BasisResolution(encoded, hashlib.sha256(encoded.encode("utf-8")).hexdigest())


def resolve_linear_fit_config(config, basis, *, check_optional_dependencies=True):
    """Validate a seven-section linear fit against its constructed basis."""
    required = {"metadata", "representation", "basis", "runtime", "model",
                "targets", "validation"}
    _keys(config, required, "config")
    if set(config) != required:
        raise ValueError("Scalar fit config requires all seven standard sections.")
    _keys(config["metadata"], {"schema", "name", "status",
                               "training_structures", "evaluation_structure",
                               "output_path", "system"}, "metadata")
    if (config["metadata"].get("schema") != "ye3t_config_v1" or
            config["metadata"].get("status", "stable") not in {"stable", "experimental"}):
        raise ValueError("Scalar fit metadata must declare ye3t_config_v1 status.")
    for path_field in ("training_structures", "evaluation_structure", "output_path"):
        path = config["metadata"].get(path_field)
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError("metadata." + path_field + " must be a nonempty path string.")
    if "system" in config["metadata"]:
        system = config["metadata"]["system"]
        if not isinstance(system, Mapping) or any(not isinstance(key, str) for key in system):
            raise ValueError("metadata.system must be a mapping of editable ASE system inputs.")
        try:
            json.dumps(dict(system), sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("metadata.system needs finite portable values.") from error
    if not hasattr(basis, "_resolution"):
        raise ValueError("Config-driven fitting requires a Basis.from_config basis.")
    representation = YE3TRepresentation.from_config(config["representation"])
    resolution = resolve_basis_config(
        config["basis"], representation, config["runtime"],
        check_optional_dependencies=check_optional_dependencies)
    if resolution.sha256 != basis._resolution.sha256:
        raise ValueError("Fit config basis, representation, or runtime differs from the constructed Basis.")
    model = config["model"]
    _keys(model, {"kind", "output", "fit", "reference_energy"}, "model")
    if model.get("kind") != "linear":
        raise ValueError("Configured scalar fitting requires model.kind='linear'.")
    output = model.get("output", {"scope": "total_energy"})
    _keys(output, {"scope"}, "model.output")
    if output.get("scope") == "per_atom":
        if basis.source == "configured":
            basis._materialize_configured()
        if (basis.source != "tagged_carriers" and not (
                basis.source == "density" and getattr(basis, "_density_full_m", False))
                or representation.L <= 0):
            raise ValueError("Per-atom full-M fitting requires a density or selected tagged L>0 Basis.")
        if "reference_energy" in model:
            raise ValueError("Per-atom covariant fits do not accept scalar reference energies.")
        fit = model.get("fit")
        _keys(fit, {"solver", "alpha", "solver_options"}, "model.fit")
        solver = fit.get("solver", "ridge")
        if solver not in {"ridge", "lasso", "ard"}:
            raise ValueError("Per-atom solver must be ridge, lasso, or ard.")
        options = fit.get("solver_options", {})
        if not isinstance(options, Mapping) or "fit_intercept" in options or any(
                not isinstance(key, str) for key in options):
            raise ValueError("Per-atom solver_options must be a mapping without fit_intercept.")
        try:
            portable_options = json.loads(json.dumps(dict(options), sort_keys=True, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise ValueError("Per-atom solver_options must contain finite portable values.") from error
        if solver == "ridge" and portable_options:
            raise ValueError("Per-atom ridge does not accept solver_options.")
        if solver == "ard" and "alpha" in fit:
            raise ValueError("Per-atom ARD uses solver_options rather than alpha.")
        if solver == "lasso" and "alpha" not in fit:
            raise ValueError("Per-atom LASSO requires alpha.")
        alpha = float(fit.get("alpha", 1e-8))
        if not math.isfinite(alpha) or alpha < 0 or solver == "lasso" and alpha == 0:
            raise ValueError("Per-atom alpha must be finite and positive for LASSO, nonnegative otherwise.")
        targets = config["targets"]
        _keys(targets, {"per_atom", "energy", "forces", "stress"}, "targets")
        if any(targets.get(name) is not None for name in ("energy", "forces", "stress")):
            raise ValueError("Per-atom full-M fitting currently accepts only per_atom targets.")
        target = targets.get("per_atom")
        _keys(target, {"key", "input", "units"}, "targets.per_atom")
        if (not isinstance(target.get("key"), str) or not target["key"] or
                target.get("input") not in {"real_tesseral", "cartesian"} or
                not isinstance(target.get("units"), str) or not target["units"]):
            raise ValueError("Per-atom target needs key, real_tesseral/cartesian input, and units.")
        if target["input"] == "cartesian" and (
                representation.L, representation.parity) not in ((1, "odd"), (2, "even")):
            raise ValueError("Cartesian target input requires polar L=1 odd or STF L=2 even.")
        validation = config["validation"]
        _keys(validation, {"checks"}, "validation")
        checks = validation.get("checks", [])
        if (not isinstance(checks, (tuple, list)) or
                any(not isinstance(check, str) for check in checks) or
                len(set(checks)) != len(checks)
                or any(check not in {"round_trip"} for check in checks)):
            raise ValueError("Per-atom validation currently accepts round_trip only.")
        resolved = {"schema": "ye3t_configured_per_atom_fit_v1",
                    "construction_resolution_sha256": resolution.sha256,
                    "representation": representation.to_dict(),
                    "model": {"kind": "linear", "output": {"scope": "per_atom"},
                              "fit": {"solver": solver,
                                      **({"alpha": alpha} if solver != "ard" else {}),
                                      "solver_options": portable_options}},
                    "targets": {"per_atom": dict(target)},
                    "validation": {"checks": list(checks)}}
        digest = hashlib.sha256(json.dumps(
            resolved, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        return {"output_scope": "per_atom", "method": "ardregression" if solver == "ard" else solver,
                "regularization": alpha, "sklearn_params": (
                    {**portable_options, "alpha": alpha} if solver == "lasso" else portable_options),
                "target_key": target["key"], "target_input": target["input"],
                "target_units": target["units"], "validation_checks": tuple(checks),
                "resolved_fit_config": resolved, "resolved_fit_config_sha256": digest}
    if "fit" not in model or "reference_energy" not in model:
        raise ValueError("Configured scalar model needs fit and reference_energy sections.")
    if output.get("scope") != "total_energy":
        raise ValueError("Configured scalar fitting supports total_energy output only.")
    components = resolution.to_dict()["components"]
    if (len(components) == 1 and components[0]["kind"] == "tagged"
            and config["runtime"].get("evaluator", "auto") != "native_cpu"
            and config["runtime"].get("neighbors", "auto") not in {"auto", "ase"}):
        raise ValueError("Scalar tagged Torch/reference fitting supports auto or ase neighbors; use native_cpu for matscipy.")
    fit = model["fit"]
    _keys(fit, {"solver", "alpha", "solver_options", "weights", "objective", "cross_validation",
                "coefficient_penalty", "normalization_weights", "weight_keys"}, "model.fit")
    objective = fit.get("objective", "source_default")
    if objective not in {"source_default", "physical_mse"}:
        raise ValueError("model.fit.objective must be source_default or physical_mse.")
    coefficient_penalty = fit.get("coefficient_penalty", "raw")
    if coefficient_penalty not in {"raw", "training_normalized"}:
        raise ValueError("model.fit.coefficient_penalty must be raw or training_normalized.")
    if "coefficient_penalty" in fit and objective != "physical_mse":
        raise ValueError("coefficient_penalty requires physical_mse ridge fitting.")
    cross_validation = deepcopy(fit.get("cross_validation"))
    if cross_validation is not None:
        _keys(cross_validation, {"folds", "seed", "alphas", "group_key"}, "model.fit.cross_validation")
        if objective != "physical_mse" or fit.get("solver", "ridge") != "ridge":
            raise ValueError("cross_validation requires physical_mse ridge fitting.")
        if type(cross_validation.get("folds")) is not int or cross_validation["folds"] < 2:
            raise ValueError("cross_validation.folds must be an integer >=2.")
        if type(cross_validation.get("seed")) is not int or cross_validation["seed"] < 0:
            raise ValueError("cross_validation.seed must be a nonnegative integer.")
        alphas = cross_validation.get("alphas")
        if (not isinstance(alphas, (list, tuple)) or not alphas or
                any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or value <= 0 for value in alphas)):
            raise ValueError("cross_validation.alphas must be finite positive numbers.")
        cross_validation["alphas"] = sorted(set(float(value) for value in alphas))
        if cross_validation.get("group_key") is not None and not isinstance(cross_validation["group_key"], str):
            raise ValueError("cross_validation.group_key must be a string or None.")
    solver = fit.get("solver", "ridge")
    if solver not in {"ridge", "lasso", "ard", "external"}:
        raise ValueError("Configured scalar solver must be ridge, lasso, ard, or external.")
    if objective == "physical_mse" and solver not in {"ridge", "external"}:
        raise ValueError("The shared physical_mse fitter supports ridge or an external regressor.")
    if solver == "external" and (objective != "physical_mse" or
            "alpha" in fit or coefficient_penalty != "raw" or "normalization_weights" in fit):
        raise ValueError("External regressors require physical_mse; configure their penalty on the regressor, without alpha or training_normalized.")
    options = fit.get("solver_options", {})
    if not isinstance(options, Mapping):
        raise TypeError("model.fit.solver_options must be a mapping.")
    if "fit_intercept" in options or any(not isinstance(key, str) for key in options):
        raise ValueError("solver_options cannot override fit_intercept and needs string keys.")
    try:
        portable_options = json.loads(json.dumps(
            dict(options), sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("solver_options must contain portable finite JSON values.") from error
    if solver == "ridge" and portable_options:
        raise ValueError("Ridge config does not accept solver_options.")
    if solver == "external":
        _keys(portable_options, {"max_design_bytes"}, "external solver_options")
        limit = portable_options.get("max_design_bytes", 512 * 1024**2)
        if type(limit) is not int or limit <= 0:
            raise ValueError("External max_design_bytes must be a positive integer.")
        portable_options["max_design_bytes"] = limit
    if solver == "ard" and "alpha" in fit:
        raise ValueError("ARD config uses solver_options rather than alpha.")
    if solver == "lasso" and ("alpha" not in fit or "alpha" in portable_options):
        raise ValueError("LASSO config needs one alpha in model.fit.")
    alpha = float(fit.get("alpha", 1e-8))
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("model.fit.alpha must be finite and nonnegative.")
    if objective == "physical_mse" and alpha <= 0:
        raise ValueError("physical_mse ridge requires positive alpha.")
    if solver == "lasso" and alpha <= 0:
        raise ValueError("LASSO alpha must be positive.")
    reference = model["reference_energy"]
    _keys(reference, {"per_species_E0_eV", "fit_E0"}, "model.reference_energy")
    offsets = reference.get("per_species_E0_eV")
    if not isinstance(offsets, Mapping) or set(offsets) != set(basis.elements):
        raise ValueError("Config reference energy must cover every basis species exactly.")
    offsets = {name: float(offsets[name]) for name in basis.elements}
    if any(not math.isfinite(value) for value in offsets.values()):
        raise ValueError("Config reference energies must be finite.")
    fit_E0 = reference.get("fit_E0")
    if type(fit_E0) is not bool:
        raise TypeError("model.reference_energy.fit_E0 must be a boolean.")
    if fit_E0 and len(resolution.to_dict()["components"]) == 1 and (
            resolution.to_dict()["components"][0]["kind"] not in {"density", "shell_density", "tagged"}):
        raise ValueError("Fitted per-species E0 requires a supported scalar source.")
    targets = config["targets"]
    _keys(targets, {"energy", "forces", "stress", "per_atom"}, "targets")
    if "per_atom" in targets:
        raise ValueError("Per-atom configured targets require the later full-M route.")
    if not isinstance(targets.get("energy"), str) or not targets["energy"]:
        raise ValueError("Scalar fit targets.energy must name an energy field.")
    if any(targets.get(name) is not None and
           (not isinstance(targets[name], str) or not targets[name])
           for name in ("forces", "stress")):
        raise ValueError("Scalar force and stress targets must be names or None.")
    weights = fit.get("weights", {})
    _keys(weights, {"energy", "forces", "stress"}, "model.fit.weights")
    if targets.get("stress") is not None and "stress" not in weights:
        raise ValueError("A configured stress target needs an explicit stress weight.")
    row_weights = {"energy": float(weights.get("energy", 1.0)),
                   "forces": float(weights.get("forces", 1.0 if targets.get("forces") else 0.0)),
                   "stress": float(weights.get("stress", 0.0))}
    if (any(not math.isfinite(value) or value < 0 for value in row_weights.values()) or
            not any(row_weights.values()) or
            any(row_weights[name] and targets.get(name) is None
                for name in ("forces", "stress"))):
        raise ValueError("Configured row weights must be finite, nonnegative, and have targets.")
    weight_keys = None
    if "weight_keys" in fit:
        # Per-structure factors from atoms.info multiply the global weights.
        if objective != "physical_mse":
            raise ValueError("model.fit.weight_keys requires physical_mse fitting.")
        weight_keys = fit["weight_keys"]
        _keys(weight_keys, {"energy", "forces", "stress"}, "model.fit.weight_keys")
        if (not weight_keys or
                any(not isinstance(value, str) or not value for value in weight_keys.values())):
            raise ValueError("model.fit.weight_keys values must name atoms.info fields.")
        if any(not row_weights[name] for name in weight_keys):
            raise ValueError("model.fit.weight_keys needs a positive global weight for each named target.")
        weight_keys = {name: weight_keys[name] for name in sorted(weight_keys)}
    normalization_weights = None
    if "normalization_weights" in fit:
        if coefficient_penalty != "training_normalized" or objective != "physical_mse":
            raise ValueError("normalization_weights requires training_normalized physical_mse fitting.")
        normalization_weights = fit["normalization_weights"]
        _keys(normalization_weights, {"energy", "forces", "stress"}, "model.fit.normalization_weights")
        normalization_weights = {name: float(normalization_weights.get(name, row_weights[name]))
                                 for name in row_weights}
        if (any(not math.isfinite(value) or value < 0 for value in normalization_weights.values())
                or any(row_weights[name] and not normalization_weights[name] for name in row_weights)
                or any(normalization_weights[name] and targets.get(name) is None
                       for name in ("forces", "stress"))):
            raise ValueError("Normalization weights must cover every fitted target with a positive finite weight.")
    validation = config["validation"]
    _keys(validation, {"checks"}, "validation")
    checks = validation.get("checks", [])
    if (not isinstance(checks, (tuple, list)) or
            any(not isinstance(name, str) or
                name not in {"force_fd", "round_trip"} for name in checks) or
            len(set(checks)) != len(checks)):
        raise ValueError("Configured scalar validation checks must be force_fd or round_trip.")
    resolved_fit = {
        "schema": "ye3t_configured_scalar_fit_v1",
        "training_provenance_status": "recorded_not_derivable_from_deployed_coefficients",
        "metadata": {"schema": "ye3t_config_v1",
                     "name": config["metadata"].get("name"),
                     "status": config["metadata"].get("status", "stable")},
        "construction": json.loads(json.dumps({
            "representation": representation.to_dict(),
            "basis": config["basis"], "runtime": config["runtime"]},
            sort_keys=True, allow_nan=False)),
        "basis_resolution": resolution.to_dict(),
        "basis_resolution_sha256": resolution.sha256,
        "model": {"kind": "linear", "output": {"scope": "total_energy"},
                  "fit": {"solver": solver,
                          **({"alpha": alpha} if solver not in {"ard", "external"} else {}),
                          **({"objective": objective} if "objective" in fit else {}),
                          **({"coefficient_penalty": coefficient_penalty} if "coefficient_penalty" in fit else {}),
                          **({"normalization_weights": normalization_weights} if normalization_weights is not None else {}),
                          **({"cross_validation": cross_validation} if cross_validation is not None else {}),
                          **({"weight_keys": weight_keys} if weight_keys is not None else {}),
                          "solver_options": portable_options,
                          "weights": row_weights},
                  "reference_energy": {"per_species_E0_eV": offsets,
                                       "fit_E0": fit_E0}},
        "targets": {"energy": targets["energy"],
                    "forces": targets.get("forces"),
                    "stress": targets.get("stress")},
        "validation": {"checks": list(checks)},
    }
    resolved_fit_hash = hashlib.sha256(json.dumps(
        resolved_fit, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()
    return {"objective": objective, "cross_validation": cross_validation,
            "coefficient_penalty": coefficient_penalty, "normalization_weights": normalization_weights,
            "method": {"ridge": "ridge", "lasso": "lasso",
                       "ard": "ardregression", "external": "external"}[solver],
            "max_design_bytes": portable_options.get("max_design_bytes"),
            "regularization": alpha if solver == "ridge" else 1e-8,
            "sklearn_params": ({**portable_options, "alpha": alpha}
                               if solver == "lasso" else portable_options if solver == "ard" else None),
            "reference_energies": offsets, "fit_E0": fit_E0,
            "energy_weight": row_weights["energy"],
            "force_weight": row_weights["forces"],
            "stress_weight": row_weights["stress"],
            "weight_keys": weight_keys,
            "energy_key": targets["energy"],
            "force_key": targets.get("forces") or "forces",
            "stress_key": targets.get("stress") or "stress",
            "validation_checks": tuple(checks),
            "resolved_fit_config": resolved_fit,
            "resolved_fit_config_sha256": resolved_fit_hash}


def _factor_construction_options(runtime):
    construction = runtime.get("construction", {})
    _keys(construction, {"backend", "coefficient_layout"}, "runtime.construction")
    backend = construction.get("backend", "auto")
    if not isinstance(backend, str) or backend not in CONSTRUCTION_BACKENDS:
        raise ValueError("runtime.construction.backend must be auto, cpp, or python.")
    if construction.get("coefficient_layout", "auto") != "auto":
        raise ValueError("External factor coefficient_layout overrides are not integrated; use coefficient_layout='auto'.")
    limits = runtime.get("resource_limits", {})
    _keys(limits, {"maximum_fixed_contents"}, "runtime.resource_limits")
    limit = limits.get("maximum_fixed_contents", 4096)
    if type(limit) is not int or limit < 1:
        raise ValueError("runtime.resource_limits.maximum_fixed_contents must be a positive integer.")
    return backend, limit


class CoupledFactorCataloguePreview:
    """Preview an external factor content or a normalized scalar source."""

    def __init__(self, *, resolution=None, _structural_plan=None, _maximum_fixed_contents=4096):
        self._report = None
        self._payload = resolution.to_dict() if resolution is not None else None
        self._plan = None
        self._union = _structural_plan
        self._maximum_fixed_contents = _maximum_fixed_contents

    def _union_plan(self):
        from ye3t.couplings import plan

        if self._union is None:
            self._union = plan(self._payload["request"], work_policy="no_coefficients")
        return self._union

    def plan(self):
        from ye3t.couplings import plan

        centers = self._payload.get("center_requests") if self._payload is not None else None
        if not centers:
            return self._union_plan()
        if self._plan is None:
            name = self._payload["source"]
            self._plan = plan({"family": "construction_catalogue", "species": self._payload["species"],
                "components": ({"name": name, "kind": name, "groups": tuple(
                    {"request": centers[center], "center": center}
                    for center in self._payload["species"])},)}, work_policy="no_coefficients")
        return self._plan

    def counts(self, *, maximum_fixed_contents=None):
        limit = (self._payload["runtime"].get("resource_limits", {}).get("maximum_fixed_contents", 4096)
                 if self._payload is not None else self._maximum_fixed_contents)
        if maximum_fixed_contents is not None:
            limit = int(maximum_fixed_contents)
        if limit < 1:
            raise ValueError("maximum_fixed_contents must be positive.")
        if self._payload is None:
            return self.plan().preflight_counts(kind="abstract", limits={"maximum_fixed_contents": limit})
        return self.plan().preflight_counts(limits={"maximum_fixed_contents": limit})

    def _coordinate_report(self):
        """Resolve the union and root selections for explicit coordinate consumers."""
        if self._report is None:
            report = self._union_plan()._report()
            report = {**report, "component_name": self._payload["source"]}
            if "center_requests" in self._payload:
                coordinates = {center: [] for center in self._payload["species"]}
                for row in self.plan().iter_labels():
                    coordinates[row["center"]].append(row["label"]["coordinate_id"])
                report["center_coordinates"] = coordinates
            self._report = report
        return self._report

    def intermediates(self, *, center=None, kind="abstract"):
        """Return complete compiler labels for the selected scalar sources."""
        if self._payload is None:
            if center is not None:
                raise ValueError("Supplied factor catalogues do not select a center.")
            return {"main": {"labels": deepcopy(list(self.plan().iter_labels(kind=kind))),
                             "label_scope": kind,
                             "coefficient_materialization_performed": False,
                             "provenance": "ye3t.couplings.plan.iter_labels"}}
        if center is not None and center not in self._payload["species"]:
            raise ValueError("center must be a configured species name.")
        if self._payload.get("center_requests"):
            labels = [row["label"] for row in self.plan().iter_labels(kind=kind, center=center)]
        else:
            labels = list(self.plan().iter_labels(kind=kind))
        return {self._payload["source"]: {
            "labels": deepcopy(labels), "label_scope": kind,
            "coefficient_materialization_performed": False,
            "provenance": "ye3t.couplings.plan.iter_labels"}}

    def repeated_content_summary(self):
        if self._payload is None:
            request = self.plan().to_dict()["request"]
            return {"coefficient_materialization_performed": False,
                    "content_source": "ye3t.couplings.plan",
                    "block_sizes": tuple(request["block_sizes"]),
                    "channels": request["channels"]}
        report = self._coordinate_report()
        request = report["request"]
        if "catalogue" in request:
            return {"coefficient_materialization_performed": False,
                    "content_source": "ye3t.couplings.count",
                    "rank_inventory": deepcopy(report["rank_inventory"]),
                    "selected_records": deepcopy(report["selected_records"])}
        return {"coefficient_materialization_performed": False,
                "content_source": "ye3t.couplings.count",
                "block_sizes": tuple(request["block_sizes"]),
                "channels": deepcopy(request["channels"])}


def _tagged_carrier_catalogue_config(component, representation, record_cap):
    """Keep retained-multiplet preview and materialization on the same inputs."""
    ranks = component["ranks"]
    return {
        "ranks": ranks,
        "nmax_per_rank": component["nmax_per_rank"],
        "lmax_per_rank": component["lmax_per_rank"],
        "source_block_partitions_by_rank": component["source_block_partitions_by_rank"],
        **({"l_mean_max_per_rank": component["l_mean_max_per_rank"]}
           if "l_mean_max_per_rank" in component else {}),
        **({"role_block_partitions_by_rank": component["role_block_partitions_by_rank"]}
           if "role_block_partitions_by_rank" in component else {}),
        **({"tag_counts": component["tag_counts_per_rank"][str(ranks[0])]}
           if len(ranks) == 1 else
           {"tag_counts_by_rank": component["tag_counts_per_rank"]}),
        "input_Lmax": representation["parent"]["L"],
        **({"angular_basis_backend": component.get("angular_basis_backend", "normalized_cg_paths_v2"),
            "target_Ls": [representation["parent"]["L"]]}
           if "tag_realization" in component else {}),
        **({"source_sectors": representation["source_sectors"]}
           if "tag_realization" in component and "source_sectors" in representation else {}),
        **({"intermediate_selection": representation["intermediates"]}
           if "tag_realization" in component and representation["intermediates"] != {
               "young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}} else {}),
        **({key: component[key] for key in ("angular_patterns_by_rank", "chemical_patterns_by_rank")
            if key in component} if "tag_realization" in component else {}),
        "max_records_per_rank": None if "tag_realization" in component else record_cap,
        **{name: {str(rank): values[str(rank)] for rank in ranks}
           for name, values in representation["uncoupled_factor_inputs"].items()
           if name in {"eta_max_per_rank", "retained_max_per_rank"}},
    }


class CataloguePreview:
    """Purpose: Preview selected physical contents and compiler multiplicities.

    Mathematical contract: Exact tagged physical-image counts precede evaluator
    compilation. Unresolved selections require cached exact source-image work.
    Inputs: A frozen BasisResolution.
    Outputs: Structural repetition and count reports.
    Does not: Evaluate geometry or certify an evaluator. Structural repetition
    previews remain coefficient-free; exact counts report source-coefficient work.
    """

    def __init__(self, resolution, *, maximum_fixed_contents=4096):
        self._resolution = resolution
        self._maximum_fixed_contents = int(maximum_fixed_contents)
        self._plans = {}
        self._bound_plan = None

    def plan(self, *, maximum_fixed_contents=None):
        """Prepare one reusable compiler plan without coefficients or labels."""
        from ye3t.couplings import plan
        from .catalogue_planning import _catalogue_plan_request

        limit = self._maximum_fixed_contents if maximum_fixed_contents is None else int(maximum_fixed_contents)
        if limit < 1:
            raise ValueError("maximum_fixed_contents must be positive.")
        if self._bound_plan is not None:
            return self._bound_plan
        if limit not in self._plans:
            self._plans[limit] = plan(_catalogue_plan_request(
                self._resolution, maximum_fixed_contents=limit), work_policy="no_coefficients")
        return self._plans[limit]

    def _bind_stored_request(self, request, *, selected_by_rank):
        """Keep a verified historical model's actual coordinates in previews."""
        from ye3t.couplings import plan

        envelope = self.plan().to_dict()["request"]
        component, = envelope["components"]
        group, = component["groups"]
        if group["center"] is not None:
            raise ValueError("Stored source binding requires a shared root layout.")
        group["request"] = deepcopy(request)
        bound = plan(envelope, work_policy="no_coefficients")
        bound._bind_stored_inventory(request, dict(selected_by_rank),
            target_L=self._resolution.to_dict()["representation"]["parent"]["L"])
        self._plans = {self._maximum_fixed_contents: bound}
        self._bound_plan = bound

    def repeated_content_summary(self):
        """Report candidate complete (eta,l) repetitions before parity filtering."""
        payload = self._resolution.to_dict()
        summary = {}
        for component in payload["components"]:
            if component["kind"] == "explicit_phi":
                summary[component["name"]] = [{
                    "rank": 8, "partition": [4, 4],
                    "candidate_fixed_contents_before_parity": 1,
                    "source": "one_user_selected_complete_content",
                }]
                continue
            rows = []
            for rank in component["ranks"]:
                if rank not in component.get("generated_ranks", component["ranks"]):
                    continue
                lmax = component["lmax_per_rank"][str(rank)]
                for partition in component["source_block_partitions_by_rank"][str(rank)]:
                    candidates = count_canonical_leaf_labelings(
                        rank, component["active_compiler_content_ids_by_rank"][str(rank)], range(lmax + 1),
                        multiplicity_partitions=(partition,),
                        eta_max=component.get("eta_max_per_rank", {}).get(str(rank)),
                        l_mean_max=component.get("l_mean_max_per_rank", {}).get(str(rank)),
                    )
                    rows.append({"rank": rank, "partition": partition,
                                 "candidate_fixed_contents_before_parity": int(candidates)})
            for record in component.get("explicit_contents", ()):
                rows.append({"rank": record["rank"], "partition": record["block_sizes"],
                             "center": record["center"], "source": "explicit_content",
                             "candidate_fixed_contents_before_parity": 1})
            summary[component["name"]] = rows
        return {"coefficient_materialization_performed": False,
                "content_source": "ye3t.core.basis.count_canonical_leaf_labelings",
                "repetition_definition": "maximum multiplicity of one complete (eta,l) factor",
                "parity_filter_applied": False,
                "component_capability_status": payload["capability_report"]["component_count_status"],
                "by_component": summary}

    def counts(self, *, maximum_fixed_contents=None):
        """Screen independent inventories without constructing labels or maps.

        Unresolved physical images remain explicit. Use
        ``catalogue.plan().resolve_physical_image()`` to request that work.
        """
        limit = self._maximum_fixed_contents if maximum_fixed_contents is None else int(maximum_fixed_contents)
        screen = self.plan(maximum_fixed_contents=limit).preflight_counts(
            limits={"maximum_fixed_contents": limit})
        components = {}
        for name, record in screen.get("by_component", {}).items():
            groups = record["groups"]
            exact = all(group.get("physical_count_proved", False) for group in groups)
            shared = len(groups) == 1 and groups[0]["center"] is None
            row = groups[0] if shared else {}
            source_status = self._resolution.capability_report["component_count_status"][name]
            if source_status.startswith("unsupported_"):
                status = source_status
            elif source_status == "exact_selected_phi_route":
                status = source_status
            elif source_status == "exact_density_fixed_content" and exact:
                status = "exact_fixed_content_compiler_count"
            elif "selected_target" in row and exact:
                status = "exact_independent_retained_inventory"
            else:
                status = "exact_independent_pooled_inventory" if exact else "raw_upper_bound_deferred_to_compile"
            item = {**record, "status": status,
                    "coefficient_materialization_performed": False,
                    "label_allocations": 0, "provenance": "ye3t.couplings.plan.preflight_counts",
                    "exact_image_count": record.get("per_center") if exact else None,
                    "reason": row.get("reason") if not exact else None}
            if source_status == "exact_selected_phi_route":
                component = next(component for component in self._resolution.to_dict()["components"]
                                 if component["name"] == name)
                item.update(full_sector_multiplicity=row["available_multiplet_count"],
                            selected_block_path_count=component["selected_block_path_count"],
                            selected_path_count=row["multiplet_count"],
                            selected_full_alpha=component["selected_typed_alpha"])
            if shared and "count_by_rank" in row:
                if source_status == "exact_density_fixed_content" and any(value == 0 for value in row["count_by_rank"].values()):
                    raise ValueError(f"{name} has a rank with no symmetry-compatible compiler labels.")
                item["by_rank_per_center"] = row["count_by_rank"]
                item["independent_inventory"] = {"count_by_rank": row["count_by_rank"],
                    "rule": row.get("independent_inventory_rule", row.get("proof")),
                    "coefficient_materialization_performed": False}
                if "source_profile" in row:
                    item["independent_inventory"]["source_profile"] = row["source_profile"]
            raw_by_rank = row.get("raw_counts_by_rank", row.get("count_by_rank") if "selected_target" in row else None)
            if raw_by_rank is not None:
                item["raw_opportunities_by_rank"] = raw_by_rank
                item["raw_opportunity_count"] = row.get("raw_multiplet_count", row.get("multiplet_count"))
                item["physical_image_upper_bound"] = item["raw_opportunity_count"]
            item["count"] = item.get("per_center") if exact else None
            if not shared:
                item["by_rank_by_center"] = {group["center"]: group.get("count_by_rank") for group in groups}
            if record.get("per_center") is None:
                item.pop("per_center", None)
            components[name] = item
        total = (sum(item["per_center"] for item in components.values())
                 if screen["status"] == "exact" and components
                 and all("per_center" in item for item in components.values()) else None)
        return {"coefficient_materialization_performed": False, "label_allocations": 0,
                "label_source": "ye3t.couplings.plan.preflight_counts",
                "by_component": components, "exact_total_per_center": total,
                "screening": screen}


    def intermediates(self, *, center=None, component=None, kind="abstract"):
        """Inspect candidate paths or qualified independent physical coordinates.

        Abstract inspection prepares labels without source-image construction.
        Independent physical inspection uses the same plan's accepted selection;
        unresolved images require an explicit resolve_physical_image() call.
        """
        payload = self._resolution.to_dict()
        if center is not None and center not in payload["species"]:
            raise ValueError("center must be a configured species name.")
        components = [row for row in payload["components"] if component is None or row["name"] == component]
        if not components:
            raise ValueError("Unknown basis component.")
        inventory = self.counts()["by_component"]
        result = {row["name"]: {"labels": [],
            "independent_inventory": deepcopy(inventory[row["name"]]),
            "label_scope": kind, "coefficient_materialization_performed": False,
            "provenance": "ye3t.couplings.plan.iter_labels"} for row in components}
        for row in self.plan().iter_labels(kind=kind, component=component, center=center):
            label = row["label"]
            result[row["component"]]["labels"].append(
                label.to_dict() if hasattr(label, "to_dict") else deepcopy(label))
        return result
