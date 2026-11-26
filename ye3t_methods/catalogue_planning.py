"""Prepare standardized basis source requests for compiler screening."""


def _catalogue_plan_request(resolution, *, maximum_fixed_contents=4096):
    """Translate a frozen BasisResolution into count-free compiler requests."""
    from ye3t.couplings import tagged_cauchy_carriers_request, tagged_cauchy_image_request
    from .config import CataloguePreview, _explicit_tagged_request, _tagged_carrier_catalogue_config

    limit = int(maximum_fixed_contents)
    if limit < 1:
        raise ValueError("maximum_fixed_contents must be positive")
    payload = resolution.to_dict()
    species = tuple(payload["species"])
    representation = payload["representation"]
    target = {"L_R": representation["parent"]["L"], "parity": representation["parent"]["parity"],
              "group": representation["group"]}
    statuses = payload["capability_report"]["component_count_status"]
    candidates = {} if "request" in payload else CataloguePreview(resolution).repeated_content_summary()["by_component"]
    total = sum(row["candidate_fixed_contents_before_parity"] for rows in candidates.values() for row in rows)
    if total > limit:
        raise MemoryError(f"Catalogue has {total} candidate fixed contents before parity filtering; "
                          f"maximum_fixed_contents={limit}.")

    components = []
    for component in payload["components"]:
        name, kind = component["name"], component["kind"]
        status = statuses[name]
        if "request" in payload:
            groups = ({"request": payload["request"], "center": None, "physical_domain": "unproved",
                       "reason": "scalar_source_catalogue_screening_unavailable"},)
        elif kind == "explicit_phi":
            request = {**component["compiler_request"],
                       "metadata": {"selected_typed_alpha": component["selected_typed_alpha"]}}
            groups = ({"request": request, "center": None, "physical_domain": "unproved",
                       "reason": "ordered_phi_physical_image_unproved"},)
        elif "explicit_contents" in component and "tag_realization" not in component:
            groups = tuple({"request": _explicit_tagged_request(payload, component, center),
                            "center": center, "physical_domain": "pooled_tagged_source"} for center in species)
        elif kind == "density":
            catalogue = {key: component[key] for key in (
                "ranks", "lmax_per_rank", "source_block_partitions_by_rank", "eta_max_per_rank",
                "l_mean_max_per_rank",
            ) if key in component}
            catalogue["content_ids_by_rank"] = component["active_compiler_content_ids_by_rank"]
            request = {"family": "fixed_content_catalogue", "catalogue": catalogue,
                       "carrier": "ACE_density", "target_permutation": "trivial", "target_rotation": target}
            proved = status == "exact_density_fixed_content" and component["radial_family"] == "pace_chebexp_cos"
            groups = ({"request": request, "center": None,
                       "physical_domain": "independent_density_moments" if proved else "unproved",
                       **({"reason": status if status != "exact_density_fixed_content" else
                                     "density_primitive_independence_unproved"} if not proved else {})},)
        elif status in {"tagged_carrier_raw_opportunities_available", "tagged_star_v5_available"}:
            record_counts = _record_counts(component["ranks"], candidates[name])
            catalogue = _tagged_carrier_catalogue_config(component, representation, max(record_counts.values()))
            centers = species if "explicit_contents" in component else (None,)
            groups = []
            for center in centers:
                selected_catalogue = dict(catalogue)
                if "explicit_contents" in component:
                    additions = {}
                    for row in component["explicit_contents"]:
                        if row["center"] == center:
                            additions.setdefault(str(row["rank"]), []).append(
                                {key: value for key, value in row.items() if key not in {"rank", "center"}})
                    selected_catalogue.update(additional_source_contents_by_rank=additions,
                                              generated_ranks=component["generated_ranks"])
                request = tagged_cauchy_carriers_request(
                    catalogue=selected_catalogue,
                    species=species,
                    **({key: component[key] for key in ("tag_realization", "background_policy", "pooling_normalization")}
                       if "tag_realization" in component else {}),
                    **({"rotation_group": representation["group"]} if "tag_realization" in component else {}),
                    **({"target_Ls": (target["L_R"],),
                        "target_parity": target["parity"] if representation["group"] == "O3" else None}
                       if "tag_realization" in component else {}),
                )
                groups.append({"request": request, "center": center,
                               "physical_domain": {"kind": "retained_tagged_source", "target_rotation": target}})
            groups = tuple(groups)
        else:
            record_counts = _record_counts(component["ranks"], candidates[name])
            catalogue = {key: component[key] for key in (
                "nmax_per_rank", "lmax_per_rank", "source_block_partitions_by_rank", "source_profile",
                "angular_patterns_by_rank", "chemical_patterns_by_rank", "l_mean_max_per_rank",
                "role_block_partitions_by_rank",
            ) if key in component}
            catalogue.update(
                tag_counts_by_rank=component["tag_counts_per_rank"],
                max_records_per_rank=record_counts,
                max_features_per_rank="all",
                angular_basis_backend="exact_weight_space_v1",
            )
            catalogue.update({name: {str(rank): values[str(rank)] for rank in component["ranks"]}
                              for name, values in representation["uncoupled_factor_inputs"].items()
                              if name in {"eta_max_per_rank", "retained_max_per_rank"}})
            intermediates = representation["intermediates"]
            if intermediates != {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}}:
                catalogue["intermediate_selection"] = intermediates
            request = tagged_cauchy_image_request(catalogue=catalogue, species=species)
            supported = status == "tagged_raw_upper_bound_available"
            groups = ({"request": request, "center": None,
                       "physical_domain": "pooled_tagged_source" if supported else "unproved",
                       **({"reason": status} if not supported else {})},)
        components.append({"name": name, "kind": kind, "groups": groups})
    return {"family": "construction_catalogue", "species": species, "components": tuple(components)}


def _record_counts(ranks, rows):
    counts = dict.fromkeys(ranks, 0)
    for row in rows:
        counts[row["rank"]] += row["candidate_fixed_contents_before_parity"]
    return counts
