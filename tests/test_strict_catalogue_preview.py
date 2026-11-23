"""Public preflight stays coefficient-free from config to the returned counts."""

import pytest

from ye3t import couplings
from ye3t.couplings import lifted_cauchy_scalar as scalar, tagged_cauchy_general as general
from ye3t.representations import young_sectors
from ye3t_methods import Basis

from test_fixed_tag_star_profiles import _inputs
from test_public_config import _config as density_config


pytestmark = pytest.mark.fast


def test_config_does_not_import_occurrence_evaluator(monkeypatch):
    import builtins
    import importlib
    from ye3t_methods import shell_linear

    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.endswith("tagged_cauchy_carriers") or name == "ye3t.runtime.execution_plan":
            raise AssertionError("Configuration imported an occurrence evaluator")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    importlib.reload(shell_linear)
    representation, config, runtime = density_config()
    basis = Basis.from_config(config, representation=representation, runtime=runtime)
    assert basis._descriptor is None
    assert basis.catalogue.counts()["exact_total_per_center"] > 0


def _guard(monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("Standardized screening materialized labels or coefficients")
    for module, names in (
        (couplings, ("count", "compile")),
        (scalar, ("_compile_block_template", "_role_schur_pivot_metadata")),
        (general, ("_general_count", "_build_general_source_image_inventory")),
        (young_sectors, ("CoupledIrrepLabel", "_build_exact_symbolic_projector_sector")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, forbid)


def _reference_density_counts(basis):
    """Bounded legacy full-sector reference, outside production screening."""
    from ye3t.core.basis.validation import iter_canonical_leaf_labelings

    payload = basis.resolution.to_dict()
    component, = payload["components"]
    assert component["kind"] == "density"
    target = payload["representation"]["parent"]
    by_rank = {}
    for rank in component["ranks"]:
        total = 0
        for content, angular in iter_canonical_leaf_labelings(
                rank, component["active_compiler_content_ids_by_rank"][str(rank)],
                range(component["lmax_per_rank"][str(rank)] + 1),
                multiplicity_partitions=component["source_block_partitions_by_rank"][str(rank)],
                eta_max=component.get("eta_max_per_rank", {}).get(str(rank))):
            natural = "odd" if sum(angular) % 2 else "even"
            if payload["representation"]["group"] == "O3" and natural != target["parity"]:
                continue
            report = couplings.count(content=content, input_Ls=angular,
                target_L=target["L"], target_permutation="trivial", carrier="ACE_density")
            total += report.counts_by_target[target["L"]]
        by_rank[rank] = total
    return by_rank


def test_ordinary_counts_from_config_are_strict(monkeypatch):
    representation, config, runtime = density_config()
    expected_basis = Basis.from_config(config, representation=representation, runtime=runtime)
    expected = _reference_density_counts(expected_basis)
    _guard(monkeypatch)
    basis = Basis.from_config(config, representation=representation, runtime=runtime)
    prepared = basis.catalogue.plan()
    result = basis.catalogue.counts()
    assert basis.catalogue.plan() is prepared
    assert basis._descriptor is None and basis._labels == ()
    assert result["label_allocations"] == 0
    assert result["coefficient_materialization_performed"] is False
    assert result["exact_total_per_center"] == sum(expected.values())
    assert result["by_component"]["main"]["by_rank_per_center"] == expected


@pytest.mark.parametrize("profile, expected", [("A", 1), ("B", 4)])
def test_pooled_profiles_are_strict_and_request_is_reused(profile, expected, monkeypatch):
    representation, config, runtime = _inputs(profile)
    _guard(monkeypatch)
    basis = Basis.from_config(config, representation=representation, runtime=runtime)
    prepared = basis.catalogue.plan()
    result = basis.catalogue.counts()
    assert result["exact_total_per_center"] == expected
    assert result["by_component"]["main"]["independent_inventory"]["count_by_rank"] == {4: expected}
    request = basis.cauchy_compiler_request()
    assert request == prepared.to_dict()["request"]["components"][0]["groups"][0]["request"]
    assert basis._descriptor is None and basis._labels == ()
    assert result["label_allocations"] == 0


def test_unknown_pooled_union_does_not_start_image_resolution(monkeypatch):
    representation, config, runtime = _inputs("B")
    config["catalogue"]["nmax_per_rank"] = {4: 2}
    _guard(monkeypatch)
    basis = Basis.from_config(config, representation=representation, runtime=runtime)
    result = basis.catalogue.counts()
    assert result["exact_total_per_center"] is None
    assert result["by_component"]["main"]["exact_image_count"] is None
    assert result["by_component"]["main"]["groups"][0]["reason"] == "mixed_source_union_requires_source_image_resolution"
    assert result["coefficient_materialization_performed"] is False
