"""Catalogue previews distinguish candidate labels from independent physical images."""

import pytest

from ye3t import YE3TRepresentation, couplings
from ye3t.couplings import tagged_cauchy_general as general
from ye3t_methods import Basis
from ye3t_methods.config import preset_config


def _basis(radial_count=1):
    config = preset_config("tagged", species=["Si"], cutoff_A=4.)
    config["basis"]["catalogue"].update(
        nmax_per_rank={rank: radial_count for rank in range(1, 5)},
        source_block_partitions_by_rank={rank: [[rank]] for rank in range(1, 5)})
    config["representation"]["uncoupled_factor_inputs"]["l_max_per_rank"] = {
        rank: 0 for rank in range(1, 5)}
    config["runtime"]["cache"] = {"mode": "off"}
    return Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])


def test_intermediate_inspection_uses_the_same_plan_without_source_images(monkeypatch):
    basis = _basis()
    assert Basis.__module__ == "ye3t_methods.linear"
    plan = basis.catalogue.plan()

    def forbidden(*args, **kwargs):
        pytest.fail("Intermediate inspection materialized coupling coefficients or a physical image.")

    monkeypatch.setattr(couplings, "compile", forbidden)
    monkeypatch.setattr(general, "_general_source_image_inventory", forbidden)
    suggestions = basis.catalogue.intermediates(center="Si")["main"]
    assert suggestions["label_scope"] == "abstract"
    assert suggestions["coefficient_materialization_performed"] is False
    assert suggestions["provenance"] == "ye3t.couplings.plan.iter_labels"
    candidates = tuple(plan.iter_labels(kind="abstract", center="Si", component="main"))
    assert suggestions["labels"] == [row["label"] for row in candidates]
    independent = basis.catalogue.intermediates(center="Si", kind="independent_physical")["main"]
    assert len(independent["labels"]) == basis.catalogue.counts()["exact_total_per_center"]
    assert {row["coordinate_id"] for row in independent["labels"]} <= {
        row["coordinate_id"] for row in suggestions["labels"]}
    assert basis.catalogue.plan() is plan


def test_intermediate_component_and_root_selection_fail_clearly():
    basis = _basis()
    with pytest.raises(ValueError, match="species"):
        basis.catalogue.intermediates(center="O")
    with pytest.raises(ValueError, match="component"):
        basis.catalogue.intermediates(component="missing")
