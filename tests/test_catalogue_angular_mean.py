"""Angular selection reaches compiler counts, labels and built descriptor axes."""

import numpy as np
import pytest
from ase import Atoms

from ye3t import YE3TRepresentation, couplings
from ye3t_methods.linear import Basis
from ye3t_methods.config import preset_config


@pytest.mark.parametrize("kind", ["density", "tagged", "shell_density"])
def test_mean_bound_is_shared_by_preview_labels_and_materialization(kind, monkeypatch):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    config = preset_config(kind, species=["Si"], cutoff_A=4.)
    config["basis"]["catalogue"].update(
        nmax_per_rank={rank: 1 for rank in range(1, 5)},
        source_block_partitions_by_rank={rank: [[rank]] for rank in range(1, 5)},
        l_mean_max_per_rank=[.5]*4)
    config["representation"]["uncoupled_factor_inputs"]["l_max_per_rank"] = {rank: 1 for rank in range(1, 5)}
    config["runtime"].update(evaluator="torch", cache={"mode": "off"}, construction={"backend": "python"})
    if kind == "density":
        config["basis"]["single_factors"]["radial"].update(
            family="pace_chebexp_cos", cutoff_width_A=1., **{"lambda": 5.})
    basis = Basis.from_config(config["basis"],
        representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])
    def forbidden(*args, **kwargs):
        pytest.fail("Strict catalogue screening invoked labels or coefficients.")
    with monkeypatch.context() as guards:
        guards.setattr(couplings, "count", forbidden)
        guards.setattr(couplings, "compile", forbidden)
        preview = basis.catalogue.counts()
    screen = preview.get("screening", preview)
    assert screen["status"] == "exact" and screen["label_allocations"] == 0
    plan = basis.catalogue.plan()
    planned = tuple(plan.iter_labels(kind="independent_physical"))
    assert len(planned) == screen["count"]
    assert screen["count"] == len(basis.labels)
    values = basis.create(Atoms("Si4", positions=[[0, 0, 0], [.7, .1, 0], [0, .8, .2], [.1, 0, .9]]))
    assert values.shape == (4, len(planned)) and np.isfinite(values).all()
    # Every selected repeated block has one l value. A mean cap below one
    # selects l=0 throughout this fixture while the configured alphabet includes l=1.
    if kind != "density":
        labels = basis.catalogue.intermediates()["main" if kind == "tagged" else "shell_density"]["labels"]
        for row in labels:
            label = row.get("label", row)
            assert all(channel["l"] == 0 for channel in label.get(
                "block_complete_channel_keys", label.get("physical_factor_content", ()))
                if "l" in channel)


def test_invalid_mean_bounds_fail_at_resolution():
    config = preset_config("tagged", species=["Si"], cutoff_A=4.)
    config["basis"]["catalogue"]["l_mean_max_per_rank"] = [-1]*4
    with pytest.raises(ValueError, match="l_mean_max"):
        Basis.from_config(config["basis"],
            representation=YE3TRepresentation.from_config(config["representation"]), runtime=config["runtime"])


@pytest.mark.parametrize("kind", ["density", "tagged", "shell_density"])
def test_descriptive_channel_blocks_have_one_canonical_input(kind):
    config = preset_config(kind, species=["Si"], cutoff_A=4.)
    representation = YE3TRepresentation.from_config(config["representation"])
    original = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
    catalogue = config["basis"]["catalogue"]
    partitions = catalogue.pop("source_block_partitions_by_rank")
    catalogue["channel_block_partitions_by_rank"] = partitions
    renamed = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
    assert renamed._resolution == original._resolution
    catalogue["source_block_partitions_by_rank"] = partitions
    with pytest.raises(ValueError, match="alternatives"):
        Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
