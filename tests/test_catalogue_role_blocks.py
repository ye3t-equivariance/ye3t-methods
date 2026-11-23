"""Retained role filters reach shared planning and source materialization."""

from copy import deepcopy
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
from ase import Atoms

from ye3t import YE3TRepresentation
from ye3t_methods.config import preset_config
from ye3t_methods.linear import Basis


def _config(kind):
    config = preset_config(kind, species=["Si"], cutoff_A=4.)
    ranks = range(1, 5)
    config["basis"]["catalogue"].update(
        nmax_per_rank={rank: 1 for rank in ranks},
        source_block_partitions_by_rank={rank: [[rank]] for rank in ranks})
    config["representation"]["uncoupled_factor_inputs"]["l_max_per_rank"] = {rank: 0 for rank in ranks}
    config["runtime"].update(evaluator="torch", cache={"mode": "off"}, construction={"backend": "python"})
    return config


@pytest.mark.parametrize("background", [False, True])
def test_shell_role_blocks_count_labels_and_built_values_agree(monkeypatch, background):
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    config = _config("shell_density")
    radial = config["basis"]["single_factors"]["radial"]
    radial["include_background"] = background
    radial["shells"] = {"kind": "gaussian", "centers": [.3, .7], "width": .2}
    patterns = {1: [[1]], 2: [[1, 1]], 3: [[2, 1]], 4: [[2, 1]] if background else [[2, 2]]}
    config["basis"]["catalogue"]["role_block_partitions_by_rank"] = patterns
    basis = Basis.from_config(config["basis"], representation=YE3TRepresentation.from_config(
        config["representation"]), runtime=config["runtime"])
    preview = basis.catalogue.counts()
    screen = preview.get("screening", preview)
    assert screen["status"] == "exact" and screen["count"] > 0
    labels = tuple(basis.catalogue.plan().iter_labels(kind="independent_physical"))
    assert screen["count"] == len(labels) == len(basis.labels)
    values = basis.create(Atoms("Si4", positions=[[0, 0, 0], [.7, .1, 0], [0, .8, .2], [.1, 0, .9]]))
    assert values.shape == (4, len(labels)) and np.isfinite(values).all()
    request = basis._resolution.to_dict()["request"]
    assert request["catalogue"]["source_family_plan"].get("include_background", False) is background
    weights = request["catalogue"]["shell_occupancies_by_rank"]["4"]
    assert weights == ([[1, 2, 1], [2, 1, 1]] if background else [[2, 2]])


def test_tagged_role_selection_is_not_ignored_by_the_materializer(monkeypatch, tmp_path):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("YE3T_CACHE_MODE", "off")
    config = _config("tagged")
    config["basis"]["tensor_product"]["tag_counts_per_rank"] = {1: [1], 2: [1], 3: [2], 4: [2]}
    config["basis"]["catalogue"]["role_block_partitions_by_rank"] = {
        1: [[1]], 2: [[2]], 3: [[1, 1]], 4: [[2, 1]]}
    basis = Basis.from_config(config["basis"], representation=YE3TRepresentation.from_config(
        config["representation"]), runtime=config["runtime"])
    request = basis.cauchy_compiler_request()
    assert tuple(map(tuple, request["catalogue"]["role_block_partitions_by_rank"]["4"])) == ((2, 1),)
    screen = basis.catalogue.counts()["screening"]
    assert screen["count"] is None
    plan = basis.catalogue.plan()
    plan.resolve_physical_image()
    planned = tuple(plan.iter_labels(kind="independent_physical"))
    assert planned and plan.preflight_counts()["count"] == len(planned)
    assert len(basis.labels) == len(planned)
    values = basis.create(Atoms("Si4", positions=[[0, 0, 0], [.7, .1, 0], [0, .8, .2], [.1, 0, .9]]))
    assert values.shape == (4, len(planned)) and np.isfinite(values).all()


@pytest.mark.parametrize(("background", "columns"), [(True, 82), (False, 53)])
def test_public_gaussian_shell_role_catalogue(tmp_path, monkeypatch, background, columns):
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path))
    path = Path(__file__).resolve().parents[1] / "examples/quickstart/gaussian_shell_role_catalogue.py"
    example = run_path(str(path))
    config = deepcopy(example["cfg_ye3t"])
    config["basis"]["single_factors"]["radial"]["include_background"] = background
    config["basis"]["catalogue"]["role_block_partitions_by_rank"][4] = [[2, 1]] if background else [[2, 2]]
    basis, labels, values = example["run_gaussian_shell_role_catalogue"](config)
    assert type(basis).__module__ == "ye3t_methods.linear"
    assert set(config) == {"metadata", "basis", "representation", "runtime", "model", "targets", "validation"}
    assert {label["rank"] for label in labels} == {1, 2, 3, 4}
    assert tuple(label["coordinate_id"] for label in labels) == tuple(label.identity for label in basis.labels)
    assert values.shape == (8, columns)
