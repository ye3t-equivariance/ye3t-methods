"""Keep the public pooled quickstarts on their coefficient-free inventory."""

import ast
from pathlib import Path

import pytest

from ye3t import YE3TRepresentation, couplings
from ye3t_methods import Basis


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "quickstart"
COUNTS = {1: 4, 2: 43, 3: 60, 4: 249, 5: 10, 6: 14, 7: 15, 8: 19}


@pytest.mark.parametrize("name", ["tagged_descriptors.py", "tagged_fit.py"])
def test_pooled_quickstart_precounts_without_coefficient_preparation(name, monkeypatch):
    from ye3t.couplings import retained_cauchy_paths, source_image_gram, tagged_cauchy_general

    tree = ast.parse((EXAMPLES / name).read_text())
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "cfg_ye3t"
                              for target in node.targets))
    config = {key.value: ast.literal_eval(value)
              for key, value in zip(assignment.value.keys, assignment.value.values)
              if key.value in {"basis", "representation", "runtime", "model"}}

    def forbidden(*args, **kwargs):
        raise AssertionError("Quickstart pre-count must not construct coupling/source coefficients")

    monkeypatch.setattr(couplings, "compile", forbidden)
    monkeypatch.setattr(retained_cauchy_paths, "compile_retained_cauchy_paths", forbidden)
    monkeypatch.setattr(source_image_gram._ExactSourceImageGram, "__init__", forbidden)
    monkeypatch.setattr(tagged_cauchy_general, "_general_source_image_inventory", forbidden)
    representation = YE3TRepresentation.from_config(config["representation"])
    basis = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
    report = basis.catalogue.plan().preflight_counts()
    assert report["status"] == "exact"
    assert report["count"] == sum(COUNTS.values()) == 414
    assert report["coefficient_materialization_performed"] is False
    assert report["source_image_resolution_performed"] is False
    assert report["label_allocations"] == 0
    assert report["by_component"]["main"]["groups"][0]["count_by_rank"] == COUNTS
    source = config["basis"]["tensor_product"]
    assert source["tag_realization"] == "pooled_distinct"
    assert source["background_policy"] == "inclusive"
    assert source["tag_counts_per_rank"] == {1: [0], **{rank: [0, 2] for rank in range(2, 9)}}
    if name == "tagged_fit.py":
        assert config["model"]["fit"]["objective"] == "physical_mse"
        assert config["model"]["fit"]["coefficient_penalty"] == "training_normalized"
        assert config["model"]["reference_energy"]["fit_E0"] is True
