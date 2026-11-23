"""Source-bound trivial powers and complete role-Specht selectors."""

from itertools import permutations

import pytest
import torch
from ye3t.couplings import slot_specht_partitions


@pytest.fixture
def application():
    import ye3t_methods as app
    import ye3t_methods.atomistic.lifted_density as lifted

    assert app.YE3TDescriptors.__module__ == "ye3t_methods.ace.descriptors"
    return app, lifted


def representation(app, form, *, subselection="equivariant", sectors=None, selector=None, metadata=None):
    config = {
        "representation_subselection": subselection,
        "slot_sectors": sectors,
        "slot_specht_partitions": selector,
        "metadata": {} if metadata is None else metadata,
    }
    if form == "mapping":
        return {"basis_family": "ye3t", "basis_mode": "filtered_A_s", **config}
    return app.YE3TRepresentation.filtered_A_s(**config)


def descriptor(app, selected, *, degree=3, power=3, mode="ye3_power", **source):
    return app.YE3TDescriptors.ye3t_basis({
        "elements": ["H"],
        "type_map": {"H": 0},
        "representation": selected,
        "dtype": "float64",
        "lifted_density": {
            "cutoff": 3.5,
            "channels": [{"n": 1, "l": 0, "m": 0, "neighbor_type": 0}],
            "filter_kind": "softmax_gaussian",
            "num_filters": degree,
            "readout_mode": mode,
            "ye3_max_power": power,
            **source,
        },
    })


def value_and_adjoint(function, density):
    density = density.detach().clone().requires_grad_(True)
    output = function(density)
    cotangent = torch.arange(1, output.numel() + 1, dtype=output.dtype).reshape_as(output)
    (adjoint,) = torch.autograd.grad(output, density, grad_outputs=cotangent)
    return output.detach(), adjoint


def assert_same_readout(actual, reference, density):
    for observed, expected in zip(value_and_adjoint(actual, density), value_and_adjoint(reference, density)):
        assert torch.isfinite(observed).all()
        torch.testing.assert_close(observed, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("form", ["object", "mapping"])
def test_symmetric_trivial_higher_powers_preserve_role_average_and_adjoint(application, form):
    app, lifted = application
    selected = representation(app, form, subselection="fully_symmetric", sectors=("trivial",))
    bound = descriptor(app, selected, ye3_slot_sectors=("trivial",),
                       pair_filter_specs={(0, 0): {"num_filters": 2, "filter_width": 0.5}})
    assert app.YE3TModel.validate(bound, "lifted_density").supported
    model = app.YE3TModel.lifted_density(bound)
    source = model.config.lifted_density
    assert source.ye3_slot_sectors == ("trivial",)
    assert source.num_filters == 3 and source.has_inhomogeneous_pair_slot_filters

    density = torch.tensor([[[.3], [.7], [1.1]], [[-.2], [.8], [.4]]], dtype=torch.float64)

    def invariants(values):
        return lifted.ye3_power_invariants(values, source.channels, max_power=3, slot_sectors=("trivial",))

    columns, _, sectors = invariants(density)
    assert [sector["power"] for sector in sectors] == [2, 3]
    assert all(sector["slot_sector"] == "trivial" for sector in sectors)
    assert torch.count_nonzero(columns[:, 0]) == torch.count_nonzero(columns[:, 1]) == 2
    weights = density.new_tensor([.75, -1.25])
    with torch.no_grad():
        model.ye3_power_weight.copy_(weights)
        model.ye3_power_bias.zero_()

    def reference(values):
        mean = values.sum(dim=1) / 3
        return torch.cat((mean.square(), mean.pow(3)), dim=1) @ weights

    for order in permutations(range(3)):
        values = density[:, order, :]
        assert_same_readout(model.ye3_power_site_energy, lambda x: invariants(x)[0] @ weights, values)
        assert_same_readout(model.ye3_power_site_energy, reference, values)

    positions = density.new_tensor([[0, 0, 0], [1.1, .2, .1]])
    padded = model.filtered_density(positions, torch.zeros(2, dtype=torch.long))
    assert padded.shape == (2, 3, 1)
    assert torch.count_nonzero(padded[:, :2]) > 0
    assert torch.count_nonzero(padded[:, 2]) == 0
    expected_average = padded[:, :2].sum(dim=1) / 3
    torch.testing.assert_close(lifted.slot_trivial_component(padded), expected_average, rtol=1e-12, atol=1e-12)
    assert_same_readout(model.ye3_power_site_energy, reference, padded)


@pytest.mark.parametrize("degree,power,selector,expected", [
    (2, 3, "nontrivial", ((1, 1),)),
    (3, 2, "nontrivial", ((2, 1), (1, 1, 1))),
    (3, 2, "standard", ((2, 1),)),
])
def test_symbolic_role_specht_matches_complete_explicit_selection(application, degree, power, selector, expected, tmp_path):
    app, lifted = application
    assert slot_specht_partitions(selector, slot_count=degree, permuted_slot_count=degree) == expected
    options = {"degree": degree, "power": power, "mode": "ye3_slot_specht_power"}
    symbolic_bound = descriptor(app, representation(app, "object", selector=selector), **options)
    explicit_bound = descriptor(app, representation(app, "mapping", selector=expected), **options)
    symbolic = app.YE3TModel.lifted_density(symbolic_bound)
    explicit = app.YE3TModel.lifted_density(explicit_bound)
    density = torch.randn((2, degree, 1), generator=torch.Generator().manual_seed(413), dtype=torch.float64)

    def features(values, model):
        source = model.config.lifted_density
        assert source.num_filters == degree
        assert tuple(map(tuple, source.ye3_slot_specht_partitions)) == expected
        return lifted.ye3_slot_specht_power_invariants(
            values, source.channels, max_power=source.ye3_max_power,
            slot_specht_partitions=source.ye3_slot_specht_partitions,
        )

    columns, _, sectors = features(density, symbolic)
    assert columns.numel() > 0
    assert any(sector["power"] == power for sector in sectors)
    assert all(sum(sector["slot_specht_partition"]) == degree for sector in sectors)
    assert features(density, explicit)[2] == sectors
    policy = symbolic_bound.metadata["A_s_role_coordinate_policy"]
    assert policy["passed"] is True
    assert policy["validation_deferred"] is False
    assert policy["validation_scope"] == "source_role_partitions"
    assert policy["role_count"] == degree
    assert tuple(map(tuple, policy["slot_specht_partitions"])) == expected
    weights = torch.arange(1, columns.shape[1] + 1, dtype=density.dtype)
    with torch.no_grad():
        for model in (symbolic, explicit):
            model.ye3_slot_specht_power_weight.copy_(weights)
            model.ye3_slot_specht_power_bias.zero_()

    for order in permutations(range(degree)):
        values = density[:, order, :]
        torch.testing.assert_close(features(values, symbolic)[0], columns, atol=1e-12, rtol=1e-12)
        assert_same_readout(symbolic.ye3_slot_specht_power_site_energy,
                            explicit.ye3_slot_specht_power_site_energy, values)
        assert_same_readout(symbolic.ye3_slot_specht_power_site_energy,
                            lambda x: features(x, explicit)[0] @ weights, values)
        assert_same_readout(lambda x: symbolic.ye3_slot_specht_power_site_energy(x[:, order, :]),
                            symbolic.ye3_slot_specht_power_site_energy, density)

    path = lifted.save_hybrid_ace_lifted_density_ase_bundle(
        tmp_path / "role_specht.pt", symbolic, type_map={"H": 0},
    )
    loaded, types = lifted.load_hybrid_ace_lifted_density_ase_bundle(path)
    assert types == {"H": 0}
    assert loaded.config.lifted_density.readout_mode == "ye3_slot_specht_power"
    assert loaded.config.lifted_density.ye3_max_power == power
    assert features(density, loaded)[2] == sectors
    assert_same_readout(loaded.ye3_slot_specht_power_site_energy,
                        symbolic.ye3_slot_specht_power_site_energy, density)


@pytest.mark.parametrize("form", ["object", "mapping"])
@pytest.mark.parametrize("settings", [
    {"ye3_slot_sectors": ("trivial", "standard")},
    {"ye3_slot_sectors": ("standard",)},
    {"ye3_slot_sectors": ("trivial",), "ye3_slot_specht_partitions": ((2, 1),)},
])
def test_trivial_representation_rejects_incompatible_effective_source(application, form, settings):
    app, _ = application
    selected = representation(app, form, subselection="fully_symmetric", sectors=("trivial",))
    with pytest.raises(ValueError, match=r"(?i)trivial|sector|specht"):
        descriptor(app, selected, **settings)


@pytest.mark.parametrize("form", ["object", "mapping"])
def test_missing_role_degree_remains_deferred_until_source_binding(application, form):
    app, _ = application
    selected = representation(app, form, selector="nontrivial")
    if form == "mapping":
        selected = app.YE3TRepresentation.from_config(selected, default_family="ye3t")
    report = selected.metadata["A_s_role_coordinate_policy"]
    assert report["passed"] is True
    assert report["validation_deferred"] is True
    assert report["validation_scope"] == "policy_only_until_source_binding"
    assert report.get("role_count") is None
    assert selected.metadata["slot_specht_partitions"] == "nontrivial"

    bound = descriptor(app, selected, degree=2, mode="ye3_slot_specht_power")
    bound_report = bound.metadata["A_s_role_coordinate_policy"]
    assert bound_report["validation_deferred"] is False
    assert bound_report["validation_scope"] == "source_role_partitions"
    assert bound_report["role_count"] == 2
    assert tuple(map(tuple, bound_report["slot_specht_partitions"])) == ((1, 1),)


@pytest.mark.parametrize("selector,metadata,source,error", [
    (((1, 1),), {}, {}, r"(?i)partition|size|degree"),
    ("nontrivial", {"slot_count": 2}, {}, r"(?i)count|degree|filter"),
    ("nontrivial", {"role_coordinate_policy": "discarded"}, {}, r"(?i)role"),
    ("nontrivial", {"identical_role_filters": True}, {}, r"(?i)role"),
    ("nontrivial", {"ordinary_ace_symmetric_density": True}, {}, r"(?i)role|forced|ordinary"),
    ("nontrivial", {}, {"pair_filter_specs": {(0, 0): {"num_filters": 2, "filter_width": .5}}},
     r"(?i)inhomogeneous|homogeneous|role"),
])
def test_source_binding_rejects_invalid_role_policy(application, selector, metadata, source, error):
    app, _ = application
    with pytest.raises(ValueError, match=error):
        selected = representation(app, "object", selector=selector, metadata=metadata)
        descriptor(app, selected, mode="ye3_slot_specht_power", **source)


@pytest.mark.parametrize("degree,sectors,partitions", [
    (1, ("trivial",), ((1,),)),
    (2, ("standard",), ((1, 1),)),
    (3, ("trivial", "standard"), ((3,), (2, 1))),
])
def test_bound_power_policy_reports_effective_role_sectors(application, degree, sectors, partitions):
    app, _ = application
    selected = representation(app, "object", subselection=None, sectors=sectors)
    bound = descriptor(app, selected, degree=degree, ye3_slot_sectors=sectors)
    report = bound.metadata["A_s_role_coordinate_policy"]
    assert report["passed"] and not report["validation_deferred"]
    assert report["role_count"] == degree
    assert report["slot_specht_partitions"] == partitions
    assert report["nontrivial_sector_requested"] == any(len(partition) > 1 for partition in partitions)


@pytest.mark.parametrize("form", ["object", "mapping"])
@pytest.mark.parametrize("field", ["permuted_role_count", "permuted_slot_count"])
def test_standard_ye3_power_rejects_partial_role_action_at_binding(application, form, field):
    app, _ = application
    selected = representation(
        app, form, sectors=("standard",), metadata={"slot_count": 3, field: 2},
    )
    with pytest.raises(ValueError, match=r"(?i)role|permuted|action"):
        descriptor(app, selected, degree=3, mode="ye3_power", ye3_slot_sectors=("standard",))


@pytest.mark.parametrize("form", ["object", "mapping"])
@pytest.mark.parametrize("metadata", [
    {"role_coordinate_policy": "collapsed"},
    {"identical_role_filters": True},
    {"role_coordinate_policy": "discarded"},
], ids=["collapsed", "identical", "discarded"])
def test_standard_ye3_power_rejects_invalid_role_coordinate(application, form, metadata):
    app, _ = application
    with pytest.raises(ValueError, match=r"(?i)role|permuted|action"):
        selected = representation(app, form, sectors=("standard",), metadata={"slot_count": 3, **metadata})
        descriptor(app, selected, degree=3, mode="ye3_power", ye3_slot_sectors=("standard",))
