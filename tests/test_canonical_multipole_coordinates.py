"""Canonical nonscalar settings and ordered descriptor evaluation."""

from math import sqrt

import pytest
import torch

from ye3t_methods.atomistic.cache import DescriptorBuildCache, settings_cache_key
from ye3t_methods.atomistic.equivariant_calc.ace_eval_v2 import ACECovariantEvaluator
from ye3t_methods.atomistic.equivariant_calc.descriptor_sets import DescriptorGenerationSettings, compile_descriptor_artifacts
from ye3t_methods.atomistic.equivariant_calc.labeling import SingleChannelLabel
from ye3t_methods.atomistic.equivariant_calc.site_basis_v2 import SiteBasisConfig


def _settings():
    return {
        "ranks": [2], "basis_type": "no_charge", "elems": ["Cu", "Ni"],
        "nmax": [1], "lmax": [1], "lmin": [1], "L_R": 2,
    }


def test_nonscalar_coordinate_conventions_separate_settings_and_cache_keys():
    absent = DescriptorGenerationSettings.from_dict(_settings())
    assert absent.coordinate_convention == "legacy_independent"
    explicit = DescriptorGenerationSettings.from_dict({**_settings(), "coordinate_convention": "legacy_independent"})
    assert DescriptorGenerationSettings.from_dict(absent.as_dict()) == absent == explicit
    canonical = DescriptorGenerationSettings.from_dict({
        **_settings(), "coordinate_convention": "canonical_normalized_blocks_v1",
    })
    assert DescriptorGenerationSettings.from_dict(canonical.as_dict()) == canonical
    assert settings_cache_key(absent) == settings_cache_key(explicit)
    assert settings_cache_key(absent) != settings_cache_key(canonical)
    with pytest.raises(ValueError, match="coordinate_convention"):
        DescriptorGenerationSettings.from_dict({**_settings(), "coordinate_convention": "future"})


def test_canonical_ordered_rows_ignore_legacy_symmetric_reconstruction(monkeypatch):
    settings = DescriptorGenerationSettings.from_dict({
        **_settings(), "coordinate_convention": "canonical_normalized_blocks_v1",
    })
    labels, library, collection = compile_descriptor_artifacts(
        settings, max_variants_per_label=None, use_descriptor_cache=False)
    assert labels
    assert set(collection.specs_by_M) == set(range(-2, 3))
    assert library.metadata["ace_coordinate"]["term_semantics"] == "ordered_magnetic_factors"
    specs = collection.specs_by_M[0]
    assert all(spec.key.endswith("|coordinate_convention=canonical_normalized_blocks_v1") for spec in specs)
    mixed = next(index for index, spec in enumerate(specs)
                 if len({factor.mu for factor in spec.channels}) > 1)

    cfg = SiteBasisConfig(rc=[4.0] * 4, lmbda=[0.25] * 4, nradmax=1, lmax=1,
                          possible_types=(0, 1), source_backend="torch", spherical_backend="complex")
    edge_index = torch.tensor([[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]])
    types = torch.tensor([0, 1, 0])
    displacements = [[.4, .7, .3], [1.1, .2, .8], [-.4, -.7, -.3],
                     [.7, -.5, .5], [-1.1, -.2, -.8], [-.7, .5, -.5]]

    def evaluate():
        evaluator = ACECovariantEvaluator(cfg)
        edges = torch.tensor(displacements, dtype=torch.float64, requires_grad=True)
        values = evaluator(x_ij=edges, edge_index=edge_index, atom_types=types,
                           descriptors=specs, real_if_scalar=False)
        gradient, = torch.autograd.grad(values.abs().square().sum(), edges)
        return values, gradient

    expected_values, expected_gradient = evaluate()
    # Independent rank-two Condon–Shortley contraction of two distinct density channels.
    factors = tuple(
        SingleChannelLabel(mu0=proto.mu0, mu=proto.mu, kappa0=0, kappa=0, n=1, l=1, m=m)
        for proto in specs[mixed].channels for m in (-1, 0, 1)
    )
    source = ACECovariantEvaluator(cfg).site_basis
    bound, moments = source.compute_channels(
        torch.tensor(displacements, dtype=torch.float64), edge_index, types, factors)
    moments = {label: moments[:, index] for index, label in enumerate(bound)}
    left_minus, left_zero, left_plus, right_minus, right_zero, right_plus = (
        moments[label] for label in factors
    )
    direct = ((left_minus * right_plus + left_plus * right_minus) / sqrt(6.0)
              + sqrt(2.0 / 3.0) * left_zero * right_zero)
    torch.testing.assert_close(expected_values[:, mixed], direct, atol=1.0e-12, rtol=1.0e-12)
    assert direct.abs().max().item() > 0
    assert torch.isfinite(expected_values).all()
    assert torch.isfinite(expected_gradient).all()
    assert expected_values.abs().max().item() > 0
    assert expected_gradient.abs().max().item() > 0
    monkeypatch.setenv("YE3T_ACE_ENABLE_GENERIC_ANGULAR_DIRECT_SYMMETRIC_POWER", "1")

    def forbidden(*args, **kwargs):
        pytest.fail("Canonical ordered coordinates reached legacy symmetric reconstruction.")

    monkeypatch.setattr(ACECovariantEvaluator, "_build_direct_symmetric_power_descriptor_plan", forbidden)
    monkeypatch.setattr(ACECovariantEvaluator, "_build_factorized_descriptor_plan", forbidden)
    values, gradient = evaluate()
    torch.testing.assert_close(values, expected_values, atol=0, rtol=0)
    torch.testing.assert_close(gradient, expected_gradient, atol=0, rtol=0)

    _, _, legacy = compile_descriptor_artifacts(
        DescriptorGenerationSettings.from_dict(_settings()), use_descriptor_cache=False)
    with pytest.raises(ValueError, match=(
            "Incompatible ACE coordinate conventions.*canonical_normalized_blocks_v1"
            ".*legacy_independent.*Evaluate the batches separately")):
        ACECovariantEvaluator(cfg)(
            x_ij=torch.tensor(displacements, dtype=torch.float64),
            edge_index=edge_index, atom_types=types, descriptors=(specs[0], legacy.specs_by_M[0][0]),
            real_if_scalar=False,
        )


def test_canonical_construction_backend_reuses_stored_producer(tmp_path, monkeypatch):
    from ye3t_methods.atomistic.equivariant_calc import descriptor_sets

    settings = DescriptorGenerationSettings.from_dict({
        **_settings(), "coordinate_convention": "canonical_normalized_blocks_v1",
    })
    monkeypatch.setenv("YE3T_CACHE_DIR", str(tmp_path / "compiler"))
    seen = []
    compile_coordinate = descriptor_sets.compile_ace_coordinate

    def record(label, **kwargs):
        seen.append(kwargs["constructor_backend"])
        return compile_coordinate(label, **kwargs)

    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", record)
    cold = DescriptorBuildCache(cache_dir=tmp_path / "application", cache_mode="auto")
    labels, library, collection = compile_descriptor_artifacts(
        settings, descriptor_cache=cold, construction_backend="python")
    assert seen == ["python"] * len(labels)
    metadata = library.metadata["ace_coordinate"]
    assert all(row["certificate"]["block_producers"] for row in metadata["coordinate_records"])

    def forbidden(*args, **kwargs):
        pytest.fail("Warm coordinate replay reconstructed a compatible artifact.")

    monkeypatch.setattr(descriptor_sets, "compile_ace_coordinate", forbidden)
    reopened = DescriptorBuildCache(cache_dir=tmp_path / "application", cache_mode="read_only")
    cached_labels, cached_library, cached_collection = compile_descriptor_artifacts(
        settings, descriptor_cache=reopened, construction_backend="cpp")
    assert cached_labels == labels
    assert cached_library.metadata["ace_coordinate"] == metadata
    assert cached_collection.specs_by_M == collection.specs_by_M
    assert reopened.get_stats()["artifact_disk_hits"] == 1
    with pytest.raises(ValueError, match="auto, cpp, or python"):
        compile_descriptor_artifacts(settings, descriptor_cache=reopened, construction_backend="unknown")
