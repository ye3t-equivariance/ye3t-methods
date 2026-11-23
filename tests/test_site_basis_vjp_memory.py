"""Keep batched site-source VJPs bounded without changing the adjoint."""

from math import prod

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ye3t_methods.atomistic.equivariant_calc.labeling import SingleChannelLabel
from ye3t_methods.atomistic.equivariant_calc.site_basis_v2 import SiteBasisConfig, SiteBasisV2


MAX_BROADCAST_BYTES = 64 * 1024 ** 2


class _EdgeBroadcastGuard(TorchDispatchMode):
    def __init__(self, batch, edges, channels):
        self.full_shape = (batch, edges, channels, 3)
        self.full_products = 0

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if function == torch.ops.aten.mul.Tensor:
            left, right = args[:2]
            if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor) and left.ndim == right.ndim == 4:
                shape = torch.broadcast_shapes(left.shape, right.shape)
                if shape == self.full_shape:
                    self.full_products += 1
                    size = prod(shape) * max(left.element_size(), right.element_size())
                    if size > MAX_BROADCAST_BYTES:
                        raise AssertionError(f"Oversized batched edge derivative broadcast: {size:,} bytes")
        return function(*args, **(kwargs or {}))


def _record(spherical, normalization, *, atoms, radial, empty=False, differentiable=False):
    basis = SiteBasisV2(SiteBasisConfig(
        rc=[3.5], lmbda=[0.25], nradmax=radial, lmax=1, possible_types=(0,),
        atomic_base_normalization=normalization, factor_normalization="none",
        spherical_backend=spherical, dtype=torch.float64, complex_dtype=torch.complex128,
    ))
    channels = tuple(
        SingleChannelLabel(mu0=0, mu=0, kappa0=0, kappa=0, n=n, l=l, m=m)
        for n in range(1, radial + 1)
        for l, m in ((0, 0), (1, -1), (1, 0), (1, 1))
    )
    generator = torch.Generator().manual_seed(1701)
    positions = torch.rand((atoms, 3), generator=generator, dtype=torch.float64)
    positions.requires_grad_(differentiable)
    neighbors = torch.ones((atoms, atoms), dtype=torch.bool).fill_diagonal_(False)
    edge_index = neighbors.nonzero().T.contiguous()
    if empty:
        edge_index = edge_index[:, :0]
    displacement = positions[edge_index[1]] - positions[edge_index[0]]
    atom_types = torch.zeros(atoms, dtype=torch.long)
    _, values, record = basis.compute_channels_with_vjp_record(
        displacement, edge_index, atom_types, channels,
    )
    return basis, positions, values, record


def _adjoints(batch, values):
    generator = torch.Generator().manual_seed(991)
    return torch.randn((batch, *values.shape), generator=generator, dtype=torch.complex128)


@pytest.mark.parametrize("spherical", ["real", "complex"])
@pytest.mark.parametrize("normalization", ["none", "soft_neighbor"])
def test_large_batched_site_position_vjp_matches_unbatched_without_full_edge_broadcast(spherical, normalization):
    basis, _, values, record = _record(spherical, normalization, atoms=33, radial=8)
    adjoints = _adjoints(48, values)
    guard = _EdgeBroadcastGuard(adjoints.shape[0], record.edge_dx.shape[0], values.shape[1])
    assert prod(guard.full_shape) * adjoints.element_size() > MAX_BROADCAST_BYTES
    with guard:
        actual = basis.position_vjp_from_record_batched(record, adjoints)
    assert guard.full_products == 0
    expected = torch.stack([basis.position_vjp_from_record(record, adjoint) for adjoint in adjoints])
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("empty", [False, True])
def test_small_and_empty_batched_site_position_vjp_preserve_existing_route(empty):
    basis, _, values, record = _record("complex", "soft_neighbor", atoms=3, radial=1, empty=empty)
    adjoints = _adjoints(3, values)
    guard = _EdgeBroadcastGuard(adjoints.shape[0], record.edge_dx.shape[0], values.shape[1])
    with guard:
        actual = basis.position_vjp_from_record_batched(record, adjoints)
    if empty:
        assert torch.count_nonzero(actual) == 0
    else:
        assert guard.full_products == 1
    expected = torch.stack([basis.position_vjp_from_record(record, adjoint) for adjoint in adjoints])
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)


def test_large_batched_site_position_vjp_retains_force_loss_autograd():
    basis, positions, values, record = _record("complex", "soft_neighbor", atoms=33, radial=8, differentiable=True)
    adjoints = _adjoints(48, values).requires_grad_()
    assert record.edge_dx.requires_grad
    guard = _EdgeBroadcastGuard(adjoints.shape[0], record.edge_dx.shape[0], values.shape[1])
    with guard:
        actual = basis.position_vjp_from_record_batched(record, adjoints)
    assert guard.full_products == 0
    # One row exercises the large-batch path while keeping the unbatched
    # reference graph and the upstream force-loss derivative small.
    expected = basis.position_vjp_from_record(record, adjoints[7])
    torch.testing.assert_close(actual[7], expected, atol=1e-11, rtol=1e-11)
    actual_grad = torch.autograd.grad(actual[7].square().mean(), (positions, adjoints), retain_graph=True)
    expected_grad = torch.autograd.grad(expected.square().mean(), (positions, adjoints))
    for observed, reference in zip(actual_grad, expected_grad):
        assert torch.isfinite(observed).all()
        torch.testing.assert_close(observed, reference, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("spherical", ["real", "complex"])
@pytest.mark.parametrize("normalization", ["none", "soft_neighbor"])
def test_large_batched_site_strain_vjp_matches_unbatched_without_full_edge_broadcast(spherical, normalization):
    basis, _, values, record = _record(spherical, normalization, atoms=33, radial=8)
    adjoints = _adjoints(48, values)
    guard = _EdgeBroadcastGuard(adjoints.shape[0], record.edge_dx.shape[0], values.shape[1])
    assert prod(guard.full_shape) * adjoints.element_size() > MAX_BROADCAST_BYTES
    with guard:
        actual = basis.strain_vjp_from_record_batched(record, adjoints)
    assert guard.full_products == 0
    expected = torch.stack([basis.strain_vjp_from_record(record, adjoint) for adjoint in adjoints])
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("spherical", ["real", "complex"])
@pytest.mark.parametrize("normalization", ["none", "soft_neighbor"])
def test_large_batched_site_position_vjp_matches_cartesian_autograd(spherical, normalization):
    basis, positions, values, record = _record(spherical, normalization, atoms=33, radial=8, differentiable=True)
    adjoints = _adjoints(48, values)
    guard = _EdgeBroadcastGuard(adjoints.shape[0], record.edge_dx.shape[0], values.shape[1])
    with guard:
        actual = basis.position_vjp_from_record_batched(record, adjoints)
    assert guard.full_products == 0
    for index in (0, 7, len(adjoints) - 1):
        loss = (adjoints[index] * values).sum().real
        (expected,) = torch.autograd.grad(loss, positions, retain_graph=index + 1 < len(adjoints))
        assert torch.isfinite(actual[index]).all()
        torch.testing.assert_close(actual[index], expected, atol=1e-11, rtol=1e-11)


def test_large_batched_site_position_vjp_force_loss_hvp_matches_unbatched():
    basis, positions, values, record = _record("complex", "soft_neighbor", atoms=33, radial=8, differentiable=True)
    adjoints = _adjoints(48, values).requires_grad_()
    assert record.edge_dx.requires_grad
    guard = _EdgeBroadcastGuard(adjoints.shape[0], record.edge_dx.shape[0], values.shape[1])
    with guard:
        actual = basis.position_vjp_from_record_batched(record, adjoints)[7]
    assert guard.full_products == 0
    expected = basis.position_vjp_from_record(record, adjoints[7])
    direction_x = torch.linspace(-0.2, 0.3, positions.numel(), dtype=positions.dtype).reshape_as(positions)
    direction_q = torch.zeros_like(adjoints)
    direction_q[7] = 0.1 + 0.2j

    def hvp(forces, *, retain_graph):
        grad_x, grad_q = torch.autograd.grad(forces.square().mean(), (positions, adjoints), create_graph=True)
        directional_grad = (grad_x * direction_x).sum() + (grad_q * direction_q.conj()).sum().real
        return torch.autograd.grad(directional_grad, (positions, adjoints), retain_graph=retain_graph)

    for observed, reference in zip(hvp(actual, retain_graph=True), hvp(expected, retain_graph=False)):
        assert torch.isfinite(observed).all()
        assert torch.count_nonzero(reference) > 0
        torch.testing.assert_close(observed, reference, atol=1e-11, rtol=1e-11)
