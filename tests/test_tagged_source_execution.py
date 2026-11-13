"""Compiler-owned source policies preserve values and both derivative orders."""

import pytest
import torch

from ye3t.couplings import compile, tagged_cauchy_carriers_request, tagged_cauchy_carrier_schedule
from ye3t_methods.atomistic.tagged_cauchy_carriers import _TaggedCauchyPolynomialSchedule


@pytest.fixture(scope="module", params=[2, 3, 4])
def schedule(request):
    channel = {"neighbor_species": "Ni", "radial_channel": 0, "l": 1,
               "source_family_id": "orthogonal_shifted_jacobi_origin_regular_v1"}
    return tagged_cauchy_carrier_schedule([compile(tagged_cauchy_carriers_request(
        [channel], [request.param], tag_count=2, target_Ls=[0, 1, 2, 3]))])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_automatic_source_values_and_force_loss_derivatives(schedule, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    reference = _TaggedCauchyPolynomialSchedule(schedule, backend="reference")
    automatic = _TaggedCauchyPolynomialSchedule(schedule, backend="native", execution="auto").to(device)
    assert reference.factor_schedule is None
    assert not any(name.startswith("factor_") for name, _ in reference.named_buffers())
    assert automatic.factor_schedule is not None
    assert set(reference.state_dict()) == set(automatic.state_dict())
    automatic.load_state_dict(reference.state_dict(), strict=True)
    sample = torch.tensor([[0., .3, -.2], [.7, 0., .5], [-.1, .4, .2], [.2, -.5, 0.]], dtype=torch.float64)
    roots = torch.tensor([0, 0, 0, 1])
    support = {"centers": torch.zeros(4, dtype=torch.long),
               "tag_edges": torch.tensor([[0, 1], [1, 0], [0, 2], [2, 0]])}
    results = []
    for model, target in ((reference, "cpu"), (automatic, device)):
        edge = sample.to(target).detach().requires_grad_(True)
        density = edge.new_zeros((2, 3)).index_add(0, roots.to(target), edge)
        value = model(edge, density, {key: tensor.to(target) for key, tensor in support.items()})
        weights = torch.linspace(.2, .8, value.shape[1], dtype=value.dtype, device=target)
        loss = (value * weights).sum() + .1 * value.square().sum()
        first = torch.autograd.grad(loss, edge, create_graph=True)[0]
        direction = torch.linspace(-.3, .7, edge.numel(), dtype=edge.dtype, device=target).reshape_as(edge)
        second = torch.autograd.grad((first * direction).sum(), edge)[0]
        results.append(tuple(tensor.detach().cpu() for tensor in (value, first, second)))
    for expected, actual in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-11)
    expected_dispatch = ("native_density_and_triton_indexed_segmented_pair" if device == "cuda"
                         else "native_joint_polynomial")
    assert automatic.last_execution == expected_dispatch
    automatic.cpu()
    actual = automatic(sample, sample.new_zeros((2, 3)).index_add(0, roots, sample), support)
    torch.testing.assert_close(actual, results[0][0], rtol=2e-10, atol=2e-11)
    assert automatic.last_execution == "native_joint_polynomial"
