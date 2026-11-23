"""Commuting bound roots cancel coefficient phases before numerical traversal."""

from types import SimpleNamespace

import torch

from ye3t_methods.atomistic.equivariant_calc.product_dag import (
    product_dag_from_compiled_cached, evaluate_product_dag, evaluate_product_dag_linear_form)


def _compiled():
    return SimpleNamespace(channels=(0, 1, 2),
        channel_rows_cpu=(torch.tensor([[0, 1], [1, 0], [0, 0]]),
                          torch.tensor([[1, 2], [2, 1], [0, 2]])),
        coeffs_cpu=(torch.tensor([1j, -1j, 2.], dtype=torch.complex128),
                    torch.tensor([3j, -3j, 1.5], dtype=torch.complex128)))


def test_complex_phases_cancel_only_for_identical_complete_bound_products():
    compiled = _compiled()
    dag = product_dag_from_compiled_cached(compiled, descriptor_count=2)
    assert len(dag.output_terms) == 2
    assert all(term.coeff.imag == 0 for term in dag.output_terms)
    roots = torch.tensor([[.2, .7, -.1], [.5, -.3, .8]], dtype=torch.float64, requires_grad=True)
    expected = torch.stack((2*roots[:, 0].square(), 1.5*roots[:, 0]*roots[:, 2]), dim=1)
    result = evaluate_product_dag(roots, dag)
    torch.testing.assert_close(result.descriptor_values, expected, rtol=1e-15, atol=1e-15)
    weights = torch.tensor([[.7, -1.2]], dtype=torch.float64).expand(2, -1)
    linear, adjoint = evaluate_product_dag_linear_form(roots, dag, weights)
    gradient, = torch.autograd.grad((expected*weights).sum(), roots)
    torch.testing.assert_close(linear, (expected*weights).sum(1), rtol=1e-15, atol=1e-15)
    torch.testing.assert_close(adjoint, gradient, rtol=1e-15, atol=1e-15)
    assert torch.count_nonzero(adjoint[:, 1]) == 0


def test_new_wiring_replaces_legacy_cached_graph_once():
    compiled = _compiled()
    compiled._product_dag_cache = {2: object()}
    first = product_dag_from_compiled_cached(compiled, descriptor_count=2)
    assert 2 not in compiled._product_dag_cache
    assert product_dag_from_compiled_cached(compiled, descriptor_count=2) is first


def test_distinct_bound_roots_do_not_cancel_by_channel_name():
    compiled = _compiled()
    compiled.channel_rows_cpu = (torch.tensor([[0, 1], [0, 2]]),)
    compiled.coeffs_cpu = (torch.tensor([1j, -1j], dtype=torch.complex128),)
    dag = product_dag_from_compiled_cached(compiled, descriptor_count=1)
    assert len(dag.output_terms) == 2
    assert {term.coeff for term in dag.output_terms} == {1j, -1j}
