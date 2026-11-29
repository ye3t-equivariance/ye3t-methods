"""Product-rule reverse bookkeeping supports force-loss differentiation."""
import pytest
import torch

from ye3t_methods.atomistic.equivariant_calc.product_dag import (
    ProductDAG, ProductDAGNode, ProductDAGOutputTerm, evaluate_product_dag,
    evaluate_product_dag_linear_form, reverse_product_dag_adjoint_reference,
)


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("reverse", ["linear", "seeded"])
def test_rank_four_shared_repeated_and_zero_products_have_differentiable_reverse(complex_values, reverse):
    dtype = torch.complex128 if complex_values else torch.float64
    coefficients = (.7+.2j, -.4+.1j, .13-.07j) if complex_values else (.7, -.4, .13)
    dag = ProductDAG(n_roots=3, nodes=(ProductDAGNode(0, 1), ProductDAGNode(3, 0),
        ProductDAGNode(4, 2), ProductDAGNode(1, 1), ProductDAGNode(6, 6)),
        output_terms=(ProductDAGOutputTerm(0, 5, coefficients[0]),
                      ProductDAGOutputTerm(1, 7, coefficients[1]),
                      ProductDAGOutputTerm(0, 7, coefficients[2])), descriptor_count=2)
    x = torch.tensor([[0., .4, -.7], [.3, 0., -.6], [.8, -.2, .5]], dtype=dtype)
    if complex_values:
        x = x + 1j*torch.tensor([[0., .1, -.2], [.2, 0., .3], [-.1, .4, -.3]], dtype=dtype)
    x.requires_grad_(True)
    weights = torch.tensor([[.2, -.3], [.4, .8], [-.1, .6]], dtype=dtype, requires_grad=True)
    def direct(values):
        repeated = values[:, 1]**4
        mixed = values[:, 0]**2*values[:, 1]*values[:, 2]
        return torch.stack((coefficients[0]*mixed+coefficients[2]*repeated,
                            coefficients[1]*repeated), dim=1)
    expected = direct(x)
    expected_gradient, = torch.autograd.grad((expected*weights).sum().real, x,
                                            create_graph=True, retain_graph=True)
    values = evaluate_product_dag(x, dag)
    if reverse == "linear":
        linear, actual_gradient = evaluate_product_dag_linear_form(x, dag, weights)
        torch.testing.assert_close(linear, (expected*weights).sum(1), atol=1e-13, rtol=1e-13)
    else:
        actual_gradient = reverse_product_dag_adjoint_reference(weights, values, dag)
    torch.testing.assert_close(values.descriptor_values, expected, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(actual_gradient.conj(), expected_gradient, atol=1e-13, rtol=1e-13)
    actual_loss = actual_gradient.abs().square().sum()
    expected_loss = expected_gradient.abs().square().sum()
    actual_backward = torch.autograd.grad(actual_loss, (x, weights), retain_graph=True)
    expected_backward = torch.autograd.grad(expected_loss, (x, weights), retain_graph=True)
    for candidate, reference in zip(actual_backward, expected_backward):
        torch.testing.assert_close(candidate, reference, atol=2e-12, rtol=2e-12)
    # An independent real-coordinate finite difference of the force-loss.
    step = 1e-6
    losses = []
    for sign in (-1, 1):
        moved = x.detach().clone()
        moved[2, 0] += sign*step
        moved.requires_grad_(True)
        derivative, = torch.autograd.grad((direct(moved)*weights.detach()).sum().real, moved)
        losses.append(derivative.abs().square().sum())
    torch.testing.assert_close(actual_backward[0][2, 0].real, (losses[1]-losses[0])/(2*step),
                               atol=2e-8, rtol=2e-8)
    with torch.no_grad():
        linear, fast_gradient = evaluate_product_dag_linear_form(x, dag, weights)
        seeded = reverse_product_dag_adjoint_reference(weights, evaluate_product_dag(x, dag), dag)
    torch.testing.assert_close(fast_gradient, actual_gradient.detach(), atol=0, rtol=0)
    torch.testing.assert_close(seeded, actual_gradient.detach(), atol=0, rtol=0)


@pytest.mark.parametrize("spherical", ["real", "complex"])
@pytest.mark.parametrize("normalization", ["none", "soft_neighbor"])
@pytest.mark.parametrize("case", ["scalar", "two_copy"])
def test_ordered_rank_four_analytic_force_and_force_loss_match_energy_autograd(spherical, normalization, case):
    from ye3t.core.labels import normalize_compact_label
    from ye3t_methods.atomistic.equivariant_calc.ace_eval_v2 import ACECovariantEvaluator
    from ye3t_methods.atomistic.equivariant_calc.site_basis_v2 import SiteBasisConfig
    from ye3t_methods.atomistic.equivariant_calc.gradients import descriptor_linear_form_position_vjp
    from test_canonical_factorized_binding import collection, site_config

    ell, angular, copies = (1, 0, 1) if case == "scalar" else (2, 2, 2)
    labels = tuple(normalize_compact_label({"n_tuple": [1]*4, "l_tuple": [ell]*4,
        "internal_Ls": [angular], "L_R": angular, "tree_type": "balanced",
        "basis_key": ["sym", angular, copy]}) for copy in range(copies))
    complete = collection(labels, angular, True)
    specs = tuple(spec for magnetic in range(-angular, angular+1) for spec in complete.specs_by_M[magnetic])
    base = site_config(ell, spherical)
    options = {name: getattr(base, name) for name in base.__record_fields__}
    options.update(atomic_base_normalization=normalization, atomic_base_normalization_epsilon=1e-4)
    cfg = SiteBasisConfig(**options)
    positions = torch.tensor([[0., 0., 0.], [.4, .7, .3], [1.1, .2, .8], [.3, -.8, 1.3]],
                             dtype=torch.float64, requires_grad=True)
    cell = torch.eye(3, dtype=torch.float64)*7
    edges = torch.tensor([[0, 0, 0], [1, 2, 3]])
    types = torch.zeros(4, dtype=torch.long)
    weight = torch.linspace(.37, .57, len(specs), dtype=torch.float64, requires_grad=True)
    reference_evaluator = ACECovariantEvaluator(cfg)
    values = reference_evaluator(x_ij=positions[edges[1]]-positions[edges[0]], edge_index=edges,
        atom_types=types, descriptors=specs, real_if_scalar=angular == 0)
    expected_gradient, = torch.autograd.grad((values*weight).sum().real, positions, create_graph=True)
    energy, actual_gradient = descriptor_linear_form_position_vjp(ACECovariantEvaluator(cfg),
        positions, cell, edges, types, specs, weight, method="analytic_factorized", real_if_scalar=angular == 0)
    torch.testing.assert_close(energy, (values*weight).sum(1), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-11, rtol=2e-11)
    actual_loss = torch.autograd.grad(actual_gradient.square().sum(), (positions, weight))
    reference_loss = torch.autograd.grad(expected_gradient.square().sum(), (positions, weight))
    for actual, expected in zip(actual_loss, reference_loss):
        torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)
    # First-force finite difference uses the energy evaluator, independently of the DAG reverse.
    step = 1e-6
    energies = []
    for sign in (-1, 1):
        moved = positions.detach().clone()
        moved[1, 0] += sign*step
        moved_values = reference_evaluator(x_ij=moved[edges[1]]-moved[edges[0]], edge_index=edges,
            atom_types=types, descriptors=specs, real_if_scalar=angular == 0)
        energies.append((moved_values*weight.detach()).sum().real)
    torch.testing.assert_close(actual_gradient[1, 0], (energies[1]-energies[0])/(2*step),
                               atol=2e-8, rtol=2e-8)


def test_real_product_roots_preserve_complex_coefficients_and_covectors():
    dag = ProductDAG(n_roots=2, nodes=(ProductDAGNode(0, 1), ProductDAGNode(2, 0)),
        output_terms=(ProductDAGOutputTerm(0, 3, 2+3j),), descriptor_count=1)
    x = torch.tensor([[.7, -.4], [0., .9]], dtype=torch.float64, requires_grad=True)
    weights = torch.tensor([.6-.2j], dtype=torch.complex128, requires_grad=True)
    expected = (2+3j)*x[:, 0].square()*x[:, 1]
    values = evaluate_product_dag(x, dag)
    torch.testing.assert_close(values.descriptor_values[:, 0], expected)
    linear, root = evaluate_product_dag_linear_form(x, dag, weights)
    expected_root = torch.stack((2*(2+3j)*x[:, 0]*x[:, 1], (2+3j)*x[:, 0].square()), 1)*weights
    torch.testing.assert_close(linear, expected*weights)
    torch.testing.assert_close(root, expected_root)
    assert root.imag.abs().max() > 0
    reverse = reverse_product_dag_adjoint_reference(weights.expand(2, 1), values, dag)
    torch.testing.assert_close(reverse, expected_root)
    actual_loss = root.real.square().sum()
    expected_force, = torch.autograd.grad((expected*weights).sum().real, x, create_graph=True)
    expected_loss = expected_force.square().sum()
    for variable in (x, weights):
        actual, = torch.autograd.grad(actual_loss, variable, retain_graph=True)
        reference, = torch.autograd.grad(expected_loss, variable, retain_graph=True)
        torch.testing.assert_close(actual, reference, atol=2e-10, rtol=2e-10)


def test_product_dag_warm_reuse_does_not_scan_coefficients():
    class Terms(list):
        forbidden = False
        def __iter__(self):
            if self.forbidden:
                raise AssertionError("warm execution traversed immutable coefficients")
            return super().__iter__()

    terms = Terms([ProductDAGOutputTerm(0, 2, 2+3j)])
    dag = ProductDAG(n_roots=2, nodes=(ProductDAGNode(0, 1),), output_terms=terms, descriptor_count=1)
    x = torch.tensor([[.7, -.4]], dtype=torch.float64)
    seed = torch.ones((1, 1), dtype=torch.complex128)
    first = evaluate_product_dag(x, dag)
    expected_linear, expected_root = evaluate_product_dag_linear_form(x, dag, seed)
    terms.forbidden = True
    torch.testing.assert_close(evaluate_product_dag(x, dag).descriptor_values, first.descriptor_values)
    linear, root = evaluate_product_dag_linear_form(x, dag, seed)
    torch.testing.assert_close(linear, expected_linear)
    torch.testing.assert_close(root, expected_root)
    torch.testing.assert_close(reverse_product_dag_adjoint_reference(seed, first, dag), expected_root)


def test_real_product_linear_form_preserves_configured_precision():
    dag = ProductDAG(n_roots=2, nodes=(ProductDAGNode(0, 1),),
        output_terms=(ProductDAGOutputTerm(0, 2, 2.),), descriptor_count=1)
    x = torch.tensor([[.7, -.4]], dtype=torch.float32)
    weights = torch.tensor([.6], dtype=torch.float64)
    linear, root = evaluate_product_dag_linear_form(x, dag, weights)
    assert linear.dtype == root.dtype == torch.float32
    torch.testing.assert_close(linear, 2*x[:, 0]*x[:, 1]*weights.to(torch.float32))
