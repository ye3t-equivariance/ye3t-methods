"""Coordinate libraries share one compiler qualification for each content."""

import numpy as np
import pytest

from ye3t import couplings
from ye3t_methods.atomistic.equivariant_calc import descriptor_sets


pytestmark = pytest.mark.fast


@pytest.mark.parametrize("target_L", [0, 2])
def test_library_reuses_membership_across_copies_and_magnetic_components(monkeypatch, target_L):
    prepared = couplings.plan(content=(1, 1, 2, 2), input_Ls=(1, 1, 1, 1),
        target_L=target_L, carrier="ACE_density", target_permutation="trivial",
        work_policy="no_coefficients")
    labels = tuple(prepared.iter_labels())
    assert len(labels) > 1
    expected = [couplings.compile_ace_coordinate(label)["coefficient_table"] for label in labels]
    settings = descriptor_sets.DescriptorGenerationSettings(
        ranks=(4,), basis_type="no_charge", elems=("Ni",), nmax=(2,),
        lmax=(1,), lmin=(0,), L_R=target_L,
        M_R_values=tuple(range(-target_L, target_L + 1)), parity_filter="none")
    original = descriptor_sets.plan_couplings
    plans = []

    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        plans.append(result)
        return result

    monkeypatch.setattr(descriptor_sets, "plan_couplings", observed)
    monkeypatch.setattr(couplings, "count", lambda *a, **k: pytest.fail("Coordinate library recounted a content"))
    library = descriptor_sets._compiled_scalar_coordinate_library(
        labels, settings, {"mode": "all", "options": {"coordinate_contract": "native_compiled"}})
    assert len(plans) == 1
    for label, table in zip(labels, expected, strict=True):
        for index, M in enumerate(settings.M_R_values):
            record = library.data[M][4][label.full_key()]
            rows, coefficients = table.component_terms(index)
            np.testing.assert_array_equal(record["ms_combs"], rows)
            actual = np.asarray(record["coeffs"])
            np.testing.assert_array_equal(actual[:, 0] + 1j * actual[:, 1], coefficients)
