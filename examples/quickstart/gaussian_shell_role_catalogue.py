"""Plan and build rank-one-through-four Gaussian shell density descriptors."""

import numpy as np
from ase.build import bulk
from ye3t import YE3TRepresentation
from ye3t_methods import Basis


# A background is one unfiltered density coordinate fixed by shell permutations.
# The rank-four selection uses two shell roles plus background when enabled.
include_background = True

cfg_ye3t = cfg_ye3t_ace = {
    "metadata": {"schema": "ye3t_config_v1", "status": "experimental",
                 "name": "gaussian_shell_role_catalogue"},
    "basis": {
        "single_factors": {
            "species": ["Si"],
            "chemical": {"kind": "explicit"},
            "radial": {
                "family": "shell_filtered_chebyshev_c2_v1", "cutoff_A": 4.0,
                "shells": {"kind": "gaussian", "centers": [0.35, 0.75], "width": 0.18},
                "include_background": include_background,
                "orthogonalization": {"scope": "joint_source", "factorization": "cholesky"},
            },
        },
        "tensor_product": {"kind": "shell_density"},
        "catalogue": {
            "nmax_per_rank": {1: 3, 2: 2, 3: 2, 4: 2},
            "channel_block_partitions_by_rank": {
                1: [[1]], 2: [[2], [1, 1]], 3: [[3], [2, 1]],
                4: [[4], [3, 1], [2, 2]],
            },
            "role_block_partitions_by_rank": {
                1: [[1]], 2: [[1, 1]], 3: [[2, 1]],
                4: [[2, 1]] if include_background else [[2, 2]],
            },
        },
    },
    "representation": {
        "group": "O3", "ranks": [1, 2, 3, 4],
        "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
        "factorization": "cauchy", "subspace": "full",
        "uncoupled_factor_inputs": {
            "eta_max_per_rank": {1: 1, 2: 2, 3: 3, 4: 4},
            "l_max_per_rank": {1: 0, 2: 2, 3: 1, 4: 1},
        },
        "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}},
    },
    "runtime": {
        "construction": {"backend": "auto"}, "evaluator": "torch",
        "neighbors": "ase", "device": "cpu", "dtype": "float64",
        "cache": {"mode": "auto"},
    },
    "model": {"kind": "linear"},
    "targets": {"structure": {"name": "Si", "crystalstructure": "diamond", "a": 5.43, "cubic": True}},
    "validation": {"checks": []},
}


def run_gaussian_shell_role_catalogue(config=None):
    """Compare coefficient-free count, ordered labels and evaluated axes."""
    config = cfg_ye3t if config is None else config
    representation = YE3TRepresentation.from_config(config["representation"])
    basis = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
    plan = basis.catalogue.plan()
    screening = plan.preflight_counts()
    if screening["status"] != "exact":
        raise RuntimeError(screening["reason"])
    labels = tuple(plan.iter_labels(kind="independent_physical"))
    atoms = bulk(**config["targets"]["structure"])
    values = basis.create(atoms)
    planned_ids = tuple(label["coordinate_id"] for label in labels)
    column_ids = tuple(label.identity for label in basis.labels)
    if values.shape != (len(atoms), screening["count"]) or column_ids != planned_ids:
        raise RuntimeError("Screening, independent labels and evaluated axes differ.")
    if len(set(planned_ids)) != screening["count"] or not np.isfinite(values).all():
        raise RuntimeError("Expected one finite scalar column per independent label.")
    print("Independent scalar columns:", screening["count"])
    print("First evaluated coordinate:", column_ids[0])
    print("Evaluated descriptor shape:", values.shape)
    return basis, labels, values


if __name__ == "__main__":
    run_gaussian_shell_role_catalogue()
