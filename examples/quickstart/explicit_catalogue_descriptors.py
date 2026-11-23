"""Generated Cu/Ni contents plus a Cu-centered explicit rank-four content.

Each explicit chemical/radial/angular list is factor-aligned. Its intermediate
Young and rotation states come from the shared compiler. Edit the lists and
limits below, then inspect the independent counts before evaluating structures.
"""
from ase.build import bulk
from ye3t import YE3TRepresentation
from ye3t_methods import Basis


cfg_ye3t = config = {
    "metadata": {
        "schema": "ye3t_config_v1", "name": "cu_ni_selected_catalogue",
        "status": "experimental",
        "system": {"element": "Cu", "crystal": "fcc", "lattice_parameter_A": 3.60,
                   "chemical_symbols": ["Cu", "Ni", "Cu", "Ni"]},
    },
    "representation": {
        "group": "O3",  # SO3 is also available in YE3T.
        "ranks": [1, 2, 3, 4],
        "parent": {"young_lambda": "(N)", "L": 0, "parity": "even"},
        "factorization": "cauchy", "subspace": "full",
        "uncoupled_factor_inputs": {
            "eta_max_per_rank": {1: 1, 2: 2, 3: 2, 4: 2},
            "l_max_per_rank": {1: 0, 2: 1, 3: 1, 4: 1},
        },
        "intermediates": {"young_kappa": "all_valid", "block_rotation": {"policy": "all_valid"}},
    },
    "basis": {
        "single_factors": {
            "species": ["Cu", "Ni"], "chemical": {"kind": "explicit"},
            "radial": {"family": "shifted_jacobi", "cutoff_A": 4.5,
                       "bonds": {"Cu-Cu": {"cutoff_A": 4.5},
                                 "Cu-Ni": {"cutoff_A": 4.4},
                                 "Ni-Ni": {"cutoff_A": 4.3}}},
        },
        "tensor_product": {
            "kind": "tagged", "source_profile": "inclusive_moments",
            "tag_counts_per_rank": {1: [1], 2: [2], 3: [2], 4: [2]},
        },
        "catalogue": {
            "nmax_per_rank": {1: 3, 2: 2, 3: 1, 4: 2},
            "source_block_partitions_by_rank": {
                1: [[1]], 2: [[2], [1, 1]], 3: [[3], [2, 1]], 4: [[4], [2, 2]]},
            "generated_ranks": [1, 2, 3],  # [] selects explicit contents only.
            "explicit_labels": [
                {"center": "Cu", "chemical": ["Ni", "Ni", "Cu", "Cu"],
                 "radial": [0, 0, 1, 1], "angular": [1, 1, 1, 1], "tag_counts": [2]},
            ],
        },
    },
    "runtime": {"evaluator": "auto", "neighbors": "ase", "device": "cpu",
                "dtype": "float64", "cache": {"mode": "auto"}},
    "model": {}, "targets": {}, "validation": {},
}

representation = YE3TRepresentation.from_config(config["representation"])
basis = Basis.from_config(config["basis"], representation=representation, runtime=config["runtime"])
plan = basis.catalogue.plan()
preview = plan.preflight_counts()
print("catalogue status / count / bound", preview["status"], preview["count"], preview["upper_bound"])
print("independent features by center", preview["by_component"]["main"]["by_center"])
print("source coefficient preparation", preview["coefficient_materialization_performed"])
intermediates = basis.catalogue.intermediates(center="Cu")["main"]
print("admissible Cu coupling coordinates", len(intermediates["labels"]))

system = config["metadata"]["system"]
atoms = bulk(system["element"], system["crystal"], a=system["lattice_parameter_A"], cubic=True)
atoms.set_chemical_symbols(system["chemical_symbols"])
values = basis.create(atoms)
print("descriptor shape", values.shape)
print("first feature", basis.labels[0])
print("last feature", basis.labels[-1])

# Fitting uses the same Basis with a seven-section linear fit config. Each
# selected feature contributes only at its central species; native export
# folds the selected readout into the shared compiled coefficient coordinates.
