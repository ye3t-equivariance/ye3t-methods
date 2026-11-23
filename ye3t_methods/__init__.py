"""Public linear atomistic methods built on the YE3T compiler."""

__version__ = "0.1.0"

_EXPORT_MODULES = {
    **dict.fromkeys(("Basis", "FeatureLabel", "LinearModel"), "ye3t_methods.linear"),
    **dict.fromkeys(("YE3TDescriptorSet", "YE3TDescriptors", "YE3TModel", "YE3TRepresentation"),
                    "ye3t_methods.atomistic"),
    **dict.fromkeys((
        "LinearACEScalarCalculator", "LinearACEScalarModelBundle", "fit_linear_ace",
        "load_linear_ace_ase_bundle", "load_linear_ace_calculator", "save_linear_ace_ase_bundle",
    ), "ye3t_methods.ace.linear_ace"),
    "fit_element_reference_energies": "ye3t_methods.atomistic.energy_references",
}


def __getattr__(name):
    module = _EXPORT_MODULES.get(name)
    if module is not None:
        from importlib import import_module

        value = getattr(import_module(module), name)
        globals()[name] = value
        return value
    raise AttributeError(name)

__all__ = [
    "Basis",
    "FeatureLabel",
    "LinearModel",
    "YE3TDescriptorSet",
    "YE3TDescriptors",
    "YE3TModel",
    "YE3TRepresentation",
    "LinearACEScalarCalculator",
    "LinearACEScalarModelBundle",
    "fit_linear_ace",
    "load_linear_ace_ase_bundle",
    "load_linear_ace_calculator",
    "save_linear_ace_ase_bundle",
    "fit_element_reference_energies",
]
