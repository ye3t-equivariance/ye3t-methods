"""Atomistic source evaluation and model implementation for ye3t-methods."""

__version__ = "0.1.0"

_EXPORT_MODULES = {
    **dict.fromkeys(("YE3TDescriptors", "YE3TDescriptorSet", "YE3TModel"),
                    "ye3t_methods.ace.descriptors"),
    "YE3TRepresentation": "ye3t_methods.atomistic.representations",
    **dict.fromkeys((
        "LinearACEScalarCalculator", "LinearACEScalarModelBundle", "fit_linear_ace",
        "load_linear_ace_ase_bundle", "load_linear_ace_calculator", "save_linear_ace_ase_bundle",
    ), "ye3t_methods.ace.linear_ace"),
    "lifted_cauchy_linear_fit_preflight": "ye3t_methods.atomistic.lifted_cauchy_linear",
    **dict.fromkeys(("export_lifted_cauchy_linear_bundle", "load_lifted_cauchy_linear_bundle"),
                    "ye3t_methods.atomistic.lifted_cauchy_io"),
}


def __getattr__(name):
    from importlib import import_module

    if name == "ace_adapter":
        value = import_module("ye3t_methods.atomistic.ace_adapter")
    elif name in _EXPORT_MODULES:
        value = getattr(import_module(_EXPORT_MODULES[name]), name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value

__all__ = [
    "YE3TDescriptors",
    "YE3TDescriptorSet",
    "YE3TModel",
    "YE3TRepresentation",
    "LinearACEScalarCalculator",
    "LinearACEScalarModelBundle",
    "fit_linear_ace",
    "load_linear_ace_ase_bundle",
    "load_linear_ace_calculator",
    "save_linear_ace_ase_bundle",
    "lifted_cauchy_linear_fit_preflight",
    "export_lifted_cauchy_linear_bundle",
    "load_lifted_cauchy_linear_bundle",
]
