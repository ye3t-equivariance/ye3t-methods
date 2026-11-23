"""Read trusted Methods Torch bundles with historical pickle class names."""

import pickle
import sys
from pickle import Pickler, dump, dumps, loads


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        for prefix in ("ye3t_ace.ace", "ye3t_methods.atomistic.ace"):
            if module == prefix or module.startswith(prefix + "."):
                module = "ye3t_methods.ace" + module[len(prefix):]
                break
        else:
            if module == "ye3t_ace" or module.startswith("ye3t_ace."):
                module = "ye3t_methods.atomistic" + module[len("ye3t_ace"):]
        return super().find_class(module, name)


def load(file, **kwargs):
    return Unpickler(file, **kwargs).load()


def load_saved_model(path, **kwargs):
    """Load a trusted Torch file without installing historical import aliases."""
    import torch

    return torch.load(path, pickle_module=sys.modules[__name__], weights_only=False,
                      **kwargs)
