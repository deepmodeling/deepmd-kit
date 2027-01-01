# SPDX-License-Identifier: LGPL-3.0-or-later
"""Adapt DPA models, extract descriptors and prepare molecular datasets.

Public symbols load their dependencies when first accessed.
"""

from collections.abc import (
    Callable,
)
from importlib import (
    import_module,
)

from deepmd import __version__ as __version__


def _lazy_exports(namespace: dict, modules: dict[str, str]) -> Callable[[str], object]:
    """Load a public symbol on its first use and retain it in its package."""
    package = namespace["__name__"]

    def resolve(name: str) -> object:
        if name not in modules:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(import_module(modules[name], package), name)
        namespace[name] = value
        return value

    return resolve


_LAZY = {
    "ConditionManager": ".conditions",
    "DPAConditionError": ".conditions",
    "cross_validate": ".cv",
    "train_test_split": ".cv",
    "SmilesDataResult": ".data",
    "attach_labels": ".data.conversion",
    "check_data": ".data",
    "convert": ".data.conversion",
    "load_dataset": ".data",
    "smiles_to_npy": ".data",
    "DPARegressor": ".regression",
    "FittedRegressor": ".regression",
    "extract_descriptors": ".descriptors",
    "MFTFineTuner": ".mft",
    "DPAPredictor": ".regression",
    "DPATrainer": ".trainer",
    "NeuralTask": ".neural",
}

__all__ = list(_LAZY)
__getattr__ = _lazy_exports(globals(), _LAZY)
