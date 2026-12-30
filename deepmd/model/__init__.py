# SPDX-License-Identifier: LGPL-3.0-or-later
"""Differentiable models and checkpoint records.

Reading a model definition does not require the native runtime. Resolve
production classes only when the caller asks to construct a model.
"""

from importlib import (
    import_module,
)
from typing import (
    Any,
)

from deepmd.execution import defaults as defaults

_EXPORTS = {
    "get_model": "factory",
    "BaseModel": "model",
    "DPModel": "dp_model",
    "EnergyModel": "ener_model",
    "LinearEnergyModel": "dp_linear_model",
    "DPZBLModel": "dp_zbl_model",
    "SpinModel": "spin_model",
    "NativeSpinEnergyModel": "native_spin_model",
    "FrozenModel": "frozen",
    "DensityModel": "density_model",
    "UniMolPretrainModel": "unimol_pretrain_model",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    item = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = item
    return item
