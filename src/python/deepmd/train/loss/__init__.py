# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind training objectives to model outputs."""

from importlib import (
    import_module,
)
from typing import (
    Any,
)

from deepmd.train.loss.supervision.definition import (
    Loss,
    build_loss,
)

__all__ = [
    "DOSLoss",
    "EnergyLoss",
    "EnergySpinLoss",
    "GridDensityLoss",
    "Loss",
    "PopulationLoss",
    "PropertyLoss",
    "TensorLoss",
    "UniMolLoss",
    "build_loss",
]


def __getattr__(name: str) -> Any:
    if name not in _OBJECTIVES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_OBJECTIVES[name]), name)
    globals()[name] = value
    return value


_OBJECTIVES = {
    "EnergyLoss": "deepmd.train.loss.potential.energy",
    "EnergySpinLoss": "deepmd.train.loss.potential.spin",
    "GridDensityLoss": "deepmd.train.loss.properties.grid_density",
    "PopulationLoss": "deepmd.train.loss.properties.population",
    "PropertyLoss": "deepmd.train.loss.properties.frame",
    "DOSLoss": "deepmd.train.loss.properties.tensor",
    "TensorLoss": "deepmd.train.loss.properties.tensor",
    "UniMolLoss": "deepmd.train.loss.unimol.pretraining",
}
