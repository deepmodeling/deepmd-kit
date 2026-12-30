# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind training objectives to model outputs."""

from collections.abc import (
    Mapping,
)
from typing import (
    Any,
)

from .base import (
    Loss,
)
from .ener import (
    EnergyLoss,
)
from .ener_spin import (
    EnergySpinLoss,
)
from .grid_density import (
    GridDensityLoss,
)
from .population import (
    PopulationLoss,
)
from .property import (
    PropertyLoss,
)
from .tensor import (
    DOSLoss,
    TensorLoss,
)
from .unimol import (
    UniMolLoss,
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


def build_loss(loss_params: Mapping[str, Any], model: Any, start_lr: float) -> Loss:
    """Bind one objective to its output dimensions and reduction convention.

    Parameters
    ----------
    loss_params : Mapping[str, Any]
        Normalized settings for this task's objective.
    model
        Model supplying the physical output names and dimensions.
    start_lr : float
        Reference rate for objectives with scheduled weights.
    """
    params = dict(loss_params)
    kind = params.pop("type", "ener")
    objective = Loss.find_class_by_type(kind)
    if objective is None:
        raise ValueError(f"Unsupported loss type: {kind}")
    return objective.from_config(model, start_lr, **params)
