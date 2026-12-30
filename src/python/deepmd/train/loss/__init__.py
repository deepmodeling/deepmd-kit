# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind training objectives to model outputs."""

from collections.abc import (
    Mapping,
)
from typing import (
    Any,
)

from deepmd.dpmodel.model.base_model import (
    model_output_kind,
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
    if kind in ("ener", "ener_spin", "dos", "population", "grid_density"):
        params["starter_learning_rate"] = start_lr
    if kind == "dos":
        params["numb_dos"] = model.model_output_def()["dos"].size
    elif kind == "tensor":
        # The public prediction key and dataset label can differ, for
        # example polar and polarizability.
        name = model_output_kind(model)
        field = model.translated_output_def()[name]
        params.update(tensor_name=name, label_name=field.name, tensor_size=field.size)
    elif kind == "property":
        params.update(
            task_dim=model.get_task_dim(),
            var_name=model.get_var_name(),
            intensive=model.get_intensive(),
        )
    return objective(**params)
