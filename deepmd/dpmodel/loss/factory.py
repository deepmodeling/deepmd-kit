# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind training objectives to model outputs."""

from collections.abc import (
    Mapping,
)
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

from deepmd.dpmodel.loss import (
    DOSLoss,
    EnergyLoss,
    EnergySpinLoss,
    GridDensityLoss,
    PopulationLoss,
    PropertyLoss,
    TensorLoss,
    UniMolLoss,
)
from deepmd.dpmodel.loss.loss import (
    Loss,
)
from deepmd.dpmodel.model.base_model import (
    model_output_kind,
)


def build_losses(
    config: Mapping[str, Any],
    models: Mapping[str, Any],
) -> dict[str, Loss]:
    """Bind one independent objective to each live model in task order.

    The training configuration supplies loss weights and the initial learning
    rate. Each model supplies the dimensions, names and reduction convention
    of its own outputs.
    """
    multi_task = "model_dict" in config["model"]
    start_lr = config["learning_rate"]["start_lr"]
    losses: dict[str, Loss] = {}
    for key, model in models.items():
        params = deepcopy(
            config["loss_dict"][key] if multi_task else config.get("loss", {})
        )
        kind = params.pop("type", "ener")
        if kind in ("ener", "ener_spin", "dos", "population", "grid_density"):
            params["starter_learning_rate"] = start_lr
        if kind == "ener":
            losses[key] = EnergyLoss(**params)
        elif kind == "ener_spin":
            losses[key] = EnergySpinLoss(**params)
        elif kind == "dos":
            params["numb_dos"] = model.model_output_def()["dos"].output_size
            losses[key] = DOSLoss(**params)
        elif kind == "population":
            losses[key] = PopulationLoss(**params)
        elif kind == "grid_density":
            losses[key] = GridDensityLoss(**params)
        elif kind == "tensor":
            # The public prediction key and the dataset label can differ,
            # e.g. polar and polarizability.
            name = model_output_kind(model)
            field = model.translated_output_def()[name]
            params.update(
                tensor_name=name, label_name=field.name, tensor_size=field.output_size
            )
            losses[key] = TensorLoss(**params)
        elif kind == "property":
            params.update(
                task_dim=model.get_task_dim(),
                var_name=model.get_var_name(),
                intensive=model.get_intensive(),
            )
            losses[key] = PropertyLoss(**params)
        elif kind == "unimol":
            losses[key] = UniMolLoss(**params)
        else:
            raise ValueError(f"Unsupported loss type: {kind}")
    return losses
