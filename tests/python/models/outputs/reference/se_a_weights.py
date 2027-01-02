# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.composition.evaluation.selection import (
        DPModel,
    )


def reference_parameters(
    model: DPModel, values: dict
) -> Iterator[tuple[torch.Tensor, list]]:
    """Pair the parameters with recorded values in type and layer order."""
    for key, nets in (
        ("descriptor", model.get_descriptor().embeddings),
        ("fitting_net", model.get_fitting_net().nets),
    ):
        for index, layers in zip(range(nets.ntypes), values[key], strict=True):
            for layer, record in zip(nets[index].layers, layers, strict=True):
                yield layer.w, record["matrix"]
                yield layer.b, record["bias"]


def reference_model(reference: dict, *, device: torch.device) -> DPModel:
    """Construct a model with the weights of the independent calculation."""
    from deepmd.dpmodel import (
        build,
    )

    model = build(reference["model"]).to(device)
    with torch.no_grad():
        for parameter, values in reference_parameters(model, reference["weights"]):
            parameter.copy_(parameter.new_tensor(values))
    return model
