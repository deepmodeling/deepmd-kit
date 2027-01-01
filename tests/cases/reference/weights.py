# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reference weights, tensor fixtures and SeA parameter derivatives."""

from __future__ import (
    annotations,
)

import json
from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )
    from pathlib import (
        Path,
    )

    import torch

    from deepmd.execution.bindings.models import (
        DPModel,
    )


def read_weights(source: Path) -> dict:
    """Decode the numeric arrays of a fixed reference fixture."""

    def decode_array(record: dict) -> dict | np.ndarray:
        if record.get("@class") != "np.ndarray":
            return record
        array = np.asarray(record["value"], dtype=record["dtype"])
        return array.reshape(record.get("shape", array.shape))

    return json.loads(source.read_bytes(), object_hook=decode_array)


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


def reference_model(reference: dict) -> DPModel:
    """Construct a model with the weights of the independent calculation."""
    import torch

    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.runtime.env import (
        DEVICE,
    )

    model = get_model(reference["model"]).to(DEVICE)
    with torch.no_grad():
        for parameter, values in reference_parameters(model, reference["weights"]):
            parameter.copy_(parameter.new_tensor(values))
    return model
