# SPDX-License-Identifier: LGPL-3.0-or-later
from __future__ import (
    annotations,
)

import copy
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from .dpa4 import (
    jitter_zero_arrays,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.array_api import (
        Array,
    )
    from deepmd.dpmodel.descriptor.dpa4c_nn.attention import (
        BlockAttention,
    )
    from deepmd.execution.descriptors.dpa4c import (
        DescrptDPA4C,
    )


def attention_weights(block: BlockAttention) -> Iterator[Array]:
    """Yield the zero-initialized projections in layer order, then the field gain."""
    yield block.state_encoder.layers[-1].w
    yield block.hidden_output.w
    for layer in block.transport_outputs:
        yield layer.w
    yield block.null_mass.w
    yield block.adam_field_gain


def activate_blocks(descriptor: DescrptDPA4C, seed: int = 17) -> None:
    """Open the residual paths of the additional attention blocks."""
    import torch

    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for block in descriptor.attentions:
            for weight in attention_weights(block):
                weight.copy_(weight.new_tensor(rng.normal(size=tuple(weight.shape))))


def _config() -> dict:
    return {
        "type_map": ["A", "B"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 16,
            "lmax": 4,
            "n_radial": 4,
            "precision": "float64",
            "seed": 17,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [16, 16],
            "precision": "float64",
            "seed": 19,
        },
    }


def _compressed_config(channels: int = 8) -> dict:
    config = _config()
    descriptor = config["descriptor"]
    descriptor["channels"] = channels
    descriptor["lmax"] = 3 if channels == 128 else 2
    descriptor["n_radial"] = 8
    descriptor["precision"] = "float32"
    fitting = config["fitting_net"]
    fitting["neuron"] = [32, 32]
    fitting["activation_function"] = "silu"
    fitting["precision"] = "float32"
    # The fused fitting operator has no per-layer timestep, and the shipped
    # DPA4C grades do not use one either, so the compact canonical path is
    # only reachable without it.
    fitting["resnet_dt"] = False
    return config


def native_spin_config() -> dict:
    """Return the NiO model shared by the graph and Kokkos clients."""
    return {
        "type_map": ["Ni", "O"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 7,
        },
        "fitting_net": {"neuron": [8, 8], "precision": "float64", "seed": 7},
        "spin": {"use_spin": [True, False], "scheme": "native"},
    }


def native_spin_weights(config: dict) -> dict:
    """Activate the residual and spin projections before freezing or compression."""
    from deepmd.config.factory import (
        get_model,
    )

    model = get_model(copy.deepcopy(config))
    return jitter_zero_arrays(model.serialize(), np.random.default_rng(20260817))
