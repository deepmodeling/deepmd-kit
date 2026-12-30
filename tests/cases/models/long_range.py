# SPDX-License-Identifier: LGPL-3.0-or-later
import copy

import numpy as np
import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.runtime import (
    env,
)

from .dpa4 import (
    dpa4_model_config,
)

KERNELS = {
    "les": {"type": "les", "alpha": 0.8},
    "sog": {"type": "sog", "amplitude": [0.7, -0.2, 0.1], "width": [0.8, 1.7, 3.2]},
}


CHANNELS = {"les": 1, "sog": 3}


NEUTRAL = {"source": "neutral"}


def _descriptor_blocks(descriptor: str) -> tuple[dict, dict]:
    """The descriptor and fitting blocks of one model kind."""
    if descriptor == "dpa4":
        config = dpa4_model_config()
        return config["descriptor"], config["fitting_net"]
    return (
        {
            "type": "dpa4c",
            "rcut": 3.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 17,
        },
        {"type": "ener", "neuron": [16, 16], "precision": "float64", "seed": 19},
    )


def _config(
    kernel: str = "les",
    constraint: dict | None = NEUTRAL,
    descriptor: str = "dpa4c",
    module: str = "latent_charge",
) -> dict:
    """Small float64 model with a long-range module."""
    descriptor_block, fitting_block = _descriptor_blocks(descriptor)
    config = {
        "type_map": ["A", "B"],
        "descriptor": descriptor_block,
        "fitting_net": fitting_block,
        "long_range": {
            "type": module,
            "charge_net": {"neuron": [8, 8], "precision": "float64", "seed": 23},
            "kernel": copy.deepcopy(KERNELS[kernel]),
            "charge_constraint": copy.deepcopy(constraint),
        },
    }
    if module == "latent_charge":
        config["long_range"]["channels"] = CHANNELS[kernel]
    if descriptor == "dpa4":
        # The dedicated DPA4 model type selects the DPA4 builder, which passes
        # the long-range block to the same module factory as every other model.
        config["type"] = "dpa4"
    return config


def _periodic_model(
    kernel: str,
    mode: str = "ragged",
    *,
    boxes: np.ndarray | None = None,
    descriptor: str = "dpa4c",
    constraint: dict | None = NEUTRAL,
    **options: object,
) -> torch.nn.Module:
    """Build the periodic model and size a fixed grid from the supplied cells."""
    config = _config(kernel, constraint=constraint, descriptor=descriptor)
    config["long_range"].update(periodic=True, k_grid_mode=mode, **options)
    model = get_model(config).to(env.DEVICE).eval()
    if mode == "fixed" and boxes is not None:
        cells = torch.as_tensor(boxes, dtype=torch.float64).reshape(-1, 9)
        model.atomic_model.long_range.compute_input_stats([{"box": cells}])
    return model
