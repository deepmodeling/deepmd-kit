# SPDX-License-Identifier: LGPL-3.0-or-later
import copy

import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.runtime import (
    env,
)

#: A small DPA4.5-like model of three blocks: rising degrees, mixing layers,
#: the environment seed and a charge/spin condition read as an input.
_CONFIG = {
    "type_map": ["C", "N", "O"],
    "descriptor": {
        "type": "dpa4",
        "rcut": 3.0,
        "sel": 40,
        "channels": 16,
        "n_radial": 8,
        "l_schedule": [1, 2, 2],
        "mixing_layers": [2, 2, 2],
        "focus_dim": 16,
        "precision": "float32",
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
        "random_gamma": False,
        "seed": 3,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [16],
        "precision": "float32",
        "seed": 3,
    },
}


def _model(variant: str, config: dict | None = None) -> torch.nn.Module:
    """The configuration of a variant with every zero parameter redrawn.

    DPA4 zero-initializes its residual output projections, so an untrained
    model reads no edge; redrawing them makes every block and condition change
    the outputs.
    """
    config = copy.deepcopy(_CONFIG if config is None else config)
    if variant == "spin":
        config["spin"] = {"scheme": "native", "use_spin": [True, True, False]}
    if variant == "zbl":
        config["bridging_method"] = "zbl"
    model = get_model(config).to(env.DEVICE).eval()
    generator = torch.Generator(device="cpu").manual_seed(11)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.numel() and not bool((parameter != 0).any()):
                parameter.copy_(
                    0.1
                    * torch.randn(
                        parameter.shape, generator=generator, dtype=torch.float64
                    ).to(parameter)
                )
    return model
