# SPDX-License-Identifier: LGPL-3.0-or-later
import copy

import torch

from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.runtime import (
    env,
)

from .parameters import (
    resample_zero_parameters,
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
    """Build an evaluation model and resample all-zero parameters with a fixed seed.

    This lets neighbor features affect the prediction through the residual projections.
    """
    config = copy.deepcopy(_CONFIG if config is None else config)
    if variant == "spin":
        config["spin"] = {"scheme": "native", "use_spin": [True, True, False]}
    elif variant == "zbl":
        config["bridging_method"] = "zbl"
    elif variant != "plain":
        raise ValueError(f"Unknown canonical model variant {variant!r}")
    model = get_model(config).to(env.DEVICE).eval()
    resample_zero_parameters(
        model, seed=11, scale=0.1, sample_dtype=torch.float64, scale_after_cast=True
    )
    return model
