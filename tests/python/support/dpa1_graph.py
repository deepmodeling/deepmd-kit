# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small graph energy model with optional per-atom fitting parameters."""

import torch

from deepmd.execution.bindings.factory import (
    get_model,
)

from ...cases.seed import (
    GLOBAL_SEED,
)


def dpa1_graph_model(device: torch.device, numb_aparam: int = 0) -> torch.nn.Module:
    config = {
        "type_map": ["A", "B"],
        "descriptor": {
            "type": "se_atten",
            "sel": 20,
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "neuron": [3, 6],
            "axis_neuron": 2,
            "attn_layer": 0,
            "seed": GLOBAL_SEED,
        },
        "fitting_net": {
            "neuron": [16, 16],
            "numb_aparam": numb_aparam,
            "seed": GLOBAL_SEED,
        },
    }
    return get_model(config).to(device)
