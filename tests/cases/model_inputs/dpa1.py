# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)

DPA1_CONFIG = {
    "type_map": ["O", "H"],
    "descriptor": {
        "type": "se_atten",
        "sel": 30,
        "rcut_smth": 2.0,
        "rcut": 6.0,
        "neuron": [2, 4, 8],
        "axis_neuron": 4,
        "attn": 5,
        "attn_layer": 0,
        "attn_dotr": True,
        "attn_mask": False,
        "activation_function": "tanh",
        "scaling_factor": 1.0,
        "normalize": True,
        "temperature": 1.0,
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [5, 5, 5],
        "resnet_dt": True,
        "seed": 1,
    },
}

SMALL_DPA1_CONFIG = deepcopy(DPA1_CONFIG)
SMALL_DPA1_CONFIG["descriptor"].update(
    sel=10, rcut=4.0, neuron=[2, 4], axis_neuron=2, attn=4
)
SMALL_DPA1_CONFIG["fitting_net"]["neuron"] = [4, 4]
