# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)

from .dpa3 import (
    EXCHANGE_CONFIG,
)

SPIN_DATA = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [20, 20, 20],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [3, 6],
        "resnet_dt": False,
        "axis_neuron": 2,
        "precision": "float64",
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [5, 5],
        "resnet_dt": True,
        "precision": "float64",
        "seed": 1,
    },
    "spin": {
        "use_spin": [True, False, False],
        "virtual_scale": [0.3140],
    },
}


SPIN_DPA3_DATA = deepcopy(EXCHANGE_CONFIG)
SPIN_DPA3_DATA["descriptor"]["repflow"].update(nlayers=2, e_sel=8, a_sel=4)
SPIN_DPA3_DATA["descriptor"]["seed"] = 7
SPIN_DPA3_DATA["spin"] = {"use_spin": [True, False], "virtual_scale": [0.314]}
