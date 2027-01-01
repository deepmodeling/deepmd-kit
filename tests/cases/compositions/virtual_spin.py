# SPDX-License-Identifier: LGPL-3.0-or-later

from copy import (
    deepcopy,
)

from tests.cases.model_inputs.dpa1 import (
    DPA1_CONFIG,
)
from tests.cases.model_inputs.dpa3 import (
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


SPIN_CONFIG = deepcopy(DPA1_CONFIG)
SPIN_CONFIG["type_map"] = ["Ni", "O"]
SPIN_CONFIG["descriptor"]["attn_layer"] = 2
SPIN_CONFIG["spin"] = {"use_spin": [True, False], "virtual_scale": [0.314, 0.0]}


def nio_virtual_spin(*, local: bool) -> dict:
    """Set the boundary mapping for the two-layer NiO deployment model."""
    config = deepcopy(SPIN_DPA3_DATA)
    config["type_map"] = ["Ni", "O"]
    config["descriptor"].update(precision="float64", use_loc_mapping=local)
    config["fitting_net"].update(
        neuron=[5, 5, 5], numb_aparam=1, resnet_dt=True, precision="float64"
    )
    config["spin"]["virtual_scale"] = [0.314, 0.0]
    return config
