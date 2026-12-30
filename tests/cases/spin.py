# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA1 virtual-spin model and the two magnetic sites of the six-atom system."""

from copy import (
    deepcopy,
)

from .dpa1 import (
    DPA1_CONFIG,
)
from .infer.gen_common import (
    six_atom_inputs,
    six_atom_spins,
)

SPIN_CONFIG = deepcopy(DPA1_CONFIG)
SPIN_CONFIG["type_map"] = ["Ni", "O"]
SPIN_CONFIG["descriptor"]["attn_layer"] = 2
SPIN_CONFIG["spin"] = {"use_spin": [True, False], "virtual_scale": [0.314, 0.0]}

COORD, BOX, ATYPE = six_atom_inputs()
SPIN = six_atom_spins()
