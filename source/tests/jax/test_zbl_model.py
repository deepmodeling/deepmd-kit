# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type-map propagation in the JAX ZBL model factory."""

import os
from copy import (
    deepcopy,
)

from deepmd.jax.model.model import (
    get_model,
)

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRTAB = os.path.join(
    TESTS_DIR, "pt", "water", "data", "zbl_tab_potential", "H2O_tab_potential.txt"
)


def _zbl_config() -> dict:
    return {
        "type_map": ["O", "H", "B"],
        "use_srtab": SRTAB,
        "sw_rmin": 0.2,
        "sw_rmax": 4.0,
        "smin_alpha": 0.37,
        # ZBL wraps a linear atomic model, which requires a mixed-type descriptor
        "descriptor": {
            "type": "se_atten",
            "sel": 40,
            "rcut_smth": 0.5,
            "rcut": 4.0,
            "neuron": [3, 6],
            "axis_neuron": 2,
            "attn": 8,
            "attn_layer": 2,
            "attn_dotr": True,
            "attn_mask": False,
            "set_davg_zero": True,
            "type_one_side": True,
            "seed": 1,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [5, 5],
            "seed": 1,
        },
    }


def test_zbl_factory_preserves_configuration() -> None:
    config = _zbl_config()
    original = deepcopy(config)
    model = get_model(config)
    assert config == original
    dp_atomic = model.atomic_model.models[0]
    assert dp_atomic.descriptor.get_type_map() == config["type_map"]
    assert dp_atomic.fitting_net.get_type_map() == config["type_map"]
    assert model.atomic_model.smin_alpha == config["smin_alpha"]
