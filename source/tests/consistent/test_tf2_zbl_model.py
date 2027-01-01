# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type-map propagation and input preservation in the TF2 ZBL model."""

import os
import unittest
from copy import (
    deepcopy,
)

from .common import (
    INSTALLED_TF2,
)

if INSTALLED_TF2:
    from deepmd.tf2.model.model import (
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


@unittest.skipUnless(INSTALLED_TF2, "TF2 backend is not installed")
class TestTF2ZBLModelFactory(unittest.TestCase):
    def test_zbl_factory_preserves_configuration(self) -> None:
        data = _zbl_config()
        original = deepcopy(data)
        model = get_model(data)
        self.assertEqual(data, original)
        dp_atomic = model.atomic_model.models[0]
        self.assertEqual(list(dp_atomic.descriptor.get_type_map()), data["type_map"])
        self.assertEqual(list(dp_atomic.fitting_net.get_type_map()), data["type_map"])
        self.assertEqual(model.atomic_model.smin_alpha, data["smin_alpha"])


if __name__ == "__main__":
    unittest.main()
