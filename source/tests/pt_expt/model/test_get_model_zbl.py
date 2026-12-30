# SPDX-License-Identifier: LGPL-3.0-or-later
"""Test tabulated ZBL routing in the pt_expt model factory."""

import unittest

import torch

from deepmd.dpmodel.model import DPZBLModel as NumPyDPZBLModel
from deepmd.pt_expt.model import (
    DPZBLModel,
    get_model,
)

from ...seed import (
    GLOBAL_SEED,
)
from ..data_files import (
    WATER_TABLE,
)


class TestGetModelZBL(unittest.TestCase):
    """Ensure ``use_srtab`` selects the backend-native ZBL model."""

    def test_get_model_routes_use_srtab_to_zbl(self) -> None:
        model = get_model(
            {
                "type_map": ["O", "H", "B"],
                "use_srtab": WATER_TABLE,
                "smin_alpha": 0.37,
                "sw_rmin": 0.2,
                "sw_rmax": 4.0,
                "descriptor": {
                    "type": "dpa1",
                    "rcut_smth": 0.5,
                    "rcut": 4.0,
                    "sel": 1,
                    "neuron": [3, 6],
                    "axis_neuron": 2,
                    "attn": 4,
                    "attn_layer": 2,
                    "attn_dotr": True,
                    "attn_mask": False,
                    "activation_function": "tanh",
                    "set_davg_zero": True,
                    "type_one_side": True,
                    "seed": GLOBAL_SEED,
                },
                "fitting_net": {
                    "type": "ener",
                    "neuron": [],
                    "seed": GLOBAL_SEED,
                },
            }
        )
        self.assertIsInstance(model, DPZBLModel)
        self.assertEqual(model.atomic_model.smin_alpha, 0.37)

        # Both the learned descriptor and the switch see one of two neighbors.
        model = model.cpu().eval()
        coord = torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.25, 0.0]]],
            dtype=torch.float64,
        )
        atype = torch.tensor([[0, 1, 2]])
        reference = NumPyDPZBLModel.deserialize(model.serialize())
        expected = reference(coord.numpy(), atype.numpy())
        actual = model(coord, atype)
        torch.testing.assert_close(
            actual["atom_energy"],
            torch.from_numpy(expected["atom_energy"]),
            rtol=1e-10,
            atol=1e-10,
        )


if __name__ == "__main__":
    unittest.main()
