# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import unittest

import numpy as np
import torch

from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.utils import (
    env,
)

dtype = torch.float64

model_se_e2_a = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [46, 92, 4],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [25, 50, 100],
        "resnet_dt": False,
        "axis_neuron": 16,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [24, 24, 24],
        "resnet_dt": True,
        "seed": 1,
    },
    "data_stat_nbatch": 20,
    "atom_exclude_types": [1],
    "pair_exclude_types": [[1, 2]],
    "preset_out_bias": {
        "energy": [
            None,
            [1.0],
            [3.0],
        ]
    },
}


class TestGetModel(unittest.TestCase):
    def test_model_attr(self) -> None:
        model_params = copy.deepcopy(model_se_e2_a)
        self.model = get_model(model_params).to(env.DEVICE)
        atomic_model = self.model.atomic_model
        self.assertEqual(atomic_model.type_map, ["O", "H", "B"])
        self.assertEqual(
            atomic_model.preset_out_bias,
            {
                "energy": [
                    None,
                    [1.0],
                    [3.0],
                ]
            },
        )
        full_type_list = np.arange(len(atomic_model.type_map), dtype=int)
        atom_exclude_types = np.setdiff1d(
            full_type_list,
            self.model.get_sel_type(),
        ).tolist()
        self.assertEqual(atom_exclude_types, [1])
        self.assertEqual(atomic_model.atom_exclude_types, [1])
        self.assertEqual(atomic_model.pair_exclude_types, [[1, 2]])

    def test_model_attr_energy_float(self) -> None:
        model_params = copy.deepcopy(model_se_e2_a)
        model_params["preset_out_bias"] = {"energy": ["1.", 3, None]}
        self.model = get_model(model_params).to(env.DEVICE)
        atomic_model = self.model.atomic_model
        self.assertEqual(atomic_model.type_map, ["O", "H", "B"])
        self.assertEqual(
            atomic_model.preset_out_bias,
            {
                "energy": [
                    [1.0],
                    [3.0],
                    None,
                ]
            },
        )
        self.assertEqual(atomic_model.atom_exclude_types, [1])
        self.assertEqual(atomic_model.pair_exclude_types, [[1, 2]])

    def test_model_attr_energy_element_dict(self) -> None:
        model_params = copy.deepcopy(model_se_e2_a)
        model_params["preset_out_bias"] = {"energy": {"B": 3.0, "H": [1.0]}}
        self.model = get_model(model_params).to(env.DEVICE)
        atomic_model = self.model.atomic_model
        self.assertEqual(atomic_model.type_map, ["O", "H", "B"])
        self.assertEqual(
            atomic_model.preset_out_bias,
            {
                "energy": [
                    None,
                    [1.0],
                    [3.0],
                ]
            },
        )

    def test_model_attr_energy_unknown_element_ignored(self) -> None:
        model_params = copy.deepcopy(model_se_e2_a)
        model_params["preset_out_bias"] = {"energy": {"C": 3.0, "H": 1.0}}
        self.model = get_model(model_params).to(env.DEVICE)
        self.assertEqual(
            self.model.atomic_model.preset_out_bias, {"energy": [None, [1.0], None]}
        )

    def test_model_attr_energy_unsupported_type(self) -> None:
        model_params = copy.deepcopy(model_se_e2_a)
        model_params["preset_out_bias"] = {"energy": [1.0 + 2.0j, 3, None]}
        with self.assertRaises(ValueError):
            self.model = get_model(model_params).to(env.DEVICE)

    def test_model_attr_energy_unsupported_value(self) -> None:
        model_params = copy.deepcopy(model_se_e2_a)
        model_params["preset_out_bias"] = {"energy": ["1.0 + 2.0j", 3, None]}
        with self.assertRaises(ValueError):
            self.model = get_model(model_params).to(env.DEVICE)

    def test_notset_model_attr(self) -> None:
        model_params = copy.deepcopy(model_se_e2_a)
        model_params.pop("atom_exclude_types")
        model_params.pop("pair_exclude_types")
        model_params.pop("preset_out_bias")
        self.model = get_model(model_params).to(env.DEVICE)
        atomic_model = self.model.atomic_model
        self.assertEqual(atomic_model.type_map, ["O", "H", "B"])
        self.assertEqual(atomic_model.preset_out_bias, None)
        self.assertEqual(atomic_model.atom_exclude_types, [])
        self.assertEqual(atomic_model.pair_exclude_types, [])

    def test_preset_wrong_len(self) -> None:
        model_params = copy.deepcopy(model_se_e2_a)
        model_params["preset_out_bias"] = {"energy": [None]}
        with self.assertRaises(ValueError):
            self.model = get_model(model_params).to(env.DEVICE)

    def test_sezm_long_range_rejected(self) -> None:
        """The pt backend refuses the long-range module it cannot serve."""
        model_params = {
            "type": "dpa4",
            "type_map": ["O", "H"],
            "long_range": {"type": "latent_charge"},
        }
        with self.assertRaisesRegex(NotImplementedError, "pt_expt"):
            get_model(model_params)

    def test_sezm_spin_long_range_rejected(self) -> None:
        """The spin route of the pt backend refuses the long-range module too."""
        model_params = {
            "type": "dpa4",
            "type_map": ["O", "H"],
            "spin": {"scheme": "native"},
            "long_range": {"type": "latent_charge"},
        }
        with self.assertRaisesRegex(NotImplementedError, "pt_expt"):
            get_model(model_params)
