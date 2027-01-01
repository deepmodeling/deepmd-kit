# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.descriptor.dpa3 import DescrptDPA3 as DescrptDPA3DP
from deepmd.dpmodel.descriptor.dpa3 import (
    RepFlowArgs,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ...support.descriptor_parity import (
    DescriptorTest,
)
from ...support.parameterized import (
    parameterized_cases,
)
from ...support.serialization import (
    INSTALLED_TORCH,
)

if INSTALLED_TORCH:
    from deepmd.execution.descriptors.dpa3 import DescrptDPA3 as DescrptDPA3Torch
else:
    DescrptDPA3Torch = None


@parameterized_cases(
    ({}, {"trainable": False}),
    ({"a_compress_rate": 1, "optim_update": False}, {"exclude_types": [[0, 1]]}),
    ({"a_compress_e_rate": 2, "edge_init_use_dist": False}, {"add_chg_spin_ebd": True}),
    (
        {
            "a_compress_rate": 1,
            "a_compress_e_rate": 2,
            "use_exp_switch": False,
            "use_dynamic_sel": False,
            "sequential_update": True,
        },
        {
            "use_loc_mapping": False,
            "add_chg_spin_ebd": True,
            "default_chg_spin": [5.0, 1.0],
        },
    ),
)
class TestDPA3(DescriptorTest, unittest.TestCase):
    """Cover compressed angle updates with dynamic and fixed neighborhoods."""

    mixed_types = True
    atol = 1e-6
    dp_class = DescrptDPA3DP
    torch_class = DescrptDPA3Torch

    @property
    def data(self) -> dict:
        flow, conditions = self.param
        repflow = {
            "n_dim": 20,
            "e_dim": 10,
            "a_dim": 8,
            "nlayers": 3,
            "e_rcut": 6.0,
            "e_rcut_smth": 5.0,
            "e_sel": 10,
            "a_rcut": 4.0,
            "a_rcut_smth": 3.5,
            "a_sel": 8,
            "a_compress_rate": 0,
            "a_compress_e_rate": 1,
            "a_compress_use_split": True,
            "optim_update": True,
            "edge_init_use_dist": True,
            "use_exp_switch": True,
            "use_dynamic_sel": True,
            "smooth_edge_update": True,
            "fix_stat_std": 0.3,
            "n_multi_edge_message": 1,
            "axis_neuron": 4,
            "update_angle": True,
            "update_style": "res_residual",
            "update_residual": 0.1,
            "update_residual_init": "const",
            "sequential_update": False,
        }
        return {
            "ntypes": self.ntypes,
            "repflow": RepFlowArgs(**(repflow | flow)),
            "activation_function": "relu",
            "precision": "float64",
            "use_loc_mapping": True,
            "trainable": True,
            "seed": 20240217,
            **conditions,
        }

    def setUp(self) -> None:
        super().setUp()
        _, conditions = self.param
        if conditions.get("add_chg_spin_ebd"):
            # The dense descriptor consumes an explicit state. Default resolution
            # belongs to the atomic model.
            self.charge_spin = np.array([[3, 1]], dtype=GLOBAL_NP_FLOAT_PRECISION)
