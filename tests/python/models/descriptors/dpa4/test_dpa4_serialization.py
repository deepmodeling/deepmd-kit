# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    ClassVar,
)

from dargs import (
    Argument,
)

from deepmd.config.arguments.descriptor.dpa4 import (
    descrpt_se_zm_args,
)
from deepmd.dpmodel.descriptor.dpa4 import DescrptDPA4 as DescrptDPA4DP

from ....support.descriptor_parity import (
    DescriptorTest,
)
from ....support.serialization import (
    INSTALLED_TORCH,
    parameterized_cases,
)

if INSTALLED_TORCH:
    from deepmd.execution.descriptors.dpa4 import DescrptDPA4 as DescrptDPA4Torch
else:
    DescrptDPA4Torch = None


@parameterized_cases(
    ({},),
    ({"basis_type": "gaussian", "s2_activation": [False, False]},),
    ({"basis_type": "gaussian/fix", "so3_readout": "glu"},),
    ({"precision": "float32", "grid_branch": [0, 0, 0], "basis_type": "gaussian"},),
    ({"ffn_so3_grid": True, "message_node_so3": True},),
    ({"grid_branch": [0, 0, 0], "grid_mlp": True, "so3_readout": "mlp"},),
)
class TestDPA4(DescriptorTest, unittest.TestCase):
    mixed_types = True
    dp_class = DescrptDPA4DP
    torch_class = DescrptDPA4Torch
    args: ClassVar[list] = [
        *descrpt_se_zm_args(),
        Argument("ntypes", int, optional=False),
    ]

    @property
    def data(self) -> dict:
        return {
            "ntypes": self.ntypes,
            "sel": 10,
            "rcut": 4.0,
            "channels": 16,
            "n_radial": 8,
            "basis_type": "bessel",
            "lmax": 2,
            "mmax": 1,
            "n_blocks": 2,
            "grid_branch": [1, 1, 1],
            "s2_activation": [False, True],
            "random_gamma": False,
            "use_amp": False,
            "precision": "float64",
            "trainable": False,
            "seed": 20251208,
            **self.param[0],
        }
