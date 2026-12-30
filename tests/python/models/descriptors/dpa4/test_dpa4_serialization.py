# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    ClassVar,
)

import numpy as np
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
from ....support.parameterized import (
    parameterized_cases,
)
from ....support.serialization import (
    INSTALLED_TORCH,
)

if INSTALLED_TORCH:
    from deepmd.execution.descriptors.dpa4 import DescrptDPA4 as DescrptDPA4Torch
else:
    DescrptDPA4Torch = None


@parameterized_cases(
    ({"sel": 1},),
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

    def pass_data_to_cls(self, cls: type, data: dict) -> DescrptDPA4DP:
        model = cls(**data)
        # The environment projection starts at zero. Activate it to distinguish
        # a complete neighborhood from a single nearest neighbor.
        weight = model.env_seed_embedding.output_proj.w
        weight[...] = np.random.default_rng(17).normal(0, 0.05, size=weight.shape)
        return model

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
            "precision": "float64",
            "trainable": False,
            "seed": 20251208,
            **self.param[0],
        }
