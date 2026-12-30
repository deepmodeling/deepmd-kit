# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check smooth-edition descriptors on a common periodic water frame."""

import unittest
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.config.arguments.descriptor import (
    smooth,
)
from deepmd.dpmodel import (
    descriptor,
)

from ....support.descriptor_parity import (
    DescriptorTest,
)
from ....support.serialization import (
    INSTALLED_TORCH,
    parameterized_cases,
)

if INSTALLED_TORCH:
    from deepmd.execution import (
        descriptors,
    )


class SmoothDescriptor(DescriptorTest):
    @property
    def data(self) -> dict:
        (settings,) = self.param
        return {
            "sel": [9, 10],
            "rcut_smth": 5.8,
            "rcut": 6.0,
            "neuron": [6, 12, 24],
            "resnet_dt": True,
            "precision": "float64",
            "seed": 1145141919810,
            "activation_function": "relu",
            **settings,
        }


class AngularDescriptor(SmoothDescriptor):
    dp_class = descriptor.DescrptSeA
    torch_class = descriptors.DescrptSeA if INSTALLED_TORCH else None
    args = smooth.descrpt_se_a_args()

    @property
    def data(self) -> dict:
        return {"axis_neuron": 3, "type_one_side": True, **super().data}


@parameterized_cases(
    ({},),
    ({"type_one_side": False, "exclude_types": [[0, 1]], "env_protection": 1e-2},),
    ({"precision": "float32", "resnet_dt": False},),
)
class TestSeA(AngularDescriptor, unittest.TestCase):
    """Cover typed center and neighbor networks and shared center weights."""


class TestSeAStat(AngularDescriptor, unittest.TestCase):
    """Compute statistics with nonzero protection and two-sided type selection."""

    param = (
        {"type_one_side": False, "env_protection": 1e-8, "activation_function": "tanh"},
    )

    def evaluate(self, model: Any, asarray: Callable) -> tuple:
        model.compute_input_stats(
            [
                {
                    "r0": None,
                    "coord": asarray(self.coords),
                    "atype": asarray(self.atype),
                    "box": asarray(self.box.reshape(1, 3, 3)),
                    "natoms": self.nloc,
                }
            ]
        )
        return super().evaluate(model, asarray)


@parameterized_cases(
    ({"type_one_side": True},),
    (
        {
            "precision": "float32",
            "type_one_side": True,
            "resnet_dt": False,
            "exclude_types": [[0, 1]],
        },
    ),
)
class TestSeR(SmoothDescriptor, unittest.TestCase):
    dp_class = descriptor.DescrptSeR
    torch_class = descriptors.DescrptSeR if INSTALLED_TORCH else None
    args = smooth.descrpt_se_r_args()


@parameterized_cases(
    ({},),
    (
        {
            "precision": "float32",
            "resnet_dt": False,
            "env_protection": 1e-2,
            "exclude_types": [[0, 1]],
        },
    ),
)
class TestSeT(SmoothDescriptor, unittest.TestCase):
    dp_class = descriptor.DescrptSeT
    torch_class = descriptors.DescrptSeT if INSTALLED_TORCH else None
    args = smooth.descrpt_se_t_args()

    def setUp(self) -> None:
        super().setUp()
        order = np.argsort(self.atype[0])
        self.atype = self.atype[:, order]
        self.coords = self.coords[:, order]


@parameterized_cases(
    (True, {}),
    (
        False,
        {
            "set_davg_zero": False,
            "exclude_types": [[0, 1]],
            "smooth": False,
            "use_tebd_bias": True,
        },
    ),
)
class TestSeTTebd(DescriptorTest, unittest.TestCase):
    mixed_types = True
    dp_class = descriptor.DescrptSeTTebd
    torch_class = descriptors.DescrptSeTTebd if INSTALLED_TORCH else None

    @property
    def data(self) -> dict:
        electronic, options = self.param
        return {
            "sel": [10],
            "rcut_smth": 3.5,
            "rcut": 4.0,
            "neuron": [2, 4, 8],
            "ntypes": self.ntypes,
            "tebd_dim": 4,
            "tebd_input_mode": "strip",
            "concat_output_tebd": True,
            "resnet_dt": True,
            "precision": "float64",
            "set_davg_zero": True,
            "smooth": True,
            "use_econf_tebd": electronic,
            "type_map": ["O", "H"] if electronic else None,
            "seed": 1145141919810,
            "activation_function": "relu",
            **options,
        }
