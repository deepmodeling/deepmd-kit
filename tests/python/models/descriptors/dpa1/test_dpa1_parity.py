# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare attention embeddings and their rotation bases on periodic images."""

import unittest

from deepmd.dpmodel import (
    descriptor,
)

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
    from deepmd.execution import (
        descriptors,
    )


class AttentionCase(DescriptorTest):
    mixed_types = True

    @property
    def data(self) -> dict:
        electronic, options = self.param
        return {
            "sel": [10],
            "rcut_smth": 5.8,
            "rcut": 6.0,
            "neuron": [6, 12, 24],
            "ntypes": self.ntypes,
            "axis_neuron": 3,
            "tebd_dim": 4,
            "attn": 20,
            "attn_layer": 2,
            "attn_dotr": True,
            "normalize": True,
            "temperature": None,
            "ln_eps": 1e-5,
            "concat_output_tebd": True,
            "resnet_dt": True,
            "type_one_side": True,
            "precision": "float64",
            "set_davg_zero": True,
            "use_econf_tebd": electronic,
            "type_map": ["O", "H"] if electronic else None,
            "seed": 1145141919810,
            "activation_function": "relu",
            **options,
        }


@parameterized_cases(
    (False, {"tebd_input_mode": "concat", "temperature": 1.0}),
    (True, {"tebd_input_mode": "concat", "attn_layer": 0}),
    (
        True,
        {
            "tebd_input_mode": "strip",
            "normalize": False,
            "exclude_types": [[0, 1]],
            "set_davg_zero": False,
        },
    ),
)
class TestDPA1(AttentionCase, unittest.TestCase):
    dp_class = descriptor.DescrptDPA1
    torch_class = descriptors.DescrptDPA1 if INSTALLED_TORCH else None

    @property
    def data(self) -> dict:
        return {"smooth_type_embedding": True, "trainable": False, **super().data}


@parameterized_cases(
    (True, {}),
    (
        False,
        {
            "type_one_side": False,
            "attn_dotr": False,
            "exclude_types": [[0, 1]],
            "set_davg_zero": False,
            "normalize": False,
            "temperature": 1.0,
        },
    ),
)
class TestSeAttenV2(AttentionCase, unittest.TestCase):
    dp_class = descriptor.DescrptSeAttenV2
    torch_class = descriptors.DescrptSeAttenV2 if INSTALLED_TORCH else None
