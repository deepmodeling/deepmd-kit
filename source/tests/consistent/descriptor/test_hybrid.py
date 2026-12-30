# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.descriptor.hybrid import DescrptHybrid as DescrptHybridDP

from ..common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_JAX,
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    INSTALLED_TF,
    INSTALLED_TF2,
)
from .common import (
    DescriptorAPITest,
    DescriptorTest,
)

if INSTALLED_PT:
    from deepmd.pt.model.descriptor.hybrid import DescrptHybrid as DescrptHybridPT
else:
    DescrptHybridPT = None
if INSTALLED_TF:
    from deepmd.tf.descriptor.hybrid import DescrptHybrid as DescrptHybridTF
else:
    DescrptHybridTF = None
if INSTALLED_TF2:
    from deepmd.tf2.descriptor.hybrid import DescrptHybrid as DescrptHybridTF2
else:
    DescrptHybridTF2 = None
if INSTALLED_JAX:
    from deepmd.jax.descriptor.hybrid import DescrptHybrid as DescrptHybridJAX
else:
    DescrptHybridJAX = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.descriptor.hybrid import DescrptHybrid as DescrptHybridPTExpt
else:
    DescrptHybridPTExpt = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.descriptor.hybrid import (
        DescrptHybrid as DescrptHybridStrict,
    )
else:
    DescrptHybridStrict = None
from deepmd.utils.argcheck import (
    descrpt_hybrid_args,
)


class TestHybrid(DescriptorAPITest, DescriptorTest, unittest.TestCase):
    tf_class = DescrptHybridTF
    tf2_class = DescrptHybridTF2
    dp_class = DescrptHybridDP
    pt_class = DescrptHybridPT
    pt_expt_class = DescrptHybridPTExpt
    jax_class = DescrptHybridJAX
    array_api_strict_class = DescrptHybridStrict
    args = descrpt_hybrid_args()
    skip_jax = not INSTALLED_JAX
    skip_array_api_strict = not INSTALLED_ARRAY_API_STRICT
    skip_pt_expt = not INSTALLED_PT_EXPT
    skip_tf2 = not INSTALLED_TF2

    @property
    def data(self) -> dict:
        return {
            "list": [
                {
                    "type": "se_e2_r",
                    # test the case that sel are different!
                    "sel": [10, 10],
                    "rcut_smth": 5.80,
                    "rcut": 6.00,
                    "neuron": [6, 12, 24],
                    "resnet_dt": False,
                    "type_one_side": True,
                    "precision": "float64",
                    "seed": 20240229,
                    "activation_function": "relu",
                },
                {
                    "type": "se_e2_a",
                    "sel": [9, 11],
                    "rcut_smth": 2.80,
                    "rcut": 3.00,
                    "neuron": [6, 12, 24],
                    "axis_neuron": 3,
                    "resnet_dt": True,
                    "type_one_side": True,
                    "precision": "float64",
                    "seed": 20240229,
                    "activation_function": "relu",
                },
            ]
        }

    def extract_ret(self, ret: Any, backend) -> tuple[np.ndarray, ...]:
        return (ret[0], ret[1])
