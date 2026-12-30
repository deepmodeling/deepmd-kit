# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

from deepmd.dpmodel.descriptor.se_r import DescrptSeR as DescrptSeRDP

from ..common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_JAX,
    INSTALLED_PT,
    INSTALLED_PT_EXPT,
    INSTALLED_TF,
    INSTALLED_TF2,
    parameterized_cases,
)
from .common import (
    DescriptorAPITest,
    DescriptorTest,
)

if INSTALLED_PT:
    from deepmd.pt.model.descriptor.se_r import DescrptSeR as DescrptSeRPT
else:
    DescrptSeRPT = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.descriptor.se_r import DescrptSeR as DescrptSeRPTExpt
else:
    DescrptSeRPTExpt = None
if INSTALLED_TF:
    from deepmd.tf.descriptor.se_r import DescrptSeR as DescrptSeRTF
else:
    DescrptSeRTF = None
if INSTALLED_TF2:
    from deepmd.tf2.descriptor.se_e2_r import DescrptSeR as DescrptSeRTF2
else:
    DescrptSeRTF2 = None
from deepmd.utils.argcheck import (
    descrpt_se_r_args,
)

if INSTALLED_JAX:
    from deepmd.jax.descriptor.se_e2_r import DescrptSeR as DescrptSeRJAX
else:
    DescrptSeRJAX = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.descriptor.se_e2_r import (
        DescrptSeR as DescrptSeRArrayAPIStrict,
    )
else:
    DescrptSeRArrayAPIStrict = None


SE_R_CASE_FIELDS = (
    "resnet_dt",
    "type_one_side",
    "excluded_types",
    "precision",
)

SE_R_BASELINE_CASE = {
    "resnet_dt": True,
    "type_one_side": True,
    "excluded_types": [],
    "precision": "float64",
}


def se_r_case(**overrides: Any) -> tuple:
    case = SE_R_BASELINE_CASE | overrides
    return tuple(case[field] for field in SE_R_CASE_FIELDS)


SE_R_CURATED_CASES = (
    se_r_case(),
    se_r_case(resnet_dt=False),
    *((se_r_case(type_one_side=False),) if INSTALLED_TF else ()),
    se_r_case(excluded_types=[[0, 1]]),
    se_r_case(precision="float32"),
)


@parameterized_cases(*SE_R_CURATED_CASES)
class TestSeR(DescriptorAPITest, DescriptorTest, unittest.TestCase):
    tf_class = DescrptSeRTF
    tf2_class = DescrptSeRTF2
    dp_class = DescrptSeRDP
    pt_class = DescrptSeRPT
    pt_expt_class = DescrptSeRPTExpt
    jax_class = DescrptSeRJAX
    array_api_strict_class = DescrptSeRArrayAPIStrict
    args = descrpt_se_r_args()

    @property
    def skip_pt(self) -> bool:
        return not INSTALLED_PT or not self.data["type_one_side"]

    @property
    def skip_dp(self) -> bool:
        return not self.data["type_one_side"]

    @property
    def skip_pt_expt(self) -> bool:
        return not INSTALLED_PT_EXPT or not self.data["type_one_side"]

    @property
    def skip_jax(self) -> bool:
        return not INSTALLED_JAX or not self.data["type_one_side"]

    @property
    def skip_array_api_strict(self) -> bool:
        return not INSTALLED_ARRAY_API_STRICT or not self.data["type_one_side"]

    @property
    def skip_tf2(self) -> bool:
        return not INSTALLED_TF2 or not self.data["type_one_side"]

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            type_one_side,
            excluded_types,
            precision,
        ) = self.param
        return {
            "sel": [9, 10],
            "rcut_smth": 5.80,
            "rcut": 6.00,
            "neuron": [6, 12, 24],
            "resnet_dt": resnet_dt,
            "type_one_side": type_one_side,
            "exclude_types": excluded_types,
            "precision": precision,
            "seed": 1145141919810,
            "activation_function": "relu",
        }
