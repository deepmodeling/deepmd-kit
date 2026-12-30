# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.descriptor.se_t import DescrptSeT as DescrptSeTDP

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
    from deepmd.pt.model.descriptor.se_t import DescrptSeT as DescrptSeTPT
else:
    DescrptSeTPT = None
if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.descriptor.se_t import DescrptSeT as DescrptSeTPTExpt
else:
    DescrptSeTPTExpt = None
if INSTALLED_TF:
    from deepmd.tf.descriptor.se_t import DescrptSeT as DescrptSeTTF
else:
    DescrptSeTTF = None
if INSTALLED_TF2:
    from deepmd.tf2.descriptor.se_t import DescrptSeT as DescrptSeTTF2
else:
    DescrptSeTTF2 = None
if INSTALLED_JAX:
    from deepmd.jax.descriptor.se_t import DescrptSeT as DescrptSeTJAX
else:
    DescrptSeTJAX = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.descriptor.se_t import DescrptSeT as DescrptSeTStrict
else:
    DescrptSeTStrict = None
from deepmd.utils.argcheck import (
    descrpt_se_t_args,
)

SE_T_CASE_FIELDS = (
    "resnet_dt",
    "excluded_types",
    "precision",
    "env_protection",
)

SE_T_BASELINE_CASE = {
    "resnet_dt": True,
    "excluded_types": [],
    "precision": "float64",
    "env_protection": 0.0,
}


def se_t_case(**overrides: Any) -> tuple:
    case = SE_T_BASELINE_CASE | overrides
    return tuple(case[field] for field in SE_T_CASE_FIELDS)


SE_T_CURATED_CASES = (
    se_t_case(),
    se_t_case(resnet_dt=False),
    se_t_case(excluded_types=[[0, 1]]),
    se_t_case(precision="float32"),
    se_t_case(env_protection=1e-8),
    se_t_case(env_protection=1e-2),
)


@parameterized_cases(*SE_T_CURATED_CASES)
class TestSeT(DescriptorAPITest, DescriptorTest, unittest.TestCase):
    skip_array_api_strict = not INSTALLED_ARRAY_API_STRICT
    skip_jax = not INSTALLED_JAX
    skip_tf2 = not INSTALLED_TF2
    tf_class = DescrptSeTTF
    tf2_class = DescrptSeTTF2
    dp_class = DescrptSeTDP
    pt_class = DescrptSeTPT
    pt_expt_class = DescrptSeTPTExpt
    jax_class = DescrptSeTJAX
    array_api_strict_class = DescrptSeTStrict
    args = descrpt_se_t_args()

    @property
    def skip_tf(self) -> bool:
        data = self.data
        return (
            not INSTALLED_TF
            or data["env_protection"] != 0.0
            or bool(data["exclude_types"])
        )

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            excluded_types,
            precision,
            env_protection,
        ) = self.param
        return {
            "sel": [9, 10],
            "rcut_smth": 5.80,
            "rcut": 6.00,
            "neuron": [6, 12, 24],
            "resnet_dt": resnet_dt,
            "exclude_types": excluded_types,
            "env_protection": env_protection,
            "precision": precision,
            "seed": 1145141919810,
            "activation_function": "relu",
        }

    def setUp(self) -> None:
        super().setUp()
        idx = np.argsort(self.atype)
        self.atype = self.atype[idx]
        self.coords = self.coords.reshape(-1, 3)[idx].ravel()
