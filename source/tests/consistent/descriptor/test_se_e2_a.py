# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.descriptor.se_e2_a import DescrptSeA as DescrptSeADP
from deepmd.utils.argcheck import (
    descrpt_se_a_args,
)

from ..common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_PT_EXPT,
    parameterized_cases,
)
from .common import (
    DescriptorAPITest,
    DescriptorTest,
)

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.descriptor.se_e2_a import DescrptSeA as DescrptSeAPTExpt
else:
    DescrptSeAPTExpt = None

if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.descriptor.se_e2_a import (
        DescrptSeA as DescrptSeAArrayAPIStrict,
    )
else:
    DescrptSeAArrayAPIStrict = None


SE_A_CASE_FIELDS = (
    "resnet_dt",
    "type_one_side",
    "excluded_types",
    "precision",
    "env_protection",
)


SE_A_BASELINE_CASE = {
    "resnet_dt": True,
    "type_one_side": True,
    "excluded_types": [],
    "precision": "float64",
    "env_protection": 0.0,
}


def se_a_case(**overrides: Any) -> tuple:
    case = SE_A_BASELINE_CASE | overrides
    return tuple(case[field] for field in SE_A_CASE_FIELDS)


SE_A_CURATED_CASES = (
    # Baseline coverage.
    se_a_case(),
    # Core descriptor toggles.
    se_a_case(resnet_dt=False),
    se_a_case(type_one_side=False),
    se_a_case(excluded_types=[[0, 1]]),
    # Environment-protection edge cases.
    se_a_case(env_protection=1e-8),
    se_a_case(env_protection=1e-2),
    # Lower-precision smoke coverage.
    se_a_case(precision="float32"),
)


@parameterized_cases(*SE_A_CURATED_CASES)
class TestSeA(DescriptorAPITest, DescriptorTest, unittest.TestCase):
    dp_class = DescrptSeADP
    pt_expt_class = DescrptSeAPTExpt
    array_api_strict_class = DescrptSeAArrayAPIStrict
    args = descrpt_se_a_args()

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            type_one_side,
            excluded_types,
            precision,
            env_protection,
        ) = self.param
        return {
            "sel": [9, 10],
            "rcut_smth": 5.80,
            "rcut": 6.00,
            "neuron": [6, 12, 24],
            "axis_neuron": 3,
            "resnet_dt": resnet_dt,
            "type_one_side": type_one_side,
            "exclude_types": excluded_types,
            "env_protection": env_protection,
            "precision": precision,
            "seed": 1145141919810,
            "activation_function": "relu",
        }

    def extract_ret(self, ret: Any) -> tuple[np.ndarray, ...]:
        return (ret[0], ret[1])


SE_A_STAT_CASES = (
    # Statistics path exercises the float64 baseline, a type_one_side=False
    # variant, and env-protection variants.
    se_a_case(),
    se_a_case(type_one_side=False),
    se_a_case(env_protection=1e-8),
    se_a_case(env_protection=1e-2),
)


@parameterized_cases(*SE_A_STAT_CASES)
class TestSeAStat(DescriptorTest, unittest.TestCase):
    dp_class = DescrptSeADP
    pt_expt_class = DescrptSeAPTExpt
    array_api_strict_class = DescrptSeAArrayAPIStrict
    args = descrpt_se_a_args()

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            type_one_side,
            excluded_types,
            precision,
            env_protection,
        ) = self.param
        return {
            "sel": [9, 10],
            "rcut_smth": 5.80,
            "rcut": 6.00,
            "neuron": [6, 12, 24],
            "axis_neuron": 3,
            "resnet_dt": resnet_dt,
            "type_one_side": type_one_side,
            "exclude_types": excluded_types,
            "env_protection": env_protection,
            "precision": precision,
            "seed": 1145141919810,
        }

    def evaluate(self, model: Any, asarray: Callable) -> tuple:
        model.compute_input_stats(
            [
                {
                    "r0": None,
                    "coord": asarray(self.coords.reshape(-1, self.natoms[0], 3)),
                    "atype": asarray(self.atype.reshape(1, -1)),
                    "box": asarray(self.box.reshape(1, 3, 3)),
                    "natoms": self.natoms[0],
                }
            ]
        )
        return super().evaluate(model, asarray)

    def extract_ret(self, ret: Any) -> tuple[np.ndarray, ...]:
        return (ret[0], ret[1])
