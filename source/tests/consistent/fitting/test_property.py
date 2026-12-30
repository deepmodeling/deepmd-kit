# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

from deepmd.dpmodel.fitting.property_fitting import (
    PropertyFittingNet as PropertyFittingDP,
)
from deepmd.utils.argcheck import (
    fitting_property,
)

from ..common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_PT_EXPT,
    ArrayAPITest,
    parameterized_cases,
)
from .common import (
    FittingCase,
)

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.fitting.property_fitting import (
        PropertyFittingNet as PropertyFittingPTExpt,
    )
else:
    PropertyFittingPTExpt = None
if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.fitting.fitting import (
        PropertyFittingNet as PropertyFittingStrict,
    )
else:
    PropertyFittingStrict = None


PROPERTY_FITTING_CASE_FIELDS = (
    "resnet_dt",
    "precision",
    "mixed_types",
    "numb_fparam",
    "numb_aparam",
    "task_dim",
    "intensive",
)

PROPERTY_FITTING_BASELINE_CASE = {
    "resnet_dt": True,
    "precision": "float64",
    "mixed_types": True,
    "numb_fparam": 0,
    "numb_aparam": 0,
    "task_dim": 1,
    "intensive": True,
}


def property_fitting_case(**overrides: Any) -> tuple:
    case = PROPERTY_FITTING_BASELINE_CASE | overrides
    return tuple(case[field] for field in PROPERTY_FITTING_CASE_FIELDS)


PROPERTY_FITTING_CURATED_CASES = (
    property_fitting_case(),
    property_fitting_case(resnet_dt=False),
    property_fitting_case(precision="float32"),
    property_fitting_case(mixed_types=False),
    property_fitting_case(numb_fparam=1),
    property_fitting_case(numb_aparam=1),
    property_fitting_case(task_dim=3),
    property_fitting_case(intensive=False),
    property_fitting_case(
        resnet_dt=False,
        precision="float32",
        mixed_types=False,
        numb_fparam=1,
        numb_aparam=1,
        task_dim=3,
        intensive=False,
    ),
)


@parameterized_cases(*PROPERTY_FITTING_CURATED_CASES)
class TestProperty(FittingCase, ArrayAPITest, unittest.TestCase):
    output_name = "foo"

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
            numb_fparam,
            numb_aparam,
            task_dim,
            intensive,
        ) = self.param
        return {
            "neuron": [5, 5, 5],
            "resnet_dt": resnet_dt,
            "precision": precision,
            "numb_fparam": numb_fparam,
            "numb_aparam": numb_aparam,
            "seed": 20240217,
            "task_dim": task_dim,
            "intensive": intensive,
            "property_name": "foo",
            "activation_function": "relu",
        }

    dp_class = PropertyFittingDP
    pt_expt_class = PropertyFittingPTExpt
    array_api_strict_class = PropertyFittingStrict
    args = fitting_property()

    @property
    def additional_data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
            numb_fparam,
            numb_aparam,
            task_dim,
            intensive,
        ) = self.param
        return {
            "ntypes": self.ntypes,
            "dim_descrpt": self.inputs.shape[-1],
            "mixed_types": mixed_types,
        }
