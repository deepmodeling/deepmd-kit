# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    ClassVar,
)

from deepmd.dpmodel.model.property_model import PropertyModel as PropertyModelDP
from deepmd.utils.argcheck import (
    model_args,
)

from ..common import (
    INSTALLED_PT_EXPT,
    parameterized_cases,
)
from .common import (
    MODEL_STAT_CURATED_CASES,
    ModelTest,
    StandardModelAPITest,
    StandardModelStatTest,
)

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.model import PropertyModel as PropertyModelPTExpt
else:
    PropertyModelPTExpt = None


class TestProperty(ModelTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        return {
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "se_e2_a",
                "sel": [20, 20],
                "rcut_smth": 1.8,
                "rcut": 6.0,
                "neuron": [2, 4, 8],
                "resnet_dt": False,
                "axis_neuron": 8,
                "precision": "float64",
                "type_one_side": True,
                "seed": 1,
            },
            "fitting_net": {
                "type": "property",
                "neuron": [4, 4, 4],
                "property_name": "foo",
                "resnet_dt": True,
                "numb_fparam": 0,
                "precision": "float64",
                "seed": 1,
            },
        }

    dp_class = PropertyModelDP
    pt_expt_class = PropertyModelPTExpt
    args = model_args()

    output_keys = ("foo", "atom_foo")


class _PropertyHead:
    pt_expt_class = PropertyModelPTExpt
    output_name = "foo"
    output_size = 1
    output_keys = ("foo", "atom_foo")
    fitting: ClassVar[dict] = {"type": "property", "property_name": "foo"}


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestPropertyModelAPIs(_PropertyHead, StandardModelAPITest, unittest.TestCase):
    has_grad = False


@parameterized_cases(*MODEL_STAT_CURATED_CASES)
@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestPropertyComputeOrLoadStat(
    _PropertyHead, StandardModelStatTest, unittest.TestCase
):
    """Check DPA3 statistics with the property fitting network."""
