# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    ClassVar,
)

from deepmd.dpmodel.model.dipole_model import DipoleModel as DipoleModelDP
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
    from deepmd.pt_expt.model import DipoleModel as DipoleModelPTExpt
else:
    DipoleModelPTExpt = None


class TestDipole(ModelTest, unittest.TestCase):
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
                "type": "dipole",
                "neuron": [4, 4, 4],
                "resnet_dt": True,
                "numb_fparam": 0,
                "precision": "float64",
                "seed": 1,
            },
        }

    dp_class = DipoleModelDP
    pt_expt_class = DipoleModelPTExpt
    args = model_args()
    atol = 1e-8

    output_keys = ("global_dipole", "dipole")


class _DipoleHead:
    pt_expt_class = DipoleModelPTExpt
    output_name = "dipole"
    output_size = 3
    output_keys = ("global_dipole", "dipole")
    fitting: ClassVar[dict] = {"type": "dipole"}


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestDipoleModelAPIs(_DipoleHead, StandardModelAPITest, unittest.TestCase):
    has_grad = True


@parameterized_cases(*MODEL_STAT_CURATED_CASES)
@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestDipoleComputeOrLoadStat(
    _DipoleHead, StandardModelStatTest, unittest.TestCase
):
    """Check DPA3 statistics with the dipole fitting network."""
