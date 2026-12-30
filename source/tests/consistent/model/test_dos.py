# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    ClassVar,
)

from deepmd.dpmodel.model.dos_model import DOSModel as DOSModelDP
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
    from deepmd.pt_expt.model import DOSModel as DOSModelPTExpt
else:
    DOSModelPTExpt = None


class TestDOS(ModelTest, unittest.TestCase):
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
                "type": "dos",
                "numb_dos": 2,
                "neuron": [4, 4, 4],
                "resnet_dt": True,
                "numb_fparam": 0,
                "precision": "float64",
                "seed": 1,
            },
        }

    dp_class = DOSModelDP
    pt_expt_class = DOSModelPTExpt
    args = model_args()

    output_keys = ("dos", "atom_dos")


class _DOSHead:
    pt_expt_class = DOSModelPTExpt
    output_name = "dos"
    output_size = 2
    output_keys = ("dos", "atom_dos")
    fitting: ClassVar[dict] = {"type": "dos", "numb_dos": 2}


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestDOSModelAPIs(_DOSHead, StandardModelAPITest, unittest.TestCase):
    has_grad = False


@parameterized_cases(*MODEL_STAT_CURATED_CASES)
@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
class TestDOSComputeOrLoadStat(_DOSHead, StandardModelStatTest, unittest.TestCase):
    """Check DPA3 statistics with the dos fitting network."""
