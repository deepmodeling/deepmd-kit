# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from copy import (
    deepcopy,
)
from typing import (
    ClassVar,
)

import torch

from deepmd.pt.model import (
    descriptor,
)
from deepmd.pt.model.atomic_model import (
    DPAtomicModel,
    PairTabAtomicModel,
)
from deepmd.pt.model.model import (
    DipoleModel,
    DOSModel,
    DPZBLModel,
    EnergyModel,
    LinearEnergyModel,
    PolarModel,
    PropertyModel,
    SpinEnergyModel,
)
from deepmd.pt.model.task import (
    DipoleFittingNet,
    DOSFittingNet,
    EnergyFittingNet,
    PolarFittingNet,
    PropertyFittingNet,
)

from ....consistent.common import (
    parameterized_cases,
)
from ...common.cases.atomic_model.atomic_model import (
    ZBL_TABLE,
)
from ...common.cases.descriptor.descriptor import (
    DescriptorParamDPA1,
    DescriptorParamDPA2,
    DescriptorParamDPA3,
    DescriptorParamHybrid,
    DescriptorParamHybridMixedTTebd,
    DescriptorParamSeA,
)
from ...common.cases.fitting.fitting import (
    FittingParamDipole,
    FittingParamDos,
    FittingParamPolar,
    FittingParamProperty,
)
from ...common.cases.model.model import (
    ModelTest,
    SpinEnerModelTest,
    energy_cases,
    spin_cases,
)
from ...common.cases.model.utils import (
    AutodiffTest,
    DeviceTest,
)
from ..backend import (
    PTModule,
)


class PTModelTest(ModelTest, DeviceTest, PTModule):
    model_class = EnergyModel
    fitting_class = EnergyFittingNet

    @property
    def modules_to_test(self) -> list[torch.nn.Module]:
        """Exercise the scripted API once per default architecture."""
        modules = super().modules_to_test
        _, params, descriptor_options, fitting_options = self.param
        if (
            not descriptor_options
            and not fitting_options
            and params is not DescriptorParamHybridMixedTTebd
        ):
            modules.append(self.script_module)
        return modules


@parameterized_cases(*energy_cases(descriptor))
class TestEnergyModelPT(PTModelTest, AutodiffTest, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # Reordering the FP64 neighbor sums can expose roundoff in nearly
        # cancelling Cartesian components of the force and virial.
        cls.aprec_dict.update(rotation=1e-13, permutation=1e-13)
        if cls.param[0] is descriptor.DescrptDPA2:
            cls.epsilon_dict["test_smooth"] = 1e-8


# Vector and scalar heads both support typed and mixed neighbors.
HEAD_CASES = (
    (descriptor.DescrptSeA, DescriptorParamSeA, {}, {}),
    (descriptor.DescrptDPA1, DescriptorParamDPA1, {}, {}),
    (
        descriptor.DescrptDPA1,
        DescriptorParamDPA1,
        {},
        {"numb_param": 2},
    ),
)


@parameterized_cases(*HEAD_CASES)
class TestDosModelPT(PTModelTest, unittest.TestCase):
    model_class = DOSModel
    fitting_class = DOSFittingNet
    fitting_params = FittingParamDos
    expected_model_output_type: ClassVar[list[str]] = ["dos", "mask"]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.aprec_dict["test_smooth"] = 1e-4


@parameterized_cases(
    *HEAD_CASES,
    (descriptor.DescrptHybrid, DescriptorParamHybrid, {}, {}),
)
class TestDipoleModelPT(PTModelTest, unittest.TestCase):
    model_class = DipoleModel
    fitting_class = DipoleFittingNet
    fitting_params = FittingParamDipole
    expected_model_output_type: ClassVar[list[str]] = ["dipole", "mask"]
    model_output_equivariant: ClassVar[list[str]] = ["dipole", "global_dipole"]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # The dipole force can approach zero.
        for name in ("test_forward", "rotation", "translation", "permutation"):
            cls.aprec_dict[name] = 1e-10


@parameterized_cases(
    *HEAD_CASES,
    (descriptor.DescrptDPA3, DescriptorParamDPA3, {}, {}),
)
class TestPolarModelPT(PTModelTest, unittest.TestCase):
    model_class = PolarModel
    fitting_class = PolarFittingNet
    fitting_params = FittingParamPolar
    expected_model_output_type: ClassVar[list[str]] = ["polarizability", "mask"]
    model_output_equivariant: ClassVar[list[str]] = ["polar", "global_polar"]


@parameterized_cases(*HEAD_CASES)
class TestPropertyModelPT(PTModelTest, unittest.TestCase):
    model_class = PropertyModel
    fitting_class = PropertyFittingNet
    fitting_params = FittingParamProperty
    expected_model_output_type: ClassVar[list[str]] = ["band_prop", "mask"]


@parameterized_cases(
    (descriptor.DescrptDPA1, DescriptorParamDPA1, {}, {}),
    (descriptor.DescrptDPA2, DescriptorParamDPA2, {}, {"numb_param": 2}),
)
class TestZBLModelPT(PTModelTest, AutodiffTest, unittest.TestCase):
    expected_type_map: ClassVar[list[str]] = ["O", "H", "B"]

    @classmethod
    def build_model(cls) -> DPZBLModel:
        cls.expected_sel = [46, 92, 10]
        cls.aprec_dict["test_smooth"] = 5e-2
        ds, ft = cls.make_components(cls.expected_type_map, cls.expected_sel)
        cls.expected_sel_type = []
        dp_model = DPAtomicModel(ds, ft, type_map=cls.expected_type_map)
        pair_model = PairTabAtomicModel(
            ZBL_TABLE,
            cls.expected_rcut,
            cls.expected_sel,
            type_map=cls.expected_type_map,
        )
        return DPZBLModel(
            dp_model,
            pair_model,
            sw_rmin=0.2,
            sw_rmax=4.0,
            smin_alpha=0.1,
            type_map=cls.expected_type_map,
        )


@parameterized_cases(*spin_cases(descriptor))
class TestSpinEnergyModelPT(
    SpinEnerModelTest, PTModelTest, AutodiffTest, unittest.TestCase
):
    spin_class = SpinEnergyModel

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.aprec_dict.update(rotation=1e-10, permutation=1e-13)


@parameterized_cases(
    (descriptor.DescrptDPA1, DescriptorParamDPA1, {}, {}),
    (descriptor.DescrptDPA3, DescriptorParamDPA3, {}, {"numb_param": 2}),
)
class TestLinearEnergyModelPT(PTModelTest, AutodiffTest, unittest.TestCase):
    @classmethod
    def build_model(cls) -> LinearEnergyModel:
        cls.aprec_dict["test_smooth"] = 1e-5
        ds, ft = cls.make_components(cls.expected_type_map, cls.expected_sel)
        model = DPAtomicModel(ds, ft, type_map=cls.expected_type_map)
        return LinearEnergyModel(
            [model, deepcopy(model)], type_map=cls.expected_type_map
        )
