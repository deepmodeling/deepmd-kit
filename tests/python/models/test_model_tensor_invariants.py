# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from functools import (
    partial,
)
from typing import (
    Any,
    ClassVar,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    descriptor,
)
from deepmd.dpmodel.atomic_model import (
    DPAtomicModel,
    PairTabAtomicModel,
)
from deepmd.dpmodel.composition import (
    DPModel,
    DPZBLModel,
    EnergyModel,
    LinearEnergyModel,
    SpinModel,
)
from deepmd.dpmodel.fitting import (
    DipoleFitting,
    DOSFittingNet,
    EnergyFittingNet,
    PolarFitting,
    PropertyFittingNet,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)
from deepmd.execution.runtime import (
    env,
)

from ...cases.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from ...cases.seed import (
    GLOBAL_SEED,
)
from ..support.descriptor_cases import (
    dpa1,
    dpa2,
    dpa3,
    hybrid,
    se_pair,
)
from ..support.model_cases import (
    ModelTest,
    SpinEnerModelTest,
    energy_cases,
    spin_cases,
)
from ..support.model_checks import (
    AutodiffTest,
)
from ..support.parameterized import (
    parameterized_cases,
)
from ..support.torch_module import (
    TorchModuleTest,
    _numpy_call,
)


class TorchModelTest(ModelTest, TorchModuleTest):
    model_class = DPModel

    @staticmethod
    def forward_wrapper(module: DPModel) -> Callable[..., Any]:
        return _numpy_call(partial(forward_graph, module), env.DEVICE)

    @staticmethod
    def forward_wrapper_cpu_ref(module: DPModel) -> Callable[..., Any]:
        return _numpy_call(partial(forward_graph, module.cpu()), torch.device("cpu"))

    @pytest.mark.cuda_ci
    @unittest.skipIf(env.DEVICE.type == "cpu", "Requires a second device.")
    def test_device_consistency(self) -> None:
        """Compare predictions at identical weights on CPU and accelerator."""
        inputs = self._batch(np.random.default_rng(GLOBAL_SEED), nframes=1)
        reference = self.forward_wrapper_cpu_ref(deepcopy(self.module))
        actual = self.forward_wrapper(self.module)
        self._assert_predictions(reference(**inputs), actual(**inputs), atol=1e-10)


@parameterized_cases(*energy_cases())
class TestEnergyModelTorch(TorchModelTest, AutodiffTest, unittest.TestCase):
    model_class = EnergyModel
    fitting_class = EnergyFittingNet

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # Reordering the FP64 neighbor sums can expose roundoff in nearly
        # cancelling Cartesian components of the force and virial.
        cls.aprec_dict.update(rotation=1e-13, permutation=1e-13)
        if cls.param[0] is descriptor.DescrptDPA2:
            cls.epsilon_dict["test_smooth"] = 1e-8


class TestDosModelTorch(TorchModelTest, unittest.TestCase):
    param = (descriptor.DescrptSeA, se_pair, {}, {})
    fitting_class = DOSFittingNet
    expected_model_output_type: ClassVar[list[str]] = ["dos", "mask"]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.aprec_dict["test_smooth"] = 1e-4


class TestDipoleModelTorch(TorchModelTest, unittest.TestCase):
    param = (descriptor.DescrptHybrid, hybrid, {}, {})
    fitting_class = DipoleFitting
    expected_model_output_type: ClassVar[list[str]] = ["dipole", "mask"]
    model_output_equivariant: ClassVar[list[str]] = ["dipole", "global_dipole"]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        # The dipole force can approach zero.
        for name in ("test_forward", "rotation", "translation", "permutation"):
            cls.aprec_dict[name] = 1e-10


class TestPolarModelTorch(TorchModelTest, unittest.TestCase):
    param = (descriptor.DescrptDPA3, dpa3, {}, {})
    fitting_class = PolarFitting
    expected_model_output_type: ClassVar[list[str]] = ["polarizability", "mask"]
    model_output_equivariant: ClassVar[list[str]] = ["polar", "global_polar"]


class TestPropertyModelTorch(TorchModelTest, unittest.TestCase):
    param = (descriptor.DescrptDPA1, dpa1, {}, {"numb_param": 2})
    fitting_class = PropertyFittingNet
    expected_model_output_type: ClassVar[list[str]] = ["band_prop", "mask"]


class TestZBLModelTorch(TorchModelTest, AutodiffTest, unittest.TestCase):
    param = (descriptor.DescrptDPA2, dpa2, {}, {"numb_param": 2})
    fitting_class = EnergyFittingNet
    expected_type_map: ClassVar[list[str]] = ["O", "H", "B"]

    @classmethod
    def build_model(cls) -> DPZBLModel:
        cls.expected_sel = [46, 92, 10]
        cls.aprec_dict["test_smooth"] = 5e-2
        ds, ft = cls.make_components(cls.expected_type_map, cls.expected_sel)
        cls.expected_sel_type = []
        dp_model = DPAtomicModel(ds, ft, type_map=cls.expected_type_map)
        pair_model = PairTabAtomicModel(
            SYNTHETIC_THREE_TYPE_TABLE,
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


@parameterized_cases(*spin_cases())
class TestSpinEnergyModelTorch(
    SpinEnerModelTest, TorchModelTest, AutodiffTest, unittest.TestCase
):
    model_class = EnergyModel
    fitting_class = EnergyFittingNet
    spin_class = SpinModel

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.aprec_dict.update(rotation=1e-10, permutation=1e-13)


class TestLinearEnergyModelTorch(TorchModelTest, AutodiffTest, unittest.TestCase):
    param = (descriptor.DescrptDPA3, dpa3, {}, {"numb_param": 2})
    fitting_class = EnergyFittingNet

    @classmethod
    def build_model(cls) -> LinearEnergyModel:
        cls.aprec_dict["test_smooth"] = 1e-5
        cls.expected_sel_type = []
        ds, ft = cls.make_components(cls.expected_type_map, cls.expected_sel)
        model = DPAtomicModel(ds, ft, type_map=cls.expected_type_map)
        return LinearEnergyModel(
            [model, deepcopy(model)], type_map=cls.expected_type_map
        )
