# SPDX-License-Identifier: LGPL-3.0-or-later
from copy import (
    deepcopy,
)
from typing import (
    ClassVar,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    DPModel,
    DPZBLModel,
    EnergyModel,
    LinearEnergyModel,
    SpinModel,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.composition.terms.pairtab import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.descriptor.dpa1.descriptor import (
    DescrptDPA1,
)
from deepmd.dpmodel.descriptor.dpa2.descriptor import (
    DescrptDPA2,
)
from deepmd.dpmodel.descriptor.dpa3.descriptor import (
    DescrptDPA3,
)
from deepmd.dpmodel.descriptor.representation.hybrid import (
    DescrptHybrid,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.heads.dipole import (
    DipoleFitting,
)
from deepmd.dpmodel.fitting.heads.dos import (
    DOSFittingNet,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.dpmodel.fitting.heads.polarizability import (
    PolarFitting,
)
from deepmd.dpmodel.fitting.heads.property import (
    PropertyFittingNet,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)
from tests.python.models.assembly.construction.descriptor_inputs import (
    dpa1,
    dpa2,
    dpa3,
    hybrid,
    se_pair,
)
from tests.python.models.invariants.invariant_cases import (
    ModelTest,
    SpinEnerModelTest,
    energy_cases,
    spin_cases,
)
from tests.python.models.invariants.invariant_checks import (
    AutodiffTest,
    predict,
)


class TorchModelTest(ModelTest):
    model_class = DPModel

    @pytest.mark.cuda_ci
    def test_device_consistency(self) -> None:
        if default_device().type == "cpu":
            pytest.skip("Requires a second device.")
        inputs = self._batch(np.random.default_rng(GLOBAL_SEED), nframes=1)
        reference = predict(deepcopy(self.module).cpu(), torch.device("cpu"), **inputs)
        actual = predict(self.module, default_device(), **inputs)
        self._assert_predictions(reference, actual, atol=1e-10)


@pytest.mark.parametrize(
    "model_case", energy_cases(), ids=lambda case: case[0].__name__, scope="class"
)
class TestEnergyModelTorch(TorchModelTest, AutodiffTest):
    model_class = EnergyModel
    fitting_class = EnergyFittingNet

    @classmethod
    def prepare_models(cls) -> None:
        super().prepare_models()
        # Reordering the FP64 neighbor sums can expose roundoff in nearly
        # cancelling Cartesian components of the force and virial.
        cls.aprec_dict.update(rotation=1e-13, permutation=1e-13)
        if cls.param[0] is DescrptDPA2:
            cls.epsilon_dict["test_smooth"] = 1e-8


class TestDosModelTorch(TorchModelTest):
    param = (DescrptSeA, se_pair, {}, {})
    fitting_class = DOSFittingNet
    expected_model_output_type: ClassVar[list[str]] = ["dos", "mask"]

    @classmethod
    def prepare_models(cls) -> None:
        super().prepare_models()
        cls.aprec_dict["test_smooth"] = 1e-4


class TestDipoleModelTorch(TorchModelTest):
    param = (DescrptHybrid, hybrid, {}, {})
    fitting_class = DipoleFitting
    expected_model_output_type: ClassVar[list[str]] = ["dipole", "mask"]
    model_output_equivariant: ClassVar[list[str]] = ["dipole", "global_dipole"]

    @classmethod
    def prepare_models(cls) -> None:
        super().prepare_models()
        # The dipole force can approach zero.
        for name in ("test_forward", "rotation", "translation", "permutation"):
            cls.aprec_dict[name] = 1e-10


class TestPolarModelTorch(TorchModelTest):
    param = (DescrptDPA3, dpa3, {}, {})
    fitting_class = PolarFitting
    expected_model_output_type: ClassVar[list[str]] = ["polarizability", "mask"]
    model_output_equivariant: ClassVar[list[str]] = ["polar", "global_polar"]


class TestPropertyModelTorch(TorchModelTest):
    param = (DescrptDPA1, dpa1, {}, {"numb_param": 2})
    fitting_class = PropertyFittingNet
    expected_model_output_type: ClassVar[list[str]] = ["band_prop", "mask"]


class TestZBLModelTorch(TorchModelTest, AutodiffTest):
    param = (DescrptDPA2, dpa2, {}, {"numb_param": 2})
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


@pytest.mark.parametrize(
    "model_case", spin_cases(), ids=lambda case: case[0].__name__, scope="class"
)
class TestSpinEnergyModelTorch(SpinEnerModelTest, TorchModelTest, AutodiffTest):
    model_class = EnergyModel
    fitting_class = EnergyFittingNet
    spin_class = SpinModel

    @classmethod
    def prepare_models(cls) -> None:
        super().prepare_models()
        cls.aprec_dict.update(rotation=1e-10, permutation=1e-13)


class TestLinearEnergyModelTorch(TorchModelTest, AutodiffTest):
    param = (DescrptDPA3, dpa3, {}, {"numb_param": 2})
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
