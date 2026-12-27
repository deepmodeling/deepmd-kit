# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

from deepmd.pt.loss import (
    DOSLoss,
    EnergySpinLoss,
    EnergyStdLoss,
    PropertyLoss,
    TensorLoss,
)

from ....consistent.common import (
    parameterized_cases,
)
from ...common.cases.loss.loss import (
    LossParamDos,
    LossParamEnergy,
    LossParamEnergySpin,
    LossParamProperty,
    LossParamTensor,
)
from ...common.cases.loss.utils import (
    LossTestCase,
)
from ..backend import (
    PTModule,
)


@parameterized_cases(
    (EnergyStdLoss, LossParamEnergy, {}),
    (EnergyStdLoss, LossParamEnergy, {"use_huber": True}),
    (EnergyStdLoss, LossParamEnergy, {"pref_e": 0.0, "pref_ae": 0.0}),
    (EnergyStdLoss, LossParamEnergy, {"pref_f": 0.0, "pref_v": 0.0}),
    (EnergyStdLoss, LossParamEnergy, {"pref_e": 0.0, "pref_v": 0.0}),
    (EnergySpinLoss, LossParamEnergySpin, {}),
    (EnergySpinLoss, LossParamEnergySpin, {"pref_fr": 0.0, "pref_ae": 0.0}),
    (EnergySpinLoss, LossParamEnergySpin, {"pref_fm": 0.0, "pref_v": 0.0}),
    (EnergySpinLoss, LossParamEnergySpin, {"pref_e": 0.0, "pref_ae": 0.0}),
    (DOSLoss, LossParamDos, {}),
    (DOSLoss, LossParamDos, {"pref_dos": 0.0}),
    (DOSLoss, LossParamDos, {"pref_ados": 0.0}),
    (TensorLoss, LossParamTensor, {}),
    (TensorLoss, LossParamTensor, {"pref": 0.0}),
    (TensorLoss, LossParamTensor, {"pref_atomic": 0.0}),
    (PropertyLoss, LossParamProperty, {}),
)
class TestLossPT(LossTestCase, PTModule, unittest.TestCase):
    def setUp(self) -> None:
        loss, params, weights = self.param
        self.inputs = params(**weights)
        self.key_to_pref_map = self.inputs.pop("key_to_pref_map")
        self.module = loss(**self.inputs)
