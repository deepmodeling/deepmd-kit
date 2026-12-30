# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.loss.ener_spin import EnergySpinLoss as EnerSpinLossDP
from deepmd.utils.argcheck import (
    loss_ener_spin,
)

from ..common import (
    INSTALLED_PT_EXPT,
    parameterized_cases,
)
from .common import (
    LossTest,
)

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.runtime.tensor import (
        to_torch_tensor,
    )


ENER_SPIN_LOSS_CURATED_CASES = (
    ("mse", False, False),
    ("mae", False, False),
    ("mse", True, False),
    ("mse", False, True),
    ("mae", False, True),
)


@parameterized_cases(*ENER_SPIN_LOSS_CURATED_CASES)
class TestEnerSpin(LossTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        (loss_func, _mae, intensive_ener_virial) = self.param
        return {
            "start_pref_e": 0.02,
            "limit_pref_e": 1.0,
            "start_pref_fr": 1000.0,
            "limit_pref_fr": 1.0,
            "start_pref_fm": 1000.0,
            "limit_pref_fm": 1.0,
            "start_pref_v": 1.0,
            "limit_pref_v": 1.0,
            "start_pref_ae": 1.0,
            "limit_pref_ae": 1.0,
            "loss_func": loss_func,
            "intensive_ener_virial": intensive_ener_virial,
        }

    dp_class = EnerSpinLossDP
    args = loss_ener_spin()

    def setUp(self) -> None:
        self.mae = self.param[1]
        self.learning_rate = 1e-3
        rng = np.random.default_rng(20250326)
        self.nframes = 2
        self.natoms = 6
        n_magnetic = 4
        mask_mag = np.zeros((self.nframes, self.natoms, 1), dtype=bool)
        mask_mag[:, :n_magnetic, :] = True
        self.predict = {
            "energy": rng.random((self.nframes,)),
            "force": rng.random((self.nframes, self.natoms, 3)),
            "force_mag": rng.random((self.nframes, self.natoms, 3)),
            "mask_mag": mask_mag,
            "virial": rng.random((self.nframes, 9)),
            "atom_energy": rng.random((self.nframes, self.natoms)),
        }
        self.label = {
            "energy": rng.random((self.nframes,)),
            "force": rng.random((self.nframes, self.natoms, 3)),
            "force_mag": rng.random((self.nframes, self.natoms, 3)),
            "virial": rng.random((self.nframes, 9)),
            "atom_ener": rng.random((self.nframes, self.natoms)),
            "find_energy": 1.0,
            "find_force": 1.0,
            "find_force_mag": 1.0,
            "find_virial": 1.0,
            "find_atom_ener": 1.0,
        }

    @property
    def additional_data(self) -> dict:
        return {
            "starter_learning_rate": 1e-3,
        }

    def test_empty_mask_metrics_are_finite_zero(self) -> None:
        """A frame without magnetic sites contributes zero magnetic error."""
        self.predict["mask_mag"].fill(False)
        expected = {"rmse_fm"} if self.data["loss_func"] == "mse" else {"mae_fm"}
        if self.mae:
            expected.add("mae_fm")
        outputs = self._evaluate(self._loss(), self.predict, self.label)
        for key in expected:
            self.assertEqual(float(outputs[key]), 0.0)
        if INSTALLED_PT_EXPT:
            predict = {k: to_torch_tensor(v) for k, v in self.predict.items()}
            self._check_outputs(predict, to_torch_tensor)
