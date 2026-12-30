# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.loss.dos import DOSLoss as DOSLossDP
from deepmd.utils.argcheck import (
    loss_dos,
)

from ..common import (
    parameterized_cases,
)
from .common import (
    LossTest,
)

DOS_LOSS_CURATED_CASES = (
    (1.0, 1.0),
    (1.0, 0.0),
    (0.0, 1.0),
)


@parameterized_cases(*DOS_LOSS_CURATED_CASES)
class TestDOS(LossTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        (pref_dos, pref_ados) = self.param
        return {
            "start_pref_dos": pref_dos,
            "limit_pref_dos": pref_dos / 2 if pref_dos else 0.0,
            "start_pref_cdf": 0.0,
            "limit_pref_cdf": 0.0,
            "start_pref_ados": pref_ados,
            "limit_pref_ados": pref_ados / 2 if pref_ados else 0.0,
            "start_pref_acdf": 0.0,
            "limit_pref_acdf": 0.0,
        }

    dp_class = DOSLossDP
    args = loss_dos()

    def setUp(self) -> None:
        self.learning_rate = 1e-3
        rng = np.random.default_rng(20250326)
        self.nframes = 2
        self.natoms = 6
        self.numb_dos = 4
        self.predict = {
            "dos": rng.random((self.nframes, self.numb_dos)),
            "atom_dos": rng.random((self.nframes, self.natoms, self.numb_dos)),
        }
        self.label = {
            "dos": rng.random((self.nframes, self.numb_dos)),
            "atom_dos": rng.random((self.nframes, self.natoms, self.numb_dos)),
            "find_dos": 1.0,
            "find_atom_dos": 1.0,
        }

    @property
    def additional_data(self) -> dict:
        return {
            "starter_learning_rate": 1e-3,
            "numb_dos": self.numb_dos,
        }
