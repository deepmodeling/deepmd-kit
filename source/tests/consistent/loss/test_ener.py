# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.loss.ener import EnergyLoss as EnerLossDP
from deepmd.dpmodel.loss.ener_spin import (
    EnergySpinLoss,
)
from deepmd.utils.argcheck import (
    loss_ener,
)

from ..common import (
    parameterized_cases,
)
from .common import (
    LossTest,
)

ENER_LOSS_CASE_FIELDS = (
    "use_huber",
    "enable_atom_ener_coeff",
    "loss_func",
    "f_use_norm",
    "mae",
    "intensive_ener_virial",
)

ENER_LOSS_BASELINE_CASE = {
    "use_huber": False,
    "enable_atom_ener_coeff": False,
    "loss_func": "mse",
    "f_use_norm": False,
    "mae": False,
    "intensive_ener_virial": False,
}


def ener_loss_case(**overrides: Any) -> tuple:
    case = ENER_LOSS_BASELINE_CASE | overrides
    return tuple(case[field] for field in ENER_LOSS_CASE_FIELDS)


ENER_LOSS_CURATED_CASES = (
    ener_loss_case(),
    ener_loss_case(use_huber=True),
    ener_loss_case(enable_atom_ener_coeff=True),
    ener_loss_case(loss_func="mae"),
    ener_loss_case(f_use_norm=True, loss_func="mae"),
    ener_loss_case(mae=True),
    ener_loss_case(intensive_ener_virial=True),
    ener_loss_case(
        use_huber=True,
        enable_atom_ener_coeff=True,
        f_use_norm=True,
        mae=True,
        intensive_ener_virial=True,
    ),
)


@parameterized_cases(*ENER_LOSS_CURATED_CASES)
class TestEner(LossTest, unittest.TestCase):
    @property
    def data(self) -> dict:
        (
            use_huber,
            enable_atom_ener_coeff,
            loss_func,
            f_use_norm,
            _mae,
            intensive_ener_virial,
        ) = self.param
        return {
            "start_pref_e": 0.02,
            "limit_pref_e": 1.0,
            "start_pref_f": 1000.0,
            "limit_pref_f": 1.0,
            "start_pref_v": 1.0,
            "limit_pref_v": 1.0,
            "start_pref_ae": 1.0,
            "limit_pref_ae": 1.0,
            "start_pref_pf": 1.0 if not use_huber else 0.0,
            "limit_pref_pf": 1.0 if not use_huber else 0.0,
            "use_huber": use_huber,
            "enable_atom_ener_coeff": enable_atom_ener_coeff,
            "loss_func": loss_func,
            "f_use_norm": f_use_norm,
            "intensive_ener_virial": intensive_ener_virial,
        }

    dp_class = EnerLossDP
    args = loss_ener()

    def setUp(self) -> None:
        self.mae = self.param[4]
        self.learning_rate = 1e-3
        rng = np.random.default_rng(20250105)
        self.nframes = 2
        self.natoms = 6
        self.predict = {
            "energy": rng.random((self.nframes,)),
            "force": rng.random((self.nframes, self.natoms, 3)),
            "virial": rng.random((self.nframes, 9)),
            "atom_energy": rng.random(
                (
                    self.nframes,
                    self.natoms,
                )
            ),
        }
        self.label = {
            "energy": rng.random((self.nframes,)),
            "force": rng.random((self.nframes, self.natoms, 3)),
            "virial": rng.random((self.nframes, 9)),
            "atom_ener": rng.random(
                (
                    self.nframes,
                    self.natoms,
                )
            ),
            "atom_ener_coeff": rng.random((self.nframes, self.natoms)),
            "atom_pref": np.ones((self.nframes, self.natoms, 3)),
            "find_energy": 1.0,
            "find_force": 1.0,
            "find_virial": 1.0,
            "find_atom_ener": 1.0,
            "find_atom_ener_coeff": 1.0,
            "find_atom_pref": 1.0,
        }

    @property
    def additional_data(self) -> dict:
        return {
            "starter_learning_rate": 1e-3,
        }


class TestEnerGF(LossTest, unittest.TestCase):
    """Project Cartesian force errors onto generalized coordinates."""

    mae = True

    @property
    def data(self) -> dict:
        return {
            "start_pref_e": 0.02,
            "limit_pref_e": 1.0,
            "start_pref_f": 1000.0,
            "limit_pref_f": 1.0,
            "start_pref_v": 1.0,
            "limit_pref_v": 1.0,
            "start_pref_ae": 1.0,
            "limit_pref_ae": 1.0,
            "start_pref_pf": 1.0,
            "limit_pref_pf": 1.0,
            "start_pref_gf": 1.0,
            "limit_pref_gf": 1.0,
            "numb_generalized_coord": 2,
        }

    dp_class = EnerLossDP
    args = loss_ener()

    def setUp(self) -> None:
        self.learning_rate = 1e-3
        rng = np.random.default_rng(20250105)
        self.nframes = 2
        self.natoms = 6
        numb_generalized_coord = 2
        self.predict = {
            "energy": rng.random((self.nframes,)),
            "force": rng.random((self.nframes, self.natoms, 3)),
            "virial": rng.random((self.nframes, 9)),
            "atom_energy": rng.random((self.nframes, self.natoms)),
        }
        self.label = {
            "energy": rng.random((self.nframes,)),
            "force": rng.random((self.nframes, self.natoms, 3)),
            "virial": rng.random((self.nframes, 9)),
            "atom_ener": rng.random((self.nframes, self.natoms)),
            "atom_pref": np.ones((self.nframes, self.natoms, 3)),
            "drdq": rng.random(
                (self.nframes, self.natoms * 3 * numb_generalized_coord)
            ),
            "find_energy": 1.0,
            "find_force": 1.0,
            "find_virial": 1.0,
            "find_atom_ener": 1.0,
            "find_atom_pref": 1.0,
            "find_drdq": 1.0,
        }

    @property
    def additional_data(self) -> dict:
        return {
            "starter_learning_rate": 1e-3,
        }


class TestEnerDefaultPf(LossTest, unittest.TestCase):
    """Missing atom preferences default to unit weights."""

    @property
    def data(self) -> dict:
        return {
            "start_pref_e": 0.02,
            "limit_pref_e": 1.0,
            "start_pref_f": 1000.0,
            "limit_pref_f": 1.0,
            "start_pref_v": 1.0,
            "limit_pref_v": 1.0,
            "start_pref_ae": 1.0,
            "limit_pref_ae": 1.0,
            "start_pref_pf": 1.0,
            "limit_pref_pf": 1.0,
            "use_default_pf": True,
        }

    dp_class = EnerLossDP
    args = loss_ener()

    def setUp(self) -> None:
        self.learning_rate = 1e-3
        rng = np.random.default_rng(20250105)
        self.nframes = 2
        self.natoms = 6
        self.predict = {
            "energy": rng.random((self.nframes,)),
            "force": rng.random((self.nframes, self.natoms, 3)),
            "virial": rng.random((self.nframes, 9)),
            "atom_energy": rng.random((self.nframes, self.natoms)),
        }
        self.label = {
            "energy": rng.random((self.nframes,)),
            "force": rng.random((self.nframes, self.natoms, 3)),
            "virial": rng.random((self.nframes, 9)),
            "atom_ener": rng.random((self.nframes, self.natoms)),
            "atom_pref": np.ones((self.nframes, self.natoms, 3)),
            "find_energy": 1.0,
            "find_force": 1.0,
            "find_virial": 1.0,
            "find_atom_ener": 1.0,
            "find_atom_pref": 0.0,
        }

    @property
    def additional_data(self) -> dict:
        return {
            "starter_learning_rate": 1e-3,
        }


@pytest.mark.parametrize("loss_type", [EnerLossDP, EnergySpinLoss])
@pytest.mark.parametrize("intensive", [False, True])
def test_energy_virial_scaling(loss_type: type, intensive: bool) -> None:
    """Each unit squared residual contributes 1/N or 1/N² to the objective."""
    options = (
        {"start_pref_f": 0.0, "limit_pref_f": 0.0} if loss_type is EnerLossDP else {}
    )
    loss = loss_type(
        starter_learning_rate=1e-3,
        start_pref_e=1.0,
        limit_pref_e=1.0,
        start_pref_v=1.0,
        limit_pref_v=1.0,
        intensive_ener_virial=intensive,
        **options,
    )
    predict = {"energy": np.zeros(1), "virial": np.zeros((1, 9))}
    label = {
        "energy": np.ones(1),
        "virial": np.ones((1, 9)),
        "find_energy": 1.0,
        "find_virial": 1.0,
    }
    for natoms in (4, 8):
        value, _ = loss(1e-3, natoms, predict, label)
        expected = 2.0 / (natoms**2 if intensive else natoms)
        np.testing.assert_allclose(value, expected, rtol=1e-10, atol=1e-10)
