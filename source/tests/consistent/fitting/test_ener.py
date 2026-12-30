# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.fitting.ener_fitting import EnergyFittingNet as EnerFittingDP
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.utils.argcheck import (
    fitting_ener,
)

from ..common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_PT_EXPT,
    ArrayAPITest,
    NumPyTest,
    parameterized_cases,
)
from .common import (
    FittingCase,
)

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.fitting.ener_fitting import (
        EnergyFittingNet as EnerFittingPTExpt,
    )
else:
    EnerFittingPTExpt = None

if INSTALLED_ARRAY_API_STRICT:
    from ...array_api_strict.fitting.fitting import (
        EnergyFittingNet as EnerFittingStrict,
    )
else:
    EnerFittingStrict = None


ENER_FITTING_CASE_FIELDS = (
    "resnet_dt",
    "precision",
    "mixed_types",
    "fparam",
    "aparam",
    "atom_ener",
)

ENER_FITTING_BASELINE_CASE = {
    "resnet_dt": True,
    "precision": "float64",
    "mixed_types": True,
    "fparam": (0, None),
    "aparam": (0, False),
    "atom_ener": [],
}


def ener_fitting_case(**overrides: Any) -> tuple:
    case = ENER_FITTING_BASELINE_CASE | overrides
    return tuple(case[field] for field in ENER_FITTING_CASE_FIELDS)


ENER_FITTING_CURATED_CASES = (
    ener_fitting_case(),
    ener_fitting_case(resnet_dt=False),
    ener_fitting_case(precision="float32"),
    ener_fitting_case(mixed_types=False),
    ener_fitting_case(fparam=(1, None)),
    ener_fitting_case(fparam=(1, [1.0])),
    ener_fitting_case(aparam=(1, False)),
    ener_fitting_case(aparam=(1, True)),
    ener_fitting_case(atom_ener=[-12345.6, None]),
    ener_fitting_case(
        resnet_dt=False,
        precision="float32",
        mixed_types=False,
        fparam=(1, [1.0]),
        aparam=(1, True),
        atom_ener=[-12345.6, None],
    ),
)


class EnergyFittingCase(FittingCase):
    output_name = "energy"

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
            (numb_fparam, default_fparam),
            (numb_aparam, use_aparam_as_mask),
            atom_ener,
        ) = self.param
        return {
            "neuron": [5, 5, 5],
            "resnet_dt": resnet_dt,
            "precision": precision,
            "numb_fparam": numb_fparam,
            "numb_aparam": numb_aparam,
            "default_fparam": default_fparam,
            "seed": 20240217,
            "atom_ener": atom_ener,
            "use_aparam_as_mask": use_aparam_as_mask,
            "activation_function": "relu",
        }

    dp_class = EnerFittingDP
    pt_expt_class = EnerFittingPTExpt
    array_api_strict_class = EnerFittingStrict
    args = fitting_ener()

    @property
    def additional_data(self) -> dict:
        (
            resnet_dt,
            precision,
            mixed_types,
            (numb_fparam, default_fparam),
            (numb_aparam, use_aparam_as_mask),
            atom_ener,
        ) = self.param
        return {
            "ntypes": self.ntypes,
            "dim_descrpt": self.inputs.shape[-1],
            "mixed_types": mixed_types,
        }


@parameterized_cases(*ENER_FITTING_CURATED_CASES)
class TestEner(EnergyFittingCase, ArrayAPITest, unittest.TestCase):
    """Check fitting outputs for explicit and default frame and atom parameters."""


class TestBFloat16Energy(EnergyFittingCase, NumPyTest, unittest.TestCase):
    """NumPy supports portable bfloat16 arrays through ml_dtypes."""

    param = ener_fitting_case(precision="bfloat16")
    rtol = atol = 1e-1


class TestEnerStat(EnergyFittingCase, ArrayAPITest, unittest.TestCase):
    """Different frame counts contribute to both frame and atom statistics."""

    param = ener_fitting_case(fparam=(3, None), aparam=(3, False))

    def setUp(self) -> None:
        super().setUp()
        rng = np.random.default_rng(20240217)
        self.conditions = {
            "fparam": rng.normal(size=(1, 3)).astype(GLOBAL_NP_FLOAT_PRECISION),
            "aparam": rng.normal(size=(1, 6, 3)).astype(GLOBAL_NP_FLOAT_PRECISION),
        }
        self.stat_data = [
            {
                "fparam": rng.normal(size=(nf, 3)).astype(GLOBAL_NP_FLOAT_PRECISION),
                "aparam": rng.normal(size=(nf, 6, 3)).astype(GLOBAL_NP_FLOAT_PRECISION),
            }
            for nf in (2, 3)
        ]

    def evaluate(self, model: Any, asarray: Callable) -> np.ndarray:
        samples = [
            {
                "fparam": asarray(sample["fparam"]),
                "aparam": asarray(sample["aparam"]),
                "find_fparam": True,
                "find_aparam": True,
            }
            for sample in self.stat_data
        ]
        model.compute_input_stats(samples, protection=1e-2)
        return super().evaluate(model, asarray)
