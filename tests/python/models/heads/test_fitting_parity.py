# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read the same fitting weights with NumPy, strict arrays and Torch."""

import unittest
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.config.arguments import fitting as fitting_args
from deepmd.dpmodel import (
    fitting,
)
from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)

from ...support.parameterized import (
    parameterized_cases,
)
from ...support.serialization import (
    INSTALLED_TORCH,
    PortableRecordTest,
)

if INSTALLED_TORCH:
    from deepmd.execution import (
        heads,
    )


class FittingCase(PortableRecordTest):
    """Exercise distinct atom features, frame conditions and Cartesian axes."""

    output_name: str
    float32_tolerance = 1e-4
    embedding_width = 0

    def setUp(self) -> None:
        mixed, options = self.param
        self.data = {
            "neuron": [5, 5, 5],
            "resnet_dt": True,
            "activation_function": "relu",
            "precision": "float64",
            "seed": 20240217,
            **options,
        }
        if self.data["precision"] == "float32":
            self.rtol = self.atol = self.float32_tolerance
        rng = np.random.default_rng(self.data["seed"])
        self.inputs = rng.normal(size=(1, 6, 20)).astype(GLOBAL_NP_FLOAT_PRECISION)
        self.atype = np.array([[0, 0, 1, 1, 1, 1]], dtype=np.int32)
        self.additional_data = {
            "ntypes": 2,
            "dim_descrpt": self.inputs.shape[-1],
            "mixed_types": mixed,
        }
        self.conditions = {}
        if width := self.data.get("numb_fparam"):
            if self.data.get("default_fparam") is None:
                self.conditions["fparam"] = rng.normal(size=(1, width)).astype(
                    GLOBAL_NP_FLOAT_PRECISION
                )
        if width := self.data.get("numb_aparam"):
            self.conditions["aparam"] = rng.normal(size=(1, 6, width)).astype(
                GLOBAL_NP_FLOAT_PRECISION
            )
        if self.embedding_width:
            self.additional_data["embedding_width"] = self.embedding_width
            self.conditions["gr"] = rng.normal(
                size=(1, 6, self.embedding_width, 3)
            ).astype(GLOBAL_NP_FLOAT_PRECISION)

    def evaluate(self, model: Any, asarray: Callable) -> np.ndarray:
        kwargs = {key: asarray(value) for key, value in self.conditions.items()}
        output = model(asarray(self.inputs), asarray(self.atype), **kwargs)
        return to_numpy_array(output[self.output_name])


class EnergyCase(FittingCase):
    output_name = "energy"
    dp_class = fitting.EnergyFittingNet
    torch_class = heads.EnergyFittingNet if INSTALLED_TORCH else None
    args = fitting_args.fitting_ener()


@parameterized_cases(
    (True, {}),
    (True, {"numb_fparam": 1, "default_fparam": [1.0], "atom_ener": [-12345.6, None]}),
    (
        False,
        {
            "precision": "float32",
            "resnet_dt": False,
            "numb_aparam": 1,
            "use_aparam_as_mask": True,
        },
    ),
)
class TestEnergy(EnergyCase, unittest.TestCase):
    """Cover shared and element-specific networks and a partial reference energy."""

    def setUp(self) -> None:
        super().setUp()
        if self.data.get("use_aparam_as_mask"):
            self.conditions["aparam"] = np.array(
                [1, 0, 1, 0, 0, 1], dtype=GLOBAL_NP_FLOAT_PRECISION
            ).reshape(1, 6, 1)


class TestBFloat16Energy(EnergyCase, unittest.TestCase):
    """NumPy supports portable bfloat16 arrays through ml_dtypes."""

    strict_arrays = False
    torch_class = None
    param = (True, {"precision": "bfloat16"})
    rtol = atol = 1e-1


class TestEnergyStat(EnergyCase, unittest.TestCase):
    """Different frame counts contribute to both frame and atom statistics."""

    param = (True, {"numb_fparam": 3, "numb_aparam": 3})

    def fit_input_stats(self, model: Any, asarray: Callable) -> None:
        rng = np.random.default_rng(20240217)
        samples = [
            {
                "fparam": asarray(
                    rng.normal(size=(nf, 3)).astype(GLOBAL_NP_FLOAT_PRECISION)
                ),
                "aparam": asarray(
                    rng.normal(size=(nf, 6, 3)).astype(GLOBAL_NP_FLOAT_PRECISION)
                ),
                "find_fparam": True,
                "find_aparam": True,
            }
            for nf in (2, 3)
        ]
        model.compute_input_stats(samples, protection=1e-2)


@parameterized_cases(
    (True, {"numb_dos": 10}),
    (
        False,
        {
            "precision": "float32",
            "resnet_dt": False,
            "numb_dos": 20,
            "numb_fparam": 1,
            "numb_aparam": 1,
        },
    ),
)
class TestDOS(FittingCase, unittest.TestCase):
    output_name = "dos"
    dp_class = fitting.DOSFittingNet
    torch_class = heads.DOSFittingNet if INSTALLED_TORCH else None
    args = fitting_args.fitting_dos()


@parameterized_cases(
    (True, {"property_name": "foo", "intensive": True, "task_dim": 1}),
    (
        False,
        {
            "precision": "float32",
            "resnet_dt": False,
            "property_name": "foo",
            "intensive": False,
            "task_dim": 3,
            "numb_fparam": 1,
            "numb_aparam": 1,
        },
    ),
)
class TestProperty(FittingCase, unittest.TestCase):
    output_name = "foo"
    dp_class = fitting.PropertyFittingNet
    torch_class = heads.PropertyFittingNet if INSTALLED_TORCH else None
    args = fitting_args.fitting_property()


@parameterized_cases(
    (True, {}),
    (False, {"precision": "float32", "resnet_dt": False}),
)
class TestDipole(FittingCase, unittest.TestCase):
    output_name = "dipole"
    embedding_width = 30
    dp_class = fitting.DipoleFitting
    torch_class = heads.DipoleFitting if INSTALLED_TORCH else None
    args = fitting_args.fitting_dipole()

    def setUp(self) -> None:
        super().setUp()
        if not self.additional_data["mixed_types"]:
            self.additional_data["exclude_types"] = [1]


@parameterized_cases(
    (True, {}),
    (False, {"precision": "float32", "resnet_dt": False}),
)
class TestPolar(FittingCase, unittest.TestCase):
    output_name = "polarizability"
    embedding_width = 30
    float32_tolerance = 1e-3
    dp_class = fitting.PolarFitting
    torch_class = heads.PolarFitting if INSTALLED_TORCH else None
    args = fitting_args.fitting_polar()


@parameterized_cases(
    (
        False,
        {"neuron": [16, 16], "precision": "float64", "activation_function": "silu"},
    ),
    (
        True,
        {
            "neuron": [0],
            "activation_function": "silu",
            "resnet_dt": False,
            "seed": 20251208,
        },
    ),
    (
        True,
        {
            "neuron": [16, 16],
            "activation_function": "silu",
            "resnet_dt": False,
            "seed": 20251208,
            "precision": "float32",
        },
    ),
)
class TestDPA4Energy(FittingCase, unittest.TestCase):
    """Exercise the descriptor-derived and explicitly configured hidden widths."""

    output_name = "energy"
    dp_class = fitting.SeZMEnergyFittingNet
    torch_class = heads.SeZMEnergyFittingNet if INSTALLED_TORCH else None
    args = fitting_args.fitting_sezm_ener()
