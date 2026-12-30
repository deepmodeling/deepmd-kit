# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared fitting inputs for NumPy, Torch and Array API conformance tests."""

from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.env import (
    GLOBAL_NP_FLOAT_PRECISION,
)


class FittingCase:
    """Feed identical descriptor features and optional conditions to each fitting."""

    float32_tolerance = 1e-4
    output_name: str

    def setUp(self) -> None:
        data = self.data
        if data["precision"] == "float32":
            self.rtol = self.atol = self.float32_tolerance
        self.ntypes = 2
        self.inputs = np.ones((1, 6, 20), dtype=GLOBAL_NP_FLOAT_PRECISION)
        self.atype = np.array([[0, 0, 1, 1, 1, 1]], dtype=np.int32)
        self.conditions = {}
        if data.get("numb_fparam") and data.get("default_fparam") is None:
            self.conditions["fparam"] = -np.ones((1,), dtype=GLOBAL_NP_FLOAT_PRECISION)
        if data.get("numb_aparam"):
            self.conditions["aparam"] = np.zeros(
                (6, 1), dtype=GLOBAL_NP_FLOAT_PRECISION
            )
        if "embedding_width" in self.additional_data:
            self.conditions["gr"] = np.ones(
                (1, 6, 30, 3), dtype=GLOBAL_NP_FLOAT_PRECISION
            )

    def evaluate(self, model: Any, asarray: Callable) -> np.ndarray:
        kwargs = {key: asarray(value) for key, value in self.conditions.items()}
        output = model(asarray(self.inputs), asarray(self.atype), **kwargs)
        return to_numpy_array(output[self.output_name])
