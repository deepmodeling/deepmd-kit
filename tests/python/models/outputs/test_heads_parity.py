# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check portable models, predictions and statistics for each ordinary fitting head."""

import unittest

from deepmd.config.arguments.model import (
    model_args,
)
from deepmd.dpmodel.model import DPModel as DPModelDP

from ...support.model_parity import (
    ModelTest,
    StandardModelAPITest,
    StandardModelStatTest,
    standard_model_config,
)
from ...support.parameterized import (
    parameterized,
    parameterized_cases,
)
from ...support.serialization import (
    INSTALLED_TORCH,
)

if INSTALLED_TORCH:
    from deepmd.execution.bindings.models import DPModel as DPModelTorch
else:
    DPModelTorch = None


# The public field names may differ from the fitted quantity.
# Each case specifies the fitting, quantity, width, fields, gradients and tolerance.
HEADS = {
    "dipole": (
        {"type": "dipole"},
        "dipole",
        3,
        ("global_dipole", "dipole"),
        True,
        1e-8,
    ),
    "dos": (
        {"type": "dos", "numb_dos": 2},
        "dos",
        2,
        ("dos", "atom_dos"),
        False,
        1e-10,
    ),
    "polar": (
        {"type": "polar"},
        "polarizability",
        9,
        ("global_polar", "polar"),
        False,
        1e-8,
    ),
    "property": (
        {"type": "property", "property_name": "foo"},
        "foo",
        1,
        ("foo", "atom_foo"),
        False,
        1e-10,
    ),
}


class _Head:
    torch_class = DPModelTorch

    def setUp(self) -> None:
        name, *self.param = self.param
        (
            self.fitting,
            self.output_name,
            self.output_size,
            self.output_keys,
            self.has_grad,
            self.atol,
        ) = HEADS[name]
        super().setUp()


@parameterized(tuple(HEADS))
class TestHead(_Head, ModelTest, unittest.TestCase):
    dp_class = DPModelDP
    args = model_args()

    @property
    def data(self) -> dict:
        return standard_model_config({"numb_fparam": 0, **self.fitting})


@parameterized(tuple(HEADS))
@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestHeadAPIs(_Head, StandardModelAPITest, unittest.TestCase):
    """Compare metadata, type maps and atomic predictions."""


@parameterized_cases(
    ("dipole", [], [], True),
    ("dos", [], [1], False),
    ("polar", [[0, 1]], [], False),
    ("property", [[0, 1]], [1], True),
)
@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestHeadStats(_Head, StandardModelStatTest, unittest.TestCase):
    """Check DPA3 statistics with explicit and default frame parameters."""
