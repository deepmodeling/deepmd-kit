# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.array_api import (
    NativeOP,
    to_numpy_array,
)


class ModuleTest:
    """Exercise original and restored modules on the same NumPy inputs."""

    module: NativeOP
    convert_to_numpy = staticmethod(to_numpy_array)

    @staticmethod
    def convert_from_numpy(value: np.ndarray) -> np.ndarray:
        return value

    @staticmethod
    def forward_wrapper(module: NativeOP) -> Callable[..., Any]:
        return module

    def assert_round_trip(
        self, *args: Any, restored: NativeOP | None = None, **kwargs: Any
    ) -> Any:
        """Compare the complete predictions before and after serialization."""
        expected = deepcopy(self.forward_wrapper(self.module)(*args, **kwargs))
        if restored is None:
            restored = self.module.deserialize(deepcopy(self.module.serialize()))
        actual = self.forward_wrapper(restored)(*args, **kwargs)
        self._assert_predictions(expected, actual)
        return expected

    def _assert_predictions(
        self,
        expected: dict | tuple,
        actual: dict | tuple,
        atol: float = 0.0,
    ) -> None:
        if isinstance(expected, tuple):
            self.assertIsInstance(actual, tuple)
            expected, actual = dict(enumerate(expected)), dict(enumerate(actual))
        self.assertEqual(expected.keys(), actual.keys())
        for key, value in expected.items():
            if value is None:
                self.assertIsNone(actual[key])
            else:
                self.assertTrue(np.isfinite(value).all(), key)
                np.testing.assert_allclose(
                    value,
                    actual[key],
                    atol=atol,
                    equal_nan=False,
                    strict=True,
                    err_msg=str(key),
                )


class ModelMetadata:
    """Keep the original and restored models for all checks of one configuration."""

    expected_type_map: list[str]
    expected_rcut: float
    expected_dim_fparam: int
    expected_dim_aparam: int
    expected_sel_type: list[int]
    expected_aparam_nall: bool
    """Whether atomic parameters include ghost atoms."""
    expected_sel: list[int]
    expected_has_message_passing: bool

    @classmethod
    def prepare_models(cls, model: NativeOP) -> None:
        cls.module = model
        cls.restored = model.deserialize(deepcopy(model.serialize()))

    @classmethod
    def tearDownClass(cls) -> None:
        del cls.module, cls.restored

    def assert_metadata(self, module: NativeOP) -> None:
        self.assertEqual(module.get_type_map(), self.expected_type_map)
        self.assertAlmostEqual(module.get_rcut(), self.expected_rcut)
        self.assertEqual(module.get_dim_fparam(), self.expected_dim_fparam)
        self.assertEqual(module.get_dim_aparam(), self.expected_dim_aparam)
        self.assertEqual(module.get_sel_type(), self.expected_sel_type)
        self.assertEqual(module.is_aparam_nall(), self.expected_aparam_nall)
        self.assertEqual(module.get_nnei(), sum(self.expected_sel))
        self.assertEqual(module.get_ntypes(), len(self.expected_type_map))
        self.assertEqual(
            module.has_message_passing(), self.expected_has_message_passing
        )
