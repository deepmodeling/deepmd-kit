# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.common import (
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

    @staticmethod
    def lower_wrapper(module: NativeOP) -> Callable[..., Any]:
        return module.call_lower

    @property
    def modules_to_test(self) -> tuple[NativeOP, NativeOP]:
        # Class fixtures share both instances. Per-test fixtures may replace
        # the module before evaluation, for example to inject random biases.
        owner = self if "module" in vars(self) else type(self)
        if not hasattr(owner, "_restored"):
            owner._restored = self.module.deserialize(self.module.serialize())
        return self.module, owner._restored

    def assert_round_trip(self, *args: np.ndarray, **kwargs: np.ndarray | None) -> Any:
        """Compare the complete predictions before and after serialization."""
        expected, actual = (
            self.forward_wrapper(module)(*args, **kwargs)
            for module in self.modules_to_test
        )
        if isinstance(expected, tuple):
            self._assert_predictions(dict(enumerate(expected)), dict(enumerate(actual)))
        else:
            self._assert_predictions(expected, actual)
        return expected

    def _assert_predictions(
        self,
        expected: dict,
        actual: dict,
        atol: float = 0.0,
    ) -> None:
        self.assertEqual(expected.keys(), actual.keys())
        for key, value in expected.items():
            if value is None:
                self.assertIsNone(actual[key])
            else:
                np.testing.assert_allclose(
                    value, actual[key], atol=atol, equal_nan=False, err_msg=str(key)
                )

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "module"):
            del cls.module
        if hasattr(cls, "_restored"):
            del cls._restored
