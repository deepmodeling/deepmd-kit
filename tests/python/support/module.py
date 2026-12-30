# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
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
        if restored is None:
            restored = self.module.deserialize(self.module.serialize())
        expected, actual = (
            self.forward_wrapper(module)(*args, **kwargs)
            for module in (self.module, restored)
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
        cls.restored = model.deserialize(model.serialize())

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
