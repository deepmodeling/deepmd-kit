# SPDX-License-Identifier: LGPL-3.0-or-later
"""Portable model records and array execution checks."""

import itertools
import re
import sys
from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
)
from importlib.util import (
    find_spec,
)
from typing import (
    Any,
    ClassVar,
)

import numpy as np
import pytest
from dargs import (
    Argument,
)

INSTALLED_TORCH = find_spec("torch") is not None
INSTALLED_ARRAY_API_STRICT = find_spec("array_api_strict") is not None


class NumPyTest:
    """Check reconstruction of a portable model and all predicted outputs."""

    data: ClassVar[dict]
    additional_data: ClassVar[dict] = {}
    dp_class: ClassVar[type]
    args: ClassVar[Argument | list[Argument] | None] = None
    rtol = 1e-10
    atol = 1e-10

    def eval_dp(self, model: Any) -> Any:
        return self.evaluate(model, np.asarray)

    def init_model(self, cls: type) -> Any:
        data = self.data
        if self.args is not None:
            base = self.args
            if isinstance(base, list):
                base = Argument("arg", dict, sub_fields=base)
            data = base.normalize_value(data, trim_pattern="_*")
            base.check_value(data, strict=True)
        return self.pass_data_to_cls(cls, data)

    def pass_data_to_cls(self, cls: type, data: dict) -> Any:
        return cls(**data, **self.additional_data)

    def _compare(self, expected: Any, actual: Any) -> None:
        """Preserve the shape and dtype of each output, including optional terms."""
        if isinstance(expected, dict):
            self.assertEqual(expected.keys(), actual.keys())
            for key, value in expected.items():
                with self.subTest(output=key):
                    self._compare(value, actual[key])
        elif isinstance(expected, (tuple, list)):
            for left, right in zip(expected, actual, strict=True):
                self._compare(left, right)
        elif isinstance(expected, (np.ndarray, np.generic)):
            self.assertEqual(expected.dtype, actual.dtype)
            self.assertEqual(expected.shape, actual.shape)
            np.testing.assert_allclose(expected, actual, rtol=self.rtol, atol=self.atol)
        else:
            self.assertEqual(expected, actual)

    def extract_ret(self, ret: Any) -> Any:
        return ret

    def _reference_outputs(self, cls: type, evaluate: Callable) -> tuple[Any, Any]:
        """Evaluate a NumPy model and the target with identical portable state."""
        model = self.init_model(self.dp_class)
        expected = self.eval_dp(model)
        record = model.serialize()
        target = cls.deserialize(deepcopy(record))
        np.testing.assert_equal(record, target.serialize())
        return expected, evaluate(target)

    def _check_round_trip(self, cls: type, evaluate: Callable) -> None:
        model = self.init_model(cls)
        expected = evaluate(model)
        record = model.serialize()
        restored = cls.deserialize(deepcopy(record))
        actual = evaluate(restored)
        np.testing.assert_equal(record, restored.serialize())
        self._compare(expected, actual)

    def test_numpy_round_trip(self) -> None:
        self._check_round_trip(self.dp_class, self.eval_dp)


class CommonTest(NumPyTest):
    """Compare NumPy and PyTorch on the same portable weights."""

    torch_class: ClassVar[type]

    def eval_torch(self, model: Any) -> Any:
        from deepmd.execution.runtime.tensor import (
            to_torch_tensor,
        )

        return self.evaluate(model, to_torch_tensor)

    if INSTALLED_TORCH:

        def test_torch_from_numpy(self) -> None:
            expected, actual = self._reference_outputs(
                self.torch_class, self.eval_torch
            )
            self._compare(self.extract_ret(expected), self.extract_ret(actual))

        @pytest.mark.cpu_ci
        def test_torch_round_trip(self) -> None:
            self._check_round_trip(self.torch_class, self.eval_torch)


class ArrayAPITest(CommonTest):
    """Check the Array API contract with strict arrays."""

    def eval_array_api_strict(self, model: Any) -> Any:
        import array_api_strict

        from ..array_api_strict.common import (
            convert_array_api_strict_value,
        )

        return self.evaluate(
            convert_array_api_strict_value(model), array_api_strict.asarray
        )

    if INSTALLED_ARRAY_API_STRICT:

        def test_strict_from_numpy(self) -> None:
            expected, actual = self._reference_outputs(
                self.dp_class, self.eval_array_api_strict
            )
            self._compare(expected, actual)

        @pytest.mark.cpu_ci
        def test_strict_round_trip(self) -> None:
            self._check_round_trip(self.dp_class, self.eval_array_api_strict)


def _parameter_name(value: Any) -> str:
    """Give nested fixtures a stable name independent of function addresses."""
    if isinstance(value, (tuple, list)):
        return "_".join(filter(None, map(_parameter_name, value))) or "empty"
    if isinstance(value, dict):
        return "_".join(map(_parameter_name, value.items()))
    name = getattr(value, "__name__", None) or str(value)
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_") or "empty"


def parameterized(*attrs: tuple) -> Callable:
    """Generate a test class for each combination of parameters."""
    return parameterized_cases(*itertools.product(*attrs))


def parameterized_cases(*cases: tuple) -> Callable:
    """Register one independently selectable unittest class per case."""
    if not cases:
        raise ValueError("parameterized_cases requires at least one case tuple")

    def decorator(base_class: type) -> type:
        namespace = vars(sys.modules[base_class.__module__])
        for case in cases:
            base_name = f"{base_class.__name__}_{_parameter_name(case)}"
            name = base_name
            suffix = 1
            while name in namespace:
                name = f"{base_name}_{suffix}"
                suffix += 1
            namespace[name] = type(
                name,
                (base_class,),
                {"__module__": base_class.__module__, "param": case},
            )
        # Only the parameterized subclasses participate in discovery.
        return object

    return decorator
