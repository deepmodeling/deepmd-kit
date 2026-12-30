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
from dargs import (
    Argument,
)

INSTALLED_TORCH = find_spec("torch") is not None
INSTALLED_ARRAY_API_STRICT = find_spec("array_api_strict") is not None


class PortableRecordTest:
    """Check reconstruction of a portable model and all predicted outputs."""

    data: ClassVar[dict]
    additional_data: ClassVar[dict] = {}
    dp_class: ClassVar[type]
    torch_class: ClassVar[type | None]
    strict_arrays = True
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

    def eval_torch(self, model: Any) -> Any:
        from deepmd.execution.runtime.tensor import (
            to_torch_tensor,
        )

        return self.evaluate(model, to_torch_tensor)

    def test_portable_record(self) -> None:
        """Compare readers on one set of weights, including fitted input statistics."""
        source = self.init_model(self.dp_class)
        expected = self.eval_dp(source)
        record = source.serialize()
        restored = self.dp_class.deserialize(deepcopy(record))
        self._compare(expected, self.eval_dp(restored))
        np.testing.assert_equal(record, restored.serialize())

        if self.strict_arrays and INSTALLED_ARRAY_API_STRICT:
            import array_api_strict

            from .strict_arrays import (
                convert_array_api_strict_value,
            )

            # Convert only the restored instance. The reference remains a NumPy
            # calculation, including for modules that infer the namespace from weights.
            strict = convert_array_api_strict_value(restored)
            self._compare(expected, self.evaluate(strict, array_api_strict.asarray))

        if INSTALLED_TORCH and self.torch_class is not None:
            tensor_model = self.torch_class.deserialize(deepcopy(record))
            np.testing.assert_equal(record, tensor_model.serialize())
            actual = self.eval_torch(tensor_model)
            self._compare(self.extract_ret(expected), self.extract_ret(actual))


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
