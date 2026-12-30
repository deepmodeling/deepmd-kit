# SPDX-License-Identifier: LGPL-3.0-or-later
"""Register independently selectable unittest variants."""

import itertools
import re
import sys
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)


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
