# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.pt_expt.runtime import (
    env,
)
from deepmd.pt_expt.runtime.tensor import (
    to_torch_tensor,
)

from ..common.module import (
    ModuleTest,
)


def _numpy_call(method: Callable[..., Any], device: torch.device) -> Callable[..., Any]:
    """Run a Torch prediction on the specified device using NumPy fixtures."""

    def tensor(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return torch.tensor(value, device=device)
        return value

    def call(*args: Any, **kwargs: Any) -> Any:
        result = method(
            *(tensor(arg) for arg in args),
            **{name: tensor(value) for name, value in kwargs.items()},
        )
        if isinstance(result, tuple):
            return tuple(to_numpy_array(value) for value in result)
        if isinstance(result, dict):
            return {name: to_numpy_array(value) for name, value in result.items()}
        return to_numpy_array(result)

    return call


class TorchModuleTest(ModuleTest):
    """Apply the same physical checks to Torch predictions."""

    convert_from_numpy = staticmethod(to_torch_tensor)

    @staticmethod
    def forward_wrapper(module: torch.nn.Module) -> Callable[..., Any]:
        return _numpy_call(module, env.DEVICE)

    @staticmethod
    def lower_wrapper(module: torch.nn.Module) -> Callable[..., Any]:
        return _numpy_call(module.forward_lower, env.DEVICE)

    @staticmethod
    def forward_wrapper_cpu_ref(module: torch.nn.Module) -> Callable[..., Any]:
        return _numpy_call(module.cpu(), torch.device("cpu"))
