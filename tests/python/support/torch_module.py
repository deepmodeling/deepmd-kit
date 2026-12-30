# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np
import torch

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.execution.descriptors.dpa4 import (
    DescrptDPA4,
)
from deepmd.execution.runtime import (
    env,
)
from deepmd.execution.runtime.tensor import (
    to_torch_tensor,
)

from ...cases.models.dpa4 import (
    jitter_zero_arrays,
)
from .module import (
    ModuleTest,
)


def message_sensitive_descriptor(
    descriptor: DescrptDPA4, seed: int = 99
) -> DescrptDPA4:
    """Perturb zero-initialized residuals so predictions respond to neighbor edges."""
    device = next(descriptor.parameters()).device
    data = jitter_zero_arrays(descriptor.serialize(), np.random.default_rng(seed))
    return DescrptDPA4.deserialize(data).to(device).train(descriptor.training)


def _numpy_call(method: Callable[..., Any], device: torch.device) -> Callable[..., Any]:
    """Run a Torch prediction on the specified device using NumPy fixtures."""

    def tensor(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return to_torch_tensor(value, device=device)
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
    def forward_wrapper_cpu_ref(module: torch.nn.Module) -> Callable[..., Any]:
        return _numpy_call(module.cpu(), torch.device("cpu"))
