# SPDX-License-Identifier: LGPL-3.0-or-later
"""Parameter registration and named state of learned components."""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from itertools import (
    chain,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
import numpy as np

from deepmd.tensors.array_api import (
    to_numpy_array,
    xp_asarray_nodetach,
)
from deepmd.tensors.device import (
    default_device,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch

    from deepmd.tensors.array_api import (
        NativeOP,
    )


_placement: ContextVar[torch.device | None] = ContextVar(
    "parameter_device", default=None
)


def parameter_device() -> torch.device:
    """Return the device for initial model state in this context."""
    device = _placement.get()
    return default_device() if device is None else device


@contextmanager
def parameter_placement(device: torch.device) -> Iterator[None]:
    """Place model state on the selected device, including CPU tracing snapshots."""
    token = _placement.set(device)
    try:
        yield
    finally:
        _placement.reset(token)


def state_tensor(
    owner: torch.nn.Module, value: Any, name: str = ""
) -> torch.Tensor | None:
    """Keep live tensors and place newly loaded arrays with the resident state."""
    import torch

    if value is None or isinstance(value, torch.Tensor):
        return value
    existing = owner._buffers.get(name)
    if existing is None:
        existing = owner._parameters.get(name)
    if existing is None:
        existing = next(chain(owner.parameters(), owner.buffers()), None)
    device = parameter_device() if existing is None else existing.device
    return to_torch_tensor(np.asarray(value), device=device)


def parameter(
    owner: torch.nn.Module,
    value: Any,
    *,
    trainable: bool = True,
    name: str = "",
) -> torch.nn.Parameter | None:
    """Register an initial value or reuse a parameter shared by identity."""
    import torch

    if value is None or isinstance(value, torch.nn.Parameter):
        return value
    return torch.nn.Parameter(state_tensor(owner, value, name), requires_grad=trainable)


def variables_with_prefix(
    variables: dict[str, np.ndarray], prefix: str
) -> dict[str, np.ndarray]:
    """Extract a child module's variables relative to its checkpoint prefix."""
    return {
        key[len(prefix) :]: value
        for key, value in variables.items()
        if key.startswith(prefix)
    }


def serialize_parameters(module: NativeOP | torch.nn.Module) -> dict[str, np.ndarray]:
    """Collect the active learned arrays using their optimizer names."""
    return {
        name: to_numpy_array(value)
        for name in module.parameter_names
        if (value := getattr(module, name)) is not None
    }


def restore_parameters(
    module: NativeOP | torch.nn.Module, values: dict[str, Any]
) -> None:
    """Require a complete set of learned arrays with the declared shapes."""
    import torch

    names = {k for k in module.parameter_names if getattr(module, k) is not None}
    owner = type(module).__name__
    if set(values) != names:
        raise ValueError(
            f"Invalid parameters for {owner}: missing {sorted(names - values.keys())}, "
            f"unexpected {sorted(values.keys() - names)}."
        )
    for name, value in values.items():
        shape = tuple(getattr(module, name).shape)
        if np.shape(value) != shape:
            raise ValueError(
                f"Invalid shape for {owner}.{name}: expected {shape}, got {np.shape(value)}."
            )
        target = getattr(module, name)
        with torch.no_grad():
            target[...] = xp_asarray_nodetach(
                array_api_compat.array_namespace(target),
                value,
                dtype=target.dtype,
                device=array_api_compat.device(target),
            )
