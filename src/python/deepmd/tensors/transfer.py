# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer typed arrays to model and execution devices."""

from __future__ import (
    annotations,
)

from itertools import (
    chain,
)
from typing import (
    TYPE_CHECKING,
    overload,
)

import ml_dtypes
import numpy as np

from deepmd.dpmodel.definition.precision import (
    RESERVED_PRECISION_DICT,
    get_xp_precision,
)
from deepmd.tensors.array_api import (
    torch_host_array,
)
from deepmd.tensors.device import (
    default_device,
    require_dtype,
    resolve_device,
)

if TYPE_CHECKING:
    import torch


def require_state_dtypes(module: torch.nn.Module, device: torch.device) -> None:
    """Validate every parameter and buffer before transferring any state."""
    if device.type == "mps":
        for name, tensor in chain(module.named_parameters(), module.named_buffers()):
            require_dtype(device, tensor.dtype, f"Model tensor {name!r}")


def _transfer_device(device: torch.device | str) -> torch.device:
    if isinstance(device, str):
        if device.startswith("mps"):
            return resolve_device(device)
        import torch

        return torch.device(device)
    return resolve_device(device) if device.type == "mps" else device


def host_tensor(
    value: np.ndarray, *, dtype: torch.dtype | None = None, device: torch.device | str
) -> torch.Tensor:
    """Bind a NumPy view to Torch, sharing compatible host storage."""
    import torch

    array = torch_host_array(value)
    device = _transfer_device(device)
    if device.type == "mps":
        require_dtype(
            device, dtype or getattr(torch, array.dtype.name), "Host transfer"
        )
    return torch.as_tensor(array, dtype=dtype, device=device)


@overload
def to_torch_tensor(
    value: np.ndarray, *, device: torch.device | str | None = None
) -> torch.Tensor: ...


@overload
def to_torch_tensor(
    value: None, *, device: torch.device | str | None = None
) -> None: ...


def to_torch_tensor(
    value: np.ndarray | None,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor | None:
    """Copy arrays into independently owned tensors with the declared precision."""
    import torch

    if value is None:
        return None
    if not isinstance(value, np.ndarray):
        raise TypeError(f"Expected a NumPy array or None, got {type(value).__name__}.")
    name = RESERVED_PRECISION_DICT.get(value.dtype.type)
    if name is None:
        raise ValueError(f"unknown precision {value.dtype}")
    prec = get_xp_precision(torch, name)
    value = torch_host_array(value)
    if value.dtype == ml_dtypes.bfloat16:
        # https://github.com/pytorch/pytorch/issues/109873
        value = value.astype(np.float32)
    target = default_device() if device is None else _transfer_device(device)
    require_dtype(target, prec, "Array transfer")
    return torch.tensor(value, dtype=prec, device=target)
