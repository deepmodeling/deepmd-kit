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

from deepmd.tensors.device import (
    default_device,
    require_dtype,
    resolve_device,
)
from deepmd.tensors.dtypes import (
    NUMPY_NAMES,
    native_dtype,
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


def torch_host_view(value: np.ndarray) -> torch.Tensor:
    """Prepare a NumPy view for borrowing by PyTorch.

    Torch strides count elements. A C-contiguous NumPy view can still have
    a negative or unaligned byte stride on a singleton or empty axis.
    Flattening and restoring the shape normalizes these strides without
    copying a contiguous buffer.
    """
    import torch

    array = np.asarray(value)
    if not array.dtype.isnative or not array.flags.writeable:
        array = array.astype(array.dtype.newbyteorder("="), order="C")
    elif any(stride < 0 or stride % array.itemsize for stride in array.strides):
        array = array.ravel().reshape(array.shape)
    if array.dtype == ml_dtypes.bfloat16:
        # Torch cannot import ml_dtypes directly. Borrow the same 16-bit words
        # and restore the floating type without a numerical conversion.
        return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def host_tensor(
    value: np.ndarray, *, dtype: torch.dtype | None = None, device: torch.device | str
) -> torch.Tensor:
    """Bind a NumPy view to Torch, sharing compatible host storage."""
    view = torch_host_view(value)
    device = _transfer_device(device)
    if device.type == "mps":
        require_dtype(device, dtype or view.dtype, "Host transfer")
    return view.to(device=device, dtype=dtype)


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
    name = NUMPY_NAMES.get(value.dtype.type)
    if name is None:
        raise ValueError(f"unknown precision {value.dtype}")
    prec = native_dtype(torch, name)
    target = default_device() if device is None else _transfer_device(device)
    require_dtype(target, prec, "Array transfer")
    return torch_host_view(value).to(device=target, dtype=prec, copy=True)
