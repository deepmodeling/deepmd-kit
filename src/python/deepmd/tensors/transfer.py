# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer typed arrays to model and execution devices."""

from __future__ import (
    annotations,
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
)

if TYPE_CHECKING:
    import torch


def host_tensor(
    value: np.ndarray, *, dtype: torch.dtype | None = None, device: torch.device | str
) -> torch.Tensor:
    """Bind a NumPy view to Torch, sharing compatible host storage."""
    import torch

    array = torch_host_array(value)
    return torch.as_tensor(array, dtype=dtype, device=device)


@overload
def to_torch_tensor(
    value: np.ndarray, *, device: torch.device | None = None
) -> torch.Tensor: ...


@overload
def to_torch_tensor(value: None, *, device: torch.device | None = None) -> None: ...


def to_torch_tensor(
    value: np.ndarray | None,
    *,
    device: torch.device | None = None,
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
    return torch.tensor(
        value, dtype=prec, device=device if device is not None else default_device()
    )
