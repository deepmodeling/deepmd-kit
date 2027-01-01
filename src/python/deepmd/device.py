# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transfer typed arrays to model and execution devices."""

from __future__ import (
    annotations,
)

import os
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    overload,
)

import ml_dtypes
import numpy as np

from deepmd.dpmodel.array_api import (
    torch_host_array,
)
from deepmd.dpmodel.precision import (
    RESERVED_PRECISION_DICT,
    get_xp_precision,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import torch


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve and validate a live execution device.

    An explicit API request for ``cuda`` uses PyTorch's current device.
    With no argument, ``DEVICE`` selects the process default and an
    unindexed GPU uses ``LOCAL_RANK``. Only an unset ``DEVICE`` permits
    automatic CPU selection when no GPU is available.
    """
    import torch

    requested = os.environ.get("DEVICE") if device is None else str(device)
    if requested in ("cpu", "cpu:0"):
        return torch.device("cpu")

    index = None
    if requested is not None and requested != "cuda":
        # Parse before constructing torch.device, which narrows the index.
        kind, _, ordinal = requested.partition(":")
        if kind != "cuda" or not ordinal.isdecimal():
            raise ValueError(
                f"Expected device 'cpu', 'cuda' or 'cuda:N', got {requested!r}."
            )
        index = int(ordinal)

    if not torch.cuda.is_available():
        if requested is None:
            return torch.device("cpu")
        raise RuntimeError(
            f"Requested device {requested!r} is unavailable. "
            "PyTorch has no visible CUDA or ROCm device."
        )
    if index is None:
        index = (
            int(os.environ.get("LOCAL_RANK", "0"))
            if device is None
            else torch.cuda.current_device()
        )
    count = torch.cuda.device_count()
    if not 0 <= index < count:
        raise RuntimeError(
            f"Requested device cuda:{index} is unavailable. "
            f"Visible GPU count is {count}."
        )
    return torch.device("cuda", index)


@cache
def default_device() -> torch.device:
    """Resolve the process default once, at the first tensor allocation."""
    return resolve_device()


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
