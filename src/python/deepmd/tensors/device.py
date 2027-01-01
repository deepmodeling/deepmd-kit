# SPDX-License-Identifier: LGPL-3.0-or-later
"""Resolve explicit and process-default execution devices."""

from __future__ import (
    annotations,
)

import os
from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    import torch


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve and validate a live execution device.

    An explicit API request for ``cuda`` uses PyTorch's current device.
    With no argument, ``DEVICE`` selects the process default and an
    unindexed CUDA device uses ``LOCAL_RANK``. Automatic selection considers
    CUDA and CPU only. MPS requires an explicit request and has one device.
    """
    import torch

    requested = os.environ.get("DEVICE") if device is None else str(device)
    if requested in ("cpu", "cpu:0"):
        return torch.device("cpu")
    if requested in ("mps", "mps:0"):
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                f"Requested device {requested!r} is unavailable. "
                "MPS requires a compatible PyTorch build on Apple Silicon."
            )
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "", "0"):
            raise RuntimeError(
                "Unset PYTORCH_ENABLE_MPS_FALLBACK before starting Python to "
                "prevent unsupported MPS operations from running on the CPU."
            )
        return torch.device("mps", 0)

    index = None
    if requested is not None and requested != "cuda":
        # Parse before constructing torch.device, which narrows the index.
        kind, _, ordinal = requested.partition(":")
        if kind != "cuda" or not ordinal.isdecimal():
            raise ValueError(
                f"Expected 'cpu', 'cuda', 'cuda:N', 'mps' or 'mps:0', got {requested!r}."
            )
        index = int(ordinal)

    if not torch.cuda.is_available():
        if requested is None:
            return torch.device("cpu")
        raise RuntimeError(
            f"Requested device {requested!r} is unavailable. "
            "PyTorch has no visible CUDA device."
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


def require_dtype(device: torch.device, dtype: torch.dtype, operation: str) -> None:
    """Check storage and conversion support before dispatching an operation.

    Individual operators and their derivatives can impose further restrictions
    at execution time.
    """
    if device.type != "mps":
        return

    import torch

    if dtype not in torch.accelerator.get_device_capability(device)["supported_dtypes"]:
        raise ValueError(
            f"{operation} requires {dtype}, which MPS does not support. Use the CPU."
        )


@cache
def default_device() -> torch.device:
    """Resolve the process default once, at the first tensor allocation."""
    return resolve_device()


# A forked worker may receive a different rank before its first allocation.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=default_device.cache_clear)
