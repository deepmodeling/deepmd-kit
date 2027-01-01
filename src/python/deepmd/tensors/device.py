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
