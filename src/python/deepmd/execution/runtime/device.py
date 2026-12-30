# SPDX-License-Identifier: LGPL-3.0-or-later
"""PyTorch execution devices and target-specific kernel support."""

import os

import torch


def is_nvidia(device: torch.device | str) -> bool:
    """Identify an NVIDIA target without probing a GPU during tracing.

    PyTorch uses the CUDA device type and dispatch key for ROCm as well.
    The target and PyTorch build identify the vendor independently of the
    example tensors, visible devices and registered operators.
    """
    if isinstance(device, str):
        device = torch.device(device)
    return (
        device.type == "cuda"
        and torch.version.cuda is not None
        and torch.version.hip is None
    )


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve and validate a live execution device.

    An explicit API request for ``cuda`` uses PyTorch's current device.
    With no argument, ``DEVICE`` selects the process default and an
    unindexed GPU uses ``LOCAL_RANK``. Only an unset ``DEVICE`` permits
    automatic CPU selection when no GPU is available.
    """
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
