# SPDX-License-Identifier: LGPL-3.0-or-later
"""Vendor-specific kernel support."""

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
