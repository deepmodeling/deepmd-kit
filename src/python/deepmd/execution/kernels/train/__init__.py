# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tensor layout requirements for multi-tensor training kernels."""

import torch


def dense_cuda(tensor: torch.Tensor, device: torch.device) -> bool:
    """Check that a typed pointer describes every logical element in order."""
    return (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.device == device
        and tensor.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and tensor.is_contiguous()
        and not tensor.is_neg()
    )
