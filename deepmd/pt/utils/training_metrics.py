# SPDX-License-Identifier: LGPL-3.0-or-later
"""Distributed training metrics for PyTorch trainers."""

from typing import (
    Any,
)

import torch
import torch.distributed as dist


def reduce_metric_sums(values: list[Any]) -> list[float]:
    """Sum a fixed layout, including zero entries for unsampled tasks."""
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if dist.get_backend() == "nccl"
        else torch.device("cpu")
    )
    packed = torch.stack(
        [
            torch.as_tensor(v, dtype=torch.float64, device=device).reshape(())
            for v in values
        ]
    )
    dist.all_reduce(packed)
    return packed.tolist()
