# SPDX-License-Identifier: LGPL-3.0-or-later
"""Distributed training metrics for PyTorch trainers."""

from typing import (
    Any,
)

import torch
import torch.distributed as dist


def reduce_metric_sums(values: list[Any], device: torch.device) -> list[float]:
    """Sum a fixed layout, including zero entries for unsampled tasks."""
    packed = torch.stack(
        [
            torch.as_tensor(v, dtype=torch.float64, device=device).reshape(())
            for v in values
        ]
    )
    dist.all_reduce(packed)
    return packed.tolist()
