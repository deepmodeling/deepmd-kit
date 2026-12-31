# SPDX-License-Identifier: LGPL-3.0-or-later
"""Storage requirements of optimizer slots at a checkpoint boundary."""

from typing import (
    Any,
)

import torch


def validate_moments(
    parameter: torch.Tensor, slot: int | str, values: dict[str, Any]
) -> None:
    """Check moment shapes before replacing any live optimizer state."""
    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
        if name not in values:
            continue
        value = values[name]
        if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
            raise ValueError(
                f"Invalid optimizer {name} for slot {slot!r}. "
                f"Expected a tensor of shape {tuple(parameter.shape)}, "
                f"got {getattr(value, 'shape', type(value))}."
            )


def load_local_state(
    optimizer: torch.optim.Optimizer, checkpoint: dict[str, Any]
) -> None:
    """Give each optimizer exclusive ownership of its local mutable tensors."""
    optimizer.load_state_dict(checkpoint)
    # A device or dtype transfer already creates independent storage. On
    # the same device PyTorch can retain the source moments and step counter.
    for live, saved in zip(
        optimizer.param_groups, checkpoint["param_groups"], strict=True
    ):
        for param, slot in zip(live["params"], saved["params"], strict=True):
            source = checkpoint["state"].get(slot, {})
            values = optimizer.state.get(param, {})
            for key, value in values.items():
                if isinstance(value, torch.Tensor) and value is source.get(key):
                    values[key] = value.clone()
