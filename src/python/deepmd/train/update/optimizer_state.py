# SPDX-License-Identifier: LGPL-3.0-or-later
"""Storage requirements of optimizer slots at a checkpoint boundary."""

import math
from typing import (
    Any,
)

import torch


def checkpoint_scalar(value: Any, label: str) -> float:
    """Read a finite real scalar at the checkpoint boundary."""
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        value = value.item()
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite scalar for {label}, got {value!r}")
    return float(value)


def check_finite_updates(
    model: dict[str, Any],
    parameters: list[tuple[list[str], bool]],
    optimizer: dict[str, Any] | None,
    shadows: dict[str, torch.Tensor],
) -> None:
    """Check trainable weights, EMA shadows and update state at publication.

    Model buffers can contain infinite sentinels. A full snapshot can combine
    device weights, host moments and scalar counters on either device.
    """
    weights = [model[names[0]] for names, trainable in parameters if trainable]
    weights.extend(dict.fromkeys(shadows.values()))
    if optimizer is not None:
        for record in (*optimizer["state"].values(), *optimizer["param_groups"]):
            weights.extend(v for v in record.values() if isinstance(v, torch.Tensor))
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    for value in weights:
        if value.numel() and value.is_floating_point():
            by_device.setdefault(value.device, []).append(value)
    for tensors in by_device.values():
        maxima = torch._foreach_norm(tensors, float("inf"))
        if not torch.isfinite(torch.stack(maxima)).all():
            raise RuntimeError(
                "Non-finite weight or optimizer state. Cannot save checkpoint. "
                "Check the learning rate, gradient_max_norm and training precision."
            )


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
    isolate_shared_state(optimizer, checkpoint)


def isolate_shared_state(
    optimizer: torch.optim.Optimizer, checkpoint: dict[str, Any]
) -> None:
    """Detach mutable slots retained by local and distributed checkpoint loaders."""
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
