# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validate optimizer slots at update and checkpoint boundaries."""

import math
from typing import (
    Any,
)

import torch
import torch.distributed as dist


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
    for invalid in _nonfinite_flags(weights):
        if invalid:
            raise RuntimeError(
                "Non-finite weight or optimizer state. Cannot save checkpoint. "
                "Check the learning rate, gradient_max_norm and training precision."
            )


def _nonfinite_flags(weights: list[torch.Tensor]) -> list[torch.Tensor]:
    """Reduce the floating state to one boolean flag per device."""
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    for value in weights:
        if value.numel() and value.is_floating_point():
            by_device.setdefault(value.device, []).append(value)
    flags = []
    for group in by_device.values():
        # Non-capturable Adam keeps scalar clocks on the host. Their
        # values already represent the maxima of their individual slots.
        peaks = (
            group
            if all(v.ndim == 0 for v in group)
            else torch._foreach_norm(group, float("inf"))
        )
        flags.append(~torch.isfinite(torch.stack(peaks)).all())
    return flags


@torch.no_grad()
def verify_local_update(
    optimizer: torch.optim.Optimizer,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    device: torch.device,
    synchronize: bool,
) -> None:
    """Reject invalid weights or moments before committing the optimizer step.

    This runs once per local optimizer step on every rank, including ranks
    with no active parameters. An optimizer owns all mutable state of a
    parameter, while scalar clocks may reside on the host.
    """
    tensors = []
    for group in optimizer.param_groups:
        tensors.extend(v for v in group.values() if isinstance(v, torch.Tensor))
        for param in group["params"]:
            if param.grad is None:
                continue
            tensors.append(param)
            tensors.extend(
                value
                for value in optimizer.state.get(param, {}).values()
                if isinstance(value, torch.Tensor)
            )

    flags = _nonfinite_flags(tensors)
    if synchronize:
        invalid = torch.zeros((), dtype=torch.uint8, device=device)
        for flag in flags:
            invalid |= flag.to(device, non_blocking=True)
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
        flags = [invalid]
    if any(flags):
        raise FloatingPointError("Non-finite weight or optimizer state after update")


def validate_row_steps(
    parameter: torch.Tensor, slot: int, state: dict[str, Any]
) -> None:
    """Check that each element row has its own valid optimizer step."""
    steps = state.get("step")
    if (
        not isinstance(steps, torch.Tensor)
        or steps.shape != (len(parameter),)
        or not torch.isfinite(steps).all()
        or (steps < 0).any()
        or not torch.equal(steps, steps.trunc())
    ):
        raise ValueError(
            f"Expected one nonnegative integer step for each of "
            f"{len(parameter)} rows in optimizer slot {slot}."
        )


def validate_moments(
    parameter: torch.Tensor, slot: int, values: dict[str, Any]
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
