# SPDX-License-Identifier: LGPL-3.0-or-later
"""Gradient communication for replicated training models."""

from __future__ import (
    annotations,
)

from contextlib import (
    contextmanager,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
        Mapping,
        Sequence,
    )


def gradient_peak(parameters: Iterable[torch.nn.Parameter]) -> torch.Tensor | None:
    """Return the largest magnitude in the active gradients without squaring."""
    gradients = [p.grad for p in parameters if p.grad is not None and p.grad.numel()]
    if not gradients:
        return None
    return torch.stack(torch._foreach_norm(gradients, float("inf"))).amax()


def check_replicas(module: torch.nn.Module, settings: Mapping[str, Any]) -> None:
    """Verify that every rank uses the same tensors and update rules."""

    def layout(items: Iterator[tuple[str, torch.Tensor]]) -> list[tuple]:
        aliases: dict[torch.Tensor, int] = {}
        return [
            (
                name,
                aliases.setdefault(value, len(aliases)),
                value.shape,
                value.dtype,
                value.device.type,
                value.requires_grad,
            )
            for name, value in items
        ]

    local = {
        **settings,
        "parameters": layout(module.named_parameters(remove_duplicate=False)),
        "buffers": layout(module.named_buffers(remove_duplicate=False)),
    }
    check_settings(local)


def check_settings(local: Mapping[str, Any]) -> None:
    """Reject incompatible decisions before entering conditional collectives."""
    replicas = [None] * dist.get_world_size()
    dist.all_gather_object(replicas, local)
    for rank, other in enumerate(replicas):
        if other != local:
            keys = [key for key in local if local[key] != other[key]]
            raise ValueError(f"Training replica differs from rank {rank} in {keys}")


def _average(
    parameters: list[torch.nn.Parameter],
    rows: Mapping[torch.nn.Parameter, torch.Tensor],
    world_size: int,
) -> None:
    """Average one dtype bucket. Locally absent parameters contribute zero."""
    parts = []
    for param in parameters:
        grad = param.grad
        indices = rows.get(param)
        if grad is None:
            count = (
                param.numel() if indices is None else len(indices) * param[0].numel()
            )
            parts.append(param.new_zeros(count))
        else:
            if indices is not None:
                grad = grad.index_select(0, indices)
            parts.append(grad.reshape(-1))

    # Divide before summation to avoid intermediate overflow in the sum.
    # Narrow gradients travel at least in FP32 regardless of local precision.
    bucket = torch.cat(parts)
    if bucket.dtype in (torch.float16, torch.bfloat16):
        bucket = bucket.float()
    bucket.div_(world_size)
    dist.all_reduce(bucket)
    sizes = [part.numel() for part in parts]
    for param, values in zip(parameters, bucket.split(sizes), strict=True):
        indices = rows.get(param)
        values = values.to(param.dtype)
        if indices is None:
            param.grad = values.view_as(param)
        else:
            grad = torch.zeros_like(param, memory_format=torch.contiguous_format)
            grad.index_copy_(0, indices, values.view(len(indices), *param.shape[1:]))
            param.grad = grad


class GradientReduction:
    """Agree on the active parameter set before entering gradient collectives.

    The leading bytes encode, in order, local failure, invalid unscaled
    arithmetic, FP16 overflow and use of scaling. A byte per unique parameter
    follows, then any row flags. Every field is a boolean disjunction.
    """

    _HEADER = 4

    def __init__(
        self,
        parameters: Sequence[torch.nn.Parameter],
        row_count: int,
        device: torch.device,
    ) -> None:
        self.parameters = tuple(parameters)
        self._world_size = dist.get_world_size()
        self._row_start = self._HEADER + len(parameters)
        self._flags = torch.empty(
            self._row_start + row_count, dtype=torch.uint8, device=device
        )

    @contextmanager
    def local_step(self) -> Iterator[torch.Tensor]:
        """Release peers waiting for status if a local read or backward fails."""
        self._flags.zero_()
        complete = False
        try:
            yield self._flags[self._row_start :]
            complete = True
        finally:
            if not complete:
                self._flags[0] = 1
            dist.all_reduce(self._flags, op=dist.ReduceOp.MAX)

    @torch.no_grad()
    def prepare(self, loss: torch.Tensor, overflow: torch.Tensor | None) -> None:
        """Pack presence separately from gradient values, including exact zeros."""
        flags = self._flags
        flags[1] = ~torch.isfinite(loss.detach())
        if overflow is not None:
            flags[2] = overflow
            flags[3] = 1
        else:
            peak = gradient_peak(self.parameters)
            if peak is not None:
                flags[1] |= ~torch.isfinite(peak)
        present = torch.tensor(
            [p.grad is not None for p in self.parameters],
            dtype=torch.uint8,
            device="cpu",
        )
        flags[self._HEADER : self._row_start].copy_(present, non_blocking=True)

    def decision(self) -> tuple[torch.Tensor | None, list[int], torch.Tensor]:
        """Return the optional group overflow flag, active parameters and row flags."""
        flags = self._flags.cpu()
        failed, invalid, _, scaled = flags[: self._HEADER].tolist()
        if failed:
            raise RuntimeError("Another training rank failed during local computation.")
        if invalid:
            raise FloatingPointError("Non-finite training loss or unscaled gradient.")
        return (
            self._flags[2] if scaled else None,
            flags[self._HEADER : self._row_start].tolist(),
            flags[self._row_start :],
        )

    @torch.no_grad()
    def average(
        self, active: Sequence[int], rows: Mapping[torch.nn.Parameter, torch.Tensor]
    ) -> None:
        """Reduce only globally active parameters in deterministic bucket order."""
        groups: dict[torch.dtype, list[torch.nn.Parameter]] = {}
        for param, used in zip(self.parameters, active, strict=True):
            if not used:
                continue
            if param in rows and not len(rows[param]):
                param.grad = None
                continue
            groups.setdefault(param.dtype, []).append(param)
        for parameters in groups.values():
            _average(parameters, rows, self._world_size)
