# SPDX-License-Identifier: LGPL-3.0-or-later
"""Stable gradient norms and clipping before optimizer updates."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
)

import torch
import torch.distributed as dist

from deepmd.execution.kernels.dispatch import (
    triton_available,
)
from deepmd.execution.kernels.train import (
    dense_cuda,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
    )

__all__ = [
    "clip_grad_norm_",
    "prepare_gradient_scale_",
    "register_gradient_clone_hooks",
]


def _positive_scale(scale: torch.Tensor) -> torch.Tensor:
    return torch.where(scale > 0, scale, scale.new_ones(()))


@torch.no_grad()
def _total_norm(grads: list[torch.Tensor]) -> torch.Tensor:
    if not grads:
        return torch.zeros((), dtype=torch.float64, device="cpu")
    device = grads[0].device
    if triton_available(device) and all(dense_cuda(g, device) for g in grads):
        from deepmd.execution.kernels.train.gpu.nv.multi_tensor import (
            cuda_norm,
        )

        return cuda_norm(grads)
    # Combine lower-precision norms in FP64 before scaling. A tiny FP64
    # maximum can round to zero when divided into a narrower gradient.
    wide = [g for g in grads if g.dtype == torch.float64]
    if len(wide) != len(grads):
        narrow = [g for g in grads if g.dtype != torch.float64] if wide else grads
        norms = torch.stack(torch._foreach_norm(narrow, 2.0, dtype=torch.float64))
        if not wide:
            return torch.linalg.vector_norm(norms)
        wide.append(norms)
    maximum = torch.stack(torch._foreach_norm(wide, float("inf"))).max()
    scale = _positive_scale(maximum)
    scaled = torch._foreach_norm(torch._foreach_div(wide, scale), 2.0)
    return scale * torch.linalg.vector_norm(torch.stack(scaled))


@torch.no_grad()
def _clipping_scale(
    grads: list[torch.Tensor],
    max_norm: float,
    *,
    smallest_normal: float,
    synchronize: bool,
    loss_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    norm = _total_norm(grads)
    if loss_scale is not None:
        norm = norm / loss_scale
    # An unrepresentable norm must stop the update before clipping hides
    # the failure behind a zero gradient. Replicas already hold the same
    # averaged gradient, so only the decisions need a collective.
    invalid = ~torch.isfinite(norm)
    scale = None
    if max_norm > 0:
        # Divide directly. Computing the reciprocal first can underflow
        # even when the ratio is close to one.
        scale = torch.div(max_norm, norm + 1e-6).clamp_max_(1.0)
        if loss_scale is not None:
            scale = scale / loss_scale
        flags = torch.stack((invalid, scale < smallest_normal))
    else:
        flags = invalid.view(1)
    if synchronize:
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    decision = flags.tolist()
    if decision[0]:
        if loss_scale is not None:
            # Only the scaled backward admits a recoverable overflow.
            return norm, None
        raise FloatingPointError("Non-finite gradient norm before optimizer update")
    if scale is not None and decision[1]:
        # A subnormal multiplier can round to zero in the consuming kernel
        # even when the product is representable. Split it before division
        # so that the ratio itself need not be representable even in FP64.
        factor = math.sqrt(max_norm) / (norm + 1e-6).sqrt()
        if loss_scale is not None:
            factor = factor / loss_scale.double().sqrt()
        for grad in grads:
            grad.copy_((grad.double() * factor).mul_(factor))
        scale = None
    return norm, scale


def prepare_gradient_scale_(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
    *,
    loss_scale: torch.Tensor | None = None,
    synchronize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return the unscaled L2 norm and any multiplier deferred to HybridMuon.

    The optimizer multiplies in FP32. Smaller factors are applied to the
    gradients in place before entering the optimizer.
    """
    grads = [p.grad for p in parameters if p.grad is not None and p.grad.numel()]
    if loss_scale is not None and not grads:
        raise RuntimeError("FP16 loss scaling requires at least one nonempty gradient")
    return _clipping_scale(
        grads,
        max_norm,
        smallest_normal=torch.finfo(torch.float32).tiny,
        synchronize=synchronize,
        loss_scale=loss_scale,
    )


@torch.no_grad()
def clip_grad_norm_(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
    *,
    synchronize: bool = False,
) -> torch.Tensor:
    """Check the global L2 norm and clip in place when the limit is positive."""
    grads = [p.grad for p in parameters if p.grad is not None and p.grad.numel()]
    dtypes = {g.dtype for g in grads} if max_norm > 0 else ()
    norm, scale = _clipping_scale(
        grads,
        max_norm,
        smallest_normal=max((torch.finfo(dtype).tiny for dtype in dtypes), default=0.0),
        synchronize=synchronize,
    )
    if grads and scale is not None:
        torch._foreach_mul_(grads, scale)
    return norm


def register_gradient_clone_hooks(parameters: Iterable[torch.nn.Parameter]) -> None:
    """
    Register one clone hook per distinct trainable parameter supplied by the caller.

    The backward of a sum of two joined arrays hands slices of one buffer to
    the parameters of both, in eager and in compiled execution, and autograd
    stores such a slice as the gradient without a copy. The hook copies the
    gradient of a parameter before it is accumulated; copying one side of every
    pair suffices.

    Parameters
    ----------
    parameters : Iterable[torch.nn.Parameter]
        Parameters whose gradients may share memory with the gradient of
        another parameter. Frozen parameters and duplicates are skipped.
    """
    for parameter in {id(p): p for p in parameters if p.requires_grad}.values():
        parameter.register_hook(torch.clone)
