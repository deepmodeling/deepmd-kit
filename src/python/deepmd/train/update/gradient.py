# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical safeguards around the gradient of a training step.

Three hazards are handled here, all of which have to be addressed without
slowing the step down.

A gradient that is large but still representable can overflow the sum of
squares of a naive L2 reduction, so a finite gradient would be reported as
infinite and clipped as if training had diverged. FP64 covers the squared range of
lower-precision gradients. FP64 inputs also need magnitude scaling.

A gradient that is genuinely non-finite must stop the run before it reaches
a checkpoint, but reading that condition back on every step would serialize
the host against the device. The condition is therefore accumulated on
device and read only at a checkpoint boundary.

Gradients of different parameters that share memory take every in-place update,
such as the scaling of clipping, more than once. Copying one gradient of every
such pair before it is accumulated separates them.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch
import torch.distributed as dist
from torch.distributed.tensor import (
    DTensor,
)

from deepmd.execution.kernels.dispatch import (
    triton_available,
)
from deepmd.execution.kernels.train import (
    dense_cuda,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
    )

__all__ = [
    "NonFiniteGradGuard",
    "clip_grad_norm_",
    "grad_norm_and_scale",
    "raise_nonfinite_gradient_norm",
    "register_gradient_clone_hooks",
]


@torch.no_grad()
def _total_norm(grads: list[torch.Tensor]) -> torch.Tensor:
    if not grads:
        return torch.zeros((), dtype=torch.float64, device="cpu")
    if not isinstance(grads[0], DTensor):
        return _local_norm(grads)

    # FSDP partitions the model on a one-dimensional mesh. Each shard
    # contributes once, and only the first rank counts replicated values.
    # Sharing one norm per rank avoids a second collective for FP64 scaling.
    mesh = grads[0].device_mesh
    first = mesh.get_local_rank() == 0
    local = []
    for grad in grads:
        if not first and grad.placements[0].is_replicate():
            continue
        shard = grad.to_local()
        if shard.numel():
            local.append(shard)
    norm = (
        _local_norm(local)
        if local
        else grads[0].to_local().new_zeros((), dtype=torch.float64)
    )
    norms = norm.new_empty((mesh.size(),))
    dist.all_gather_single(norms, norm.reshape(1), group=mesh.get_group())
    if any(g.dtype == torch.float64 for g in grads):
        scale = _positive_scale(norms.max())
        return scale * torch.linalg.vector_norm(norms / scale)
    return torch.linalg.vector_norm(norms)


def _positive_scale(scale: torch.Tensor) -> torch.Tensor:
    return torch.where(scale > 0, scale, scale.new_ones(()))


def _local_norm(grads: list[torch.Tensor]) -> torch.Tensor:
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
def grad_norm_and_scale(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
    *,
    loss_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the global L2 norm and its clipping multiplier without modifying gradients.

    The stable reduction squares ordinary CUDA gradients in FP64 and normalizes
    FP64 inputs by their largest magnitude. Sharded gradients contribute
    local norms on the training mesh. Empty inputs return CPU scalars.
    For scaled FP32 gradients the FP64 sum covers the entire squared range.
    The optional loss scale divides the norm and the final multiplier once.
    """
    grads = [p.grad for p in parameters if p.grad is not None and p.grad.numel()]
    if loss_scale is not None and not grads:
        raise RuntimeError("FP16 loss scaling requires at least one nonempty gradient")
    norm = _total_norm(grads)
    if loss_scale is not None:
        norm = norm / loss_scale
    coefficient = (max_norm / (norm + 1e-6)).clamp_max_(1.0)
    return norm, coefficient if loss_scale is None else coefficient / loss_scale


def clip_grad_norm_(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
) -> torch.Tensor:
    """Clip gradients in place and return their global L2 norm before clipping.

    The norm follows :func:`grad_norm_and_scale`. Non-finite values are reported
    at checkpoint boundaries by :class:`NonFiniteGradGuard`.
    """
    params = [p for p in parameters if p.grad is not None and p.grad.numel()]
    norm = _total_norm([p.grad for p in params])
    if params:
        torch.nn.utils.clip_grads_with_norm_(params, max_norm, norm)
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


def _local_gradient(param: torch.nn.Parameter) -> torch.Tensor | None:
    """Select the locally stored gradient without reducing across a mesh."""
    grad = param.grad
    if isinstance(grad, DTensor):
        grad = grad.to_local()
    return grad if grad is not None and grad.numel() else None


class NonFiniteGradGuard:
    """
    Detect non-finite gradient norms without a per-step host synchronization.

    :meth:`update` accumulates the non-finite condition on device; the result is
    read back only by :meth:`raise_if_nonfinite`. Calling the check before each
    checkpoint keeps a diverged interval from being written while leaving the
    training step free of host reads.
    """

    def __init__(self) -> None:
        self._peak_norm: torch.Tensor | None = None

    def update(self, total_norm: torch.Tensor) -> None:
        """
        Accumulate whether ``total_norm`` is non-finite.

        Parameters
        ----------
        total_norm : torch.Tensor
            The gradient norm returned by :func:`clip_grad_norm_`.
        """
        # Maximum propagates NaNs and cannot turn an infinite magnitude
        # finite. Only a checkpoint needs the finiteness test.
        peak = total_norm.detach().abs()
        if self._peak_norm is not None:
            peak = torch.maximum(self._peak_norm.to(peak.device), peak)
        self._peak_norm = peak

    @torch.no_grad()
    def accumulate_local_max(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        """Accumulate the largest local magnitude without clipping or communication."""
        gradients = [
            grad for param in parameters if (grad := _local_gradient(param)) is not None
        ]
        if gradients:
            self.update(
                torch.stack(torch._foreach_norm(gradients, float("inf"))).amax()
            )

    def raise_if_nonfinite(
        self,
        named_parameters: Callable[[], Iterable[tuple[str, torch.nn.Parameter]]],
        *,
        synchronize: bool = False,
    ) -> None:
        """
        Raise if any norm accumulated since the previous call was non-finite.

        On failure the current gradient state is reported via
        :func:`raise_nonfinite_gradient_norm`.

        Parameters
        ----------
        named_parameters : Callable[[], Iterable[tuple[str, torch.nn.Parameter]]]
            Accessor for the model's named parameters, consulted only when raising.
        synchronize : bool, optional
            Agree on divergence across all ranks before raising or entering
            checkpoint collectives. Every rank must participate when enabled.

        Raises
        ------
        RuntimeError
            If a non-finite gradient norm was recorded.
        """
        diverged = self._peak_norm is not None and not bool(
            torch.isfinite(self._peak_norm)
        )
        if synchronize:
            # Every rank must stop before any checkpoint collective, including
            # ranks with empty shards or no local update in this interval.
            gathered = [False] * dist.get_world_size()
            dist.all_gather_object(gathered, diverged)
            diverged = any(gathered)
        self._peak_norm = None
        if diverged:
            raise_nonfinite_gradient_norm(named_parameters())


def raise_nonfinite_gradient_norm(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
) -> None:
    """Report non-finite entries in the gradients currently held on this rank.

    The maximum magnitude detects invalid elements without squaring finite
    values. Other ranks can own different shards or have no local gradient.
    """
    bad_params = []
    for name, param in named_parameters:
        grad = _local_gradient(param)
        if grad is None:
            continue
        peak = torch.linalg.vector_norm(grad.detach(), ord=float("inf"))
        if not torch.isfinite(peak):
            bad_params.append(f"  {name}: max_abs={peak}, shape={list(param.shape)}")
    if bad_params:
        detail = "The following parameters have non-finite gradients on this rank.\n"
        detail += "\n".join(bad_params)
    else:
        detail = (
            "No non-finite gradient was found for any parameter on this rank. "
            "Check earlier steps in this checkpoint interval, other ranks and "
            "the norm reduction."
        )
    raise RuntimeError(f"Non-finite gradient norm detected during training.\n{detail}")
