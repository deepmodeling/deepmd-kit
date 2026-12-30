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
    "compute_grad_norm_",
    "raise_nonfinite_gradient_norm",
    "separate_gradient_storage",
]


@torch.no_grad()
def _total_norm(grads: list[torch.Tensor], stable: bool) -> torch.Tensor:
    if not grads:
        return torch.zeros((), dtype=torch.float64, device="cpu")
    if not stable:
        return torch.nn.utils.get_total_norm(grads, error_if_nonfinite=False)
    device = grads[0].device
    if triton_available(device) and all(dense_cuda(g, device) for g in grads):
        from deepmd.execution.kernels.train.gpu.nv.multi_tensor import (
            cuda_norm,
        )

        return cuda_norm(grads)
    # Normalization protects the square of a finite FP64 value from overflow.
    scale = torch.stack(torch._foreach_norm(grads, float("inf"))).max()
    scale = torch.where(scale > 0, scale, scale.new_ones(()))
    scaled = torch._foreach_norm(torch._foreach_div(grads, scale), 2.0)
    return scale.double() * torch.linalg.vector_norm(torch.stack(scaled).double())


@torch.no_grad()
def compute_grad_norm_(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
    stable: bool = True,
    *,
    loss_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the global L2 norm and its clipping multiplier without modifying gradients.

    The stable reduction squares ordinary CUDA gradients in FP64 and normalizes
    other inputs by their largest magnitude. Sharded gradients use the native
    distributed norm with ``stable=False``. Empty inputs return CPU scalars.
    For scaled FP32 gradients the FP64 sum covers the entire squared range.
    The optional loss scale divides the norm and the final multiplier once.
    """
    grads = [p.grad for p in parameters if p.grad is not None and p.grad.numel()]
    if loss_scale is not None and not grads:
        raise RuntimeError("FP16 loss scaling requires at least one nonempty gradient")
    norm = _total_norm(grads, stable)
    if loss_scale is not None:
        norm = norm / loss_scale
    coefficient = (max_norm / (norm + 1e-6)).clamp_max_(1.0)
    return norm, coefficient if loss_scale is None else coefficient / loss_scale


def clip_grad_norm_(
    parameters: Iterable[torch.nn.Parameter],
    max_norm: float,
    stable: bool = True,
) -> torch.Tensor:
    """Clip gradients in place and return their global L2 norm before clipping.

    The norm follows :func:`compute_grad_norm_`. Non-finite values are reported
    at checkpoint boundaries by :class:`NonFiniteGradGuard`.
    """
    params = [p for p in parameters if p.grad is not None and p.grad.numel()]
    norm = _total_norm([p.grad for p in params], stable)
    if params:
        torch.nn.utils.clip_grads_with_norm_(params, max_norm, norm)
    return norm


def separate_gradient_storage(parameters: Iterable[torch.nn.Parameter]) -> None:
    """
    Give the gradient of every parameter storage of its own.

    The backward of a sum of two joined arrays hands slices of one buffer to
    the parameters of both, in eager and in compiled execution, and autograd
    stores such a slice as the gradient without a copy. The hook copies the
    gradient of a parameter before it is accumulated; copying one side of every
    pair suffices.

    Parameters
    ----------
    parameters : Iterable[torch.nn.Parameter]
        Parameters whose gradients may share memory with the gradient of
        another parameter; those without gradients and repetitions are skipped.
    """
    for parameter in {id(p): p for p in parameters if p.requires_grad}.values():
        parameter.register_hook(torch.clone)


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
    def check_local(self, parameters: Iterable[torch.nn.Parameter]) -> None:
        """Accumulate the largest local magnitude without clipping or communication."""
        gradients = []
        for param in parameters:
            grad = param.grad
            if grad is None:
                continue
            if hasattr(grad, "to_local"):
                grad = grad.to_local()
            if grad.numel():
                gradients.append(grad)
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
            # Agree before diagnostics too: inspecting sharded gradients can
            # itself require collectives, so all ranks must take that path.
            gathered = [False] * dist.get_world_size()
            dist.all_gather_object(gathered, diverged)
            diverged = any(gathered)
        self._peak_norm = None
        if diverged:
            raise_nonfinite_gradient_norm(named_parameters())


def raise_nonfinite_gradient_norm(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
) -> None:
    """
    Raise a ``RuntimeError`` reporting the current non-finite gradients.

    Parameters whose current gradient is non-finite are listed by name and shape.
    When every current individual gradient is finite, the accumulated guard flag
    came from an earlier step in the checkpoint interval or from the norm
    reduction.

    Parameters
    ----------
    named_parameters : Iterable[tuple[str, torch.nn.Parameter]]
        The model's named parameters.

    Raises
    ------
    RuntimeError
        Always; this is the divergence-reporting path.
    """
    bad_params = []
    for name, param in named_parameters:
        if param.grad is None:
            continue
        grad_norm = param.grad.detach().norm()
        if not torch.isfinite(grad_norm):
            bad_params.append(
                f"  {name}: grad_norm={grad_norm}, shape={list(param.shape)}"
            )
    detail = (
        "\n".join(bad_params)
        if bad_params
        else (
            "  (all current individual gradients are finite; non-finite norm was "
            "recorded earlier in the checkpoint interval or in the norm reduction)"
        )
    )
    raise RuntimeError(
        "Non-finite gradient norm; training has diverged.\n"
        f"Parameters with non-finite gradients:\n{detail}"
    )
