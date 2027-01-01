# SPDX-License-Identifier: LGPL-3.0-or-later
"""First and second derivatives of two-input training maps."""

from typing import (
    Any,
)

import torch
from torch import (
    Tensor,
)

__all__ = ["as_tensor_like", "register_pair_map"]


def as_tensor_like(value: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor:
    """Materialize an optional gradient/tangent as a contiguous tensor matching ``ref``."""
    if value is None:
        return ref.new_zeros(ref.shape)
    if value.dtype != ref.dtype or value.device != ref.device:
        value = value.to(device=ref.device, dtype=ref.dtype)
    return value.contiguous()


def register_pair_map(base: str) -> Any:
    """Bind a two-input map with optional fixed index tensors."""
    namespace, name = base.split("::")
    ops = getattr(torch.ops, namespace)
    forward = getattr(ops, f"{name}_fwd", None)
    if forward is None:
        return None
    pullback = getattr(ops, f"{name}_bwd1")
    double_backward = getattr(ops, f"{name}_bwd2")

    @torch.library.register_fake(f"{base}_fwd")
    def _forward(x: Tensor, w: Tensor, *args: Any) -> Tensor:
        return x.new_empty((x.shape[0], args[-1]))

    @torch.library.register_fake(f"{base}_bwd1")
    def _gradient(
        grad: Tensor, x: Tensor, w: Tensor, *indices: Tensor
    ) -> tuple[Tensor, Tensor]:
        return x.new_empty(x.shape), w.new_empty(w.shape)

    @torch.library.register_fake(f"{base}_bwd2")
    def _tangent(
        dx: Tensor, dw: Tensor, grad: Tensor, x: Tensor, w: Tensor, *indices: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        return grad.new_empty(grad.shape), x.new_empty(x.shape), w.new_empty(w.shape)

    def save(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        ctx.save_for_backward(*inputs[:-1])

    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        saved = ctx.saved_tensors
        gx, gw = pullback(grad.contiguous(), *saved)
        return (gx, gw) + (None,) * (len(saved) - 1)

    def save_backward(
        ctx: Any, inputs: tuple[Tensor, ...], output: tuple[Tensor, Tensor]
    ) -> None:
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*inputs)

    def hessian(
        ctx: Any, dx: Tensor | None, dw: Tensor | None
    ) -> tuple[Tensor | None, ...]:
        grad, x, w, *indices = ctx.saved_tensors
        result = double_backward(
            as_tensor_like(dx, x),
            as_tensor_like(dw, w),
            grad.contiguous(),
            x,
            w,
            *indices,
        )
        return result + (None,) * len(indices)

    torch.library.register_autograd(f"{base}_fwd", backward, setup_context=save)
    torch.library.register_autograd(
        f"{base}_bwd1", hessian, setup_context=save_backward
    )
    return forward
