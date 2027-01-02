# SPDX-License-Identifier: LGPL-3.0-or-later
"""Degree-balanced normalization of a packed angular state during training.

The projection P removes the channel mean of degree zero. The diagonal
balance matrix A is constant over each degree and commutes with P. For
inverse RMS r and normalized state y = r P x, the Jacobian and transpose
differ only in which operand carries A. The force loss differentiates the
transpose with respect to both x and its upstream gradient.
"""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import torch
from torch.library import (
    wrap_triton,
)

from deepmd.execution.kernels.device.nv.launch.triton_operands import (
    TRITON_AVAILABLE,
)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _center(x: tl.tensor, scalar: tl.tensor, channels: tl.constexpr) -> tl.tensor:
        # Round the mean before subtraction so a uniform translation
        # cancels even when the channel count is not a power of two.
        mean = tl.div_rn(tl.sum(tl.where(scalar, x, 0.0), 0), channels)
        return tl.where(scalar, x - mean, x)

    @triton.jit
    def _normalize(
        X: tl.tensor,
        Balance: tl.tensor,
        G: tl.tensor,
        H: tl.tensor,
        Y: tl.tensor,
        DG: tl.tensor,
        stride: tl.tensor,
        eps: tl.constexpr,
        channels: tl.constexpr,
        width: tl.constexpr,
        block: tl.constexpr,
    ) -> None:
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, block)
        live = col < width
        scalar = col < channels
        index = row * width + col
        x = tl.load(X + row * stride + col, live, 0.0)
        a = tl.load(Balance + col // channels, live, 0.0)
        z = _center(x, scalar, channels)
        r = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(z * z * a, 0) + eps))
        y = z * r
        if G is None:
            result = y
        else:
            g = tl.load(G + index, live, 0.0)
            c = tl.sum(g * y, 0)
            if H is None:
                dz = r * (g - a * y * c)
            else:
                # Differentiating Jᵀg along h gives the state cotangent.
                # The gradient with respect to g is the directional derivative Jh.
                h = tl.load(H + index, live, 0.0)
                ph = _center(h, scalar, channels)
                t = tl.sum(a * y * ph, 0)
                u = tl.sum(ph * g, 0)
                dz = r * r * (a * (y * (3.0 * t * c - u) - ph * c) - g * t)
                tl.store(DG + index, r * (ph - y * t), live)
            # Centering in finite precision can leave y with a nonzero
            # scalar mean. Apply P to the complete cotangent of z = P x.
            result = _center(dz, scalar, channels)
        tl.store(Y + index, result, live)


def _launch(
    x: torch.Tensor,
    balance: torch.Tensor,
    eps: float,
    output: torch.Tensor,
    grad: torch.Tensor | None = None,
    tangent: torch.Tensor | None = None,
    grad_grad: torch.Tensor | None = None,
) -> None:
    width = x.shape[1] * x.shape[-1]
    block = triton.next_power_of_2(width)
    wrap_triton(_normalize)[(x.shape[0],)](
        x,
        balance,
        grad,
        tangent,
        output,
        grad_grad,
        x.stride(0),
        eps,
        x.shape[-1],
        width,
        block,
        num_warps=8 if block >= 4096 else 4,
    )


@torch.library.triton_op("sezm_triton::equivariant_rms", mutates_args=())
def equivariant_rms(x: torch.Tensor, balance: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize one FP32 angular state per node with shape (N, D, 1, C)."""
    output = x.new_empty(x.shape)
    _launch(x, balance, eps, output)
    return output


@torch.library.triton_op("sezm_triton::equivariant_rms_backward", mutates_args=())
def _vjp(
    x: torch.Tensor, balance: torch.Tensor, eps: float, grad: torch.Tensor
) -> torch.Tensor:
    output = x.new_empty(x.shape)
    _launch(x, balance, eps, output, grad.contiguous())
    return output


@torch.library.triton_op("sezm_triton::equivariant_rms_second", mutates_args=())
def _second(
    x: torch.Tensor,
    balance: torch.Tensor,
    eps: float,
    grad: torch.Tensor,
    tangent: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dx = x.new_empty(x.shape)
    dg = x.new_empty(x.shape)
    _launch(x, balance, eps, dx, grad.contiguous(), tangent.contiguous(), dg)
    return dx, dg


def _save(ctx: Any, inputs: tuple, output: torch.Tensor) -> None:
    x, balance, ctx.eps, *grad = inputs
    ctx.save_for_backward(x, balance, *grad)


def _backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
    x, balance = ctx.saved_tensors
    return _vjp(x, balance, ctx.eps, grad), None, None


def _double_backward(
    ctx: Any, tangent: torch.Tensor
) -> tuple[torch.Tensor, None, None, torch.Tensor]:
    x, balance, grad = ctx.saved_tensors
    dx, dg = _second(x, balance, ctx.eps, grad, tangent)
    return dx, None, None, dg


equivariant_rms.register_autograd(_backward, setup_context=_save)
_vjp.register_autograd(_double_backward, setup_context=_save)
