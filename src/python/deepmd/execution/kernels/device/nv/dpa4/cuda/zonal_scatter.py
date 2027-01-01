# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bindings for the fused DPA4 / SeZM geometric initial embedding.

The CUDA operator ``deepmd::dpa4_zonal_scatter`` (see
``src/cpp/ops/device/nv/dpa4/geometry/zonal_scatter.cu``) evaluates the per-edge message of the
initial embedding and its destination reduction in one pass::

    out[n, 0, c] = 0
    out[n, r + 1, c] = node_scale[n] * sum_{dst[e] = n} zonal[e, r] * radial[e, slot[r], c]

The fused operator keeps the (E, R, C) message in registers and follows the
stable destination CSR order shared with the convolution. For degree l,
the radial slot is l - 1.
"""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import torch

from deepmd.execution.kernels.device.nv.dpa4.cuda.availability import (
    bind_inference,
    supports_inference,
)

__all__ = [
    "op_available",
    "zonal_scatter",
]

# Maximum degree instantiated by the CUDA zonal scatter kernels.
_MAX_LMAX = 6


def op_available() -> bool:
    """Check the CUDA implementation and its coordinate pullback."""
    return supports_inference(OPERATORS)


def _forward_fake(
    zonal: torch.Tensor,
    radial: torch.Tensor,
    dst: torch.Tensor,
    dst_order: torch.Tensor,
    dst_rowptr: torch.Tensor,
    node_scale: torch.Tensor,
    node_count: int | torch.SymInt,
    accumulate_double: bool = False,
) -> torch.Tensor:
    del dst, dst_order, dst_rowptr, node_scale, accumulate_double
    return zonal.new_empty((node_count, zonal.shape[1] + 1, radial.shape[2]))


def _backward_fake(
    grad_out: torch.Tensor,
    zonal: torch.Tensor,
    radial: torch.Tensor,
    dst: torch.Tensor,
    node_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del grad_out, dst, node_scale
    # The CUDA implementation writes compact gradients for strided inputs.
    return zonal.new_empty(zonal.shape), radial.new_empty(radial.shape)


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    zonal, radial, dst = inputs[:3]
    # The output is saved so the backward can recover the unscaled reduction,
    # which is what the scale's own cotangent contracts against.
    ctx.save_for_backward(zonal, radial, dst, inputs[5], output)


def _backward(ctx: Any, grad_out: torch.Tensor) -> tuple:
    zonal, radial, dst, node_scale, out = ctx.saved_tensors
    grad_out = grad_out.contiguous()
    g_zonal, g_radial = torch.ops.deepmd.dpa4_zonal_scatter_backward(
        grad_out, zonal, radial, dst, node_scale
    )
    # ``out = scale * acc``, and the degree floor keeps ``scale`` strictly
    # positive, so division recovers the unscaled reduction.
    g_scale = (grad_out * out).sum(dim=(1, 2)) / node_scale.reshape(-1)
    return g_zonal, g_radial, None, None, None, g_scale, None, None


OPERATORS = bind_inference(
    "dpa4_zonal_scatter",
    _forward_fake,
    _backward_fake,
    backward=_backward,
    setup_context=_setup_context,
)


def zonal_scatter(
    zonal: torch.Tensor,
    radial: torch.Tensor,
    dst: torch.Tensor,
    dst_order: torch.Tensor,
    dst_rowptr: torch.Tensor,
    node_scale: torch.Tensor,
    node_count: int | torch.SymInt,
    *,
    accumulate_double: bool = False,
) -> torch.Tensor:
    """
    Reduce the geometric initial message onto its destination nodes.

    Parameters
    ----------
    zonal : torch.Tensor
        Zonal coupling with shape (E, R), ``R = (lmax + 1) ** 2 - 1`` packed
        non-scalar rows of degrees 1 to ``lmax``.
    radial : torch.Tensor
        Per-edge radial features with shape (E, L, C), where ``L >= lmax``.
        Every row of degree l uses the radial feature in slot l - 1.
    dst : torch.Tensor
        Destination node index of every edge with shape (E,).
    dst_order : torch.Tensor
        Stable sorting permutation of ``dst`` with shape (E,).
    dst_rowptr : torch.Tensor
        Destination row pointer with shape (node_count + 1,).
    node_scale : torch.Tensor
        Smooth degree normalization with shape (node_count,), applied on the way
        out. It descends from the cutoff envelope and is differentiated.
    node_count : int or torch.SymInt
        Number of destination nodes.
    accumulate_double : bool
        Sum FP32 messages in FP64 before rounding the node rows for scaling.
        The default uses fused FP32 products and sums.

    Returns
    -------
    torch.Tensor
        Node aggregate in the packed layout, normalized, with shape
        ``(node_count, R + 1, C)``. Row zero is the scalar coefficient, which
        this embedding leaves at zero.
    """
    return torch.ops.deepmd.dpa4_zonal_scatter(
        zonal,
        radial,
        dst,
        dst_order,
        dst_rowptr,
        node_scale,
        node_count,
        accumulate_double,
    )


def supported(lmax: int, n_row: int, channels: int) -> bool:
    """Whether the operator is instantiated for this embedding shape."""
    return 1 <= lmax <= _MAX_LMAX and n_row == (lmax + 1) ** 2 - 1 and channels > 0
