# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bindings for the fused DPA4 / SeZM grid pair product.

The CUDA operator ``deepmd::dpa4_grid_pair`` (see
``src/cpp/ops/device/nv/dpa4/grid/pair.cu``) evaluates
``from_grid(to_grid(left) * to_grid(right))`` without materializing the grid
field. That expression is the core of every grid operator of the model: the
parameter-free node product, the polynomial grid MLP, and the branch mixer at a
single branch, where its softmax router is identically one.

For inputs with shape (N, P, C), each projected field has shape (N, G, C).
The fused kernel accumulates the product directly in coefficient space.
"""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import torch

from deepmd.execution.kernels.device.nv.dpa4.cuda.availability import (
    supports_inference,
)
from deepmd.execution.kernels.matching.registration import (
    bind_operator,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)

__all__ = [
    "FULL_READOUT_SLOTS",
    "SUPPORTED_PARITY_SLOTS",
    "SUPPORTED_SLOTS",
    "coefficient_grid_pair",
    "grid_pair",
    "op_available",
]

# Each native DPA4_GRID_FOR_EACH_P instantiation specifies a slot count
# P = n_frames * (lmax + 1)^2 and the corresponding number of even slots.
_EVEN_SLOTS = {
    4: 1,
    9: 6,
    12: 3,
    16: 6,
    25: 15,
    27: 18,
    36: 15,
    48: 18,
    49: 28,
    75: 45,
    108: 45,
    147: 84,
}
SUPPORTED_SLOTS = frozenset(_EVEN_SLOTS)
SUPPORTED_PARITY_SLOTS = frozenset(_EVEN_SLOTS.items())
# Underintegrated grids that use full quadrature for scalar readout.
FULL_READOUT_SLOTS = frozenset({9, 12, 27, 48, 75, 108, 147})


def op_available() -> bool:
    """Check the CUDA implementation and its coordinate pullback."""
    return supports_inference("dpa4_grid_pair")


def coefficient_grid_pair(
    left: torch.Tensor,
    right: torch.Tensor,
    to_grid: torch.Tensor,
    from_grid_t: torch.Tensor,
    n_frames: int,
    parity_order: torch.Tensor | None = None,
    even_count: int = 0,
    *,
    target_device: torch.device | None = None,
) -> torch.Tensor | None:
    """Project coefficient operands using the channel width after the grid maps."""
    device = left.device if target_device is None else target_device
    if (
        not is_nvidia(device)
        or left.shape != right.shape
        or left.dtype != torch.float32
        or right.dtype != torch.float32
    ):
        return None
    n_batch, coeff_dim, n_focus, frame_channels = left.shape
    if n_frames != 1 and n_focus != 1:
        return None
    # A single frame has adjacent focus and channel axes with the same
    # projector. Multiple frames have adjacent coefficient slots only at F=1.
    channels = n_focus * (frame_channels // n_frames)
    if parity_order is not None and channels % 32 != 0:
        return None
    shape = (n_batch, coeff_dim * n_frames, channels)
    result = grid_pair(
        left.reshape(shape),
        right.reshape(shape),
        to_grid,
        from_grid_t,
        parity_order,
        even_count,
    )
    return result.reshape(left.shape)


def _forward_fake(
    left: torch.Tensor,
    right: torch.Tensor,
    to_grid: torch.Tensor,
    from_grid: torch.Tensor,
    parity_order: torch.Tensor | None = None,
    even_count: int = 0,
) -> torch.Tensor:
    del right, to_grid, from_grid, parity_order, even_count
    # The CUDA implementation allocates outputs from contiguous operands.
    return left.new_empty(left.shape)


def _backward_fake(
    grad_out: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    to_grid: torch.Tensor,
    from_grid: torch.Tensor,
    parity_order: torch.Tensor | None = None,
    even_count: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    del grad_out, to_grid, from_grid, parity_order, even_count
    return left.new_empty(left.shape), right.new_empty(right.shape)


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    del output
    left, right, to_grid, from_grid, parity_order, even_count = inputs
    ctx.save_for_backward(left, right, to_grid, from_grid, parity_order)
    ctx.even_count = even_count


def _backward(ctx: Any, grad_out: torch.Tensor) -> tuple:
    left, right, to_grid, from_grid, parity_order = ctx.saved_tensors
    g_left, g_right = torch.ops.deepmd.dpa4_grid_pair_backward(
        grad_out.contiguous(),
        left,
        right,
        to_grid,
        from_grid,
        parity_order,
        ctx.even_count,
    )
    return g_left, g_right, None, None, None, None


bind_operator(
    "dpa4_grid_pair",
    _forward_fake,
    backward=_backward,
    setup_context=_setup_context,
)
bind_operator("dpa4_grid_pair_backward", _backward_fake)


def grid_pair(
    left: torch.Tensor,
    right: torch.Tensor,
    to_grid: torch.Tensor,
    from_grid: torch.Tensor,
    parity_order: torch.Tensor | None = None,
    even_count: int = 0,
) -> torch.Tensor:
    """
    Evaluate ``from_grid(to_grid(left) * to_grid(right))`` on coefficients.

    Parameters
    ----------
    left, right : torch.Tensor
        Coefficient operands with shape (N, P, C), where ``P`` is the product of
        the coefficient dimension and the frame count.
    to_grid : torch.Tensor
        Coefficient-to-grid projector with shape (G, P).
    from_grid : torch.Tensor
        Grid-to-coefficient projector, transposed to shape (G, P).
    parity_order : torch.Tensor, optional
        Coefficient-slot permutation with even-degree slots first, with shape
        (P,). Selects inversion projection on the original quadrature.
    even_count : int, default=0
        Number of even-degree slots in ``parity_order``. Supported partitions
        are listed in ``SUPPORTED_PARITY_SLOTS``.

    Returns
    -------
    torch.Tensor
        Coefficient result with shape (N, P, C).
    """
    return torch.ops.deepmd.dpa4_grid_pair(
        left, right, to_grid, from_grid, parity_order, even_count
    )
