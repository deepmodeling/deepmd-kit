# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bindings for the fused DPA4 / SeZM grid pair product.

The CUDA operator ``deepmd::dpa4_grid_pair`` (see
``source/op/pt/dpa4/grid_pair.cu``) evaluates
``from_grid(to_grid(left) * to_grid(right))`` without materializing the grid
field. That expression is the core of every grid operator of the model: the
parameter-free node product, the polynomial grid MLP, and the branch mixer at a
single branch, where its softmax router is identically one.

At the production SO(3) shape the grid field is 39 times larger than the
coefficient operand that produces it, so the unfused form is dominated by
writing and rereading it -- plus, because the projection is expressed as an
einsum over non-adjacent axes, by full-size layout copies around each multiply.
"""

from __future__ import (
    annotations,
)

from functools import (
    cache,
)
from typing import (
    Any,
)

import torch

__all__ = [
    "SUPPORTED_PARITY_SLOTS",
    "SUPPORTED_SLOTS",
    "bind_grid_pair",
    "ensure_registered",
    "grid_pair",
    "op_available",
]

# Coefficient-slot counts the operator is instantiated for, mirroring
# ``DPA4_GRID_FOR_EACH_P`` in ``source/op/pt/dpa4/grid_pair.cu``. ``P`` is the
# coefficient dimension times the frame count, so the SO(3) grids of degrees one
# to six give ``3 * (l + 1)^2`` and the single-frame grids give ``(l + 1)^2``.
SUPPORTED_SLOTS = frozenset(
    frames * (degree + 1) ** 2 for frames in (1, 3) for degree in range(1, 7)
)
# SO(3) layouts whose CUDA scalar readout uses quadrature when a grid is
# underintegrated, with the number of even slots for a parity projection.
_SCALAR_QUADRATURE_EVEN_SLOTS = {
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
# Layouts whose underintegrated quadrature and Haar products are known to agree
# with the full projection. The scalar readout falls back to the unfused path
# for every other layout; the parity table above covers strictly more layouts
# because the halved sphere only changes how the integral is evaluated.
_SCALAR_FULL_READOUT_SLOTS = {9: 6, 12: 3, 27: 18, 48: 18, 75: 45, 108: 45, 147: 84}
SUPPORTED_PARITY_SLOTS = frozenset(_SCALAR_QUADRATURE_EVEN_SLOTS.items())


def op_available() -> bool:
    """Whether the C++ ``deepmd::dpa4_grid_pair`` op is loaded."""
    op = getattr(torch.ops.deepmd, "dpa4_grid_pair", None)
    return isinstance(op, torch._ops.OpOverloadPacket)


def bind_grid_pair(module: Any, even_count: int = 0) -> None:
    """Select the CUDA implementation and preserve the scalar readout convention."""
    if not op_available():
        return
    projector = module.projector
    slots = int(projector.to_grid_mat.shape[1])
    if even_count:
        fused = (slots, even_count) in SUPPORTED_PARITY_SLOTS
    else:
        fused = slots in SUPPORTED_SLOTS
    module._grid_pair_fn = _coefficient_grid_pair if fused else None
    # Prefer the full projection for a scalar-only result when the grid's
    # own channels fit. The full forward can also fuse widened branch operands.
    full = fused and (not even_count or module.channels % 32 == 0)
    if module._scalar_product_weight is None:
        module._full_grid_scalar = full
    elif projector.lebedev_precision < 2 * projector.lmax:
        # Underintegration gives different quadrature and Haar products,
        # including at channel widths that evaluate the quadrature unfused.
        even_slots = _SCALAR_FULL_READOUT_SLOTS.get(slots)
        module._full_grid_scalar = even_slots is not None and (
            even_count == 0 or even_count == even_slots
        )
    else:
        # The scalar formulas agree. A single frame needs only a dot product.
        module._full_grid_scalar = full and projector.n_frames != 1


def _coefficient_grid_pair(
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
        device.type != "cuda"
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


@cache
def _register_ops() -> None:
    """Register fake and autograd implementations once."""
    torch.library.register_fake("deepmd::dpa4_grid_pair")(_forward_fake)
    torch.library.register_fake("deepmd::dpa4_grid_pair_backward")(_backward_fake)
    torch.library.register_autograd(
        "deepmd::dpa4_grid_pair", _backward, setup_context=_setup_context
    )


def ensure_registered() -> None:
    """Register fake and autograd implementations when the op is available."""
    if op_available():
        _register_ops()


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
    ensure_registered()
    return torch.ops.deepmd.dpa4_grid_pair(
        left, right, to_grid, from_grid, parity_order, even_count
    )
