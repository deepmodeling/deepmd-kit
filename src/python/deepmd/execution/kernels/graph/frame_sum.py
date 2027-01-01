# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame sums and gradient broadcasts for padded node scalars."""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.neighbor.local.graph import (
    frame_id_from_n_node,
    node_validity_mask,
)
from deepmd.execution.kernels.matching.registration import (
    bind_operator,
    operator_available,
)

__all__ = [
    "frame_scalar_sum",
    "frame_scalar_sum_available",
]


def frame_scalar_sum_available() -> bool:
    """Whether the backend device carries ``deepmd::frame_scalar_sum``."""
    return operator_available("frame_scalar_sum")


def _frame_scalar_sum_fake(
    node_scalar: torch.Tensor,
    n_node_per_frame: torch.Tensor,
) -> torch.Tensor:
    return node_scalar.new_empty(n_node_per_frame.shape[0], 1)


def _frame_scalar_sum_setup_context(
    ctx: Any,
    inputs: tuple[torch.Tensor, torch.Tensor],
    output: torch.Tensor,
) -> None:
    del output
    node_scalar, n_node_per_frame = inputs
    ctx.node_capacity = node_scalar.shape[0]
    ctx.save_for_backward(n_node_per_frame)


def _frame_scalar_sum_backward(
    ctx: Any,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, None]:
    (n_node_per_frame,) = ctx.saved_tensors
    if not n_node_per_frame.numel():
        return grad_output.sum().expand(ctx.node_capacity, 1), None
    frame_id = frame_id_from_n_node(
        n_node_per_frame,
        n_total=ctx.node_capacity,
    )
    node_mask = node_validity_mask(n_node_per_frame, ctx.node_capacity)
    grad_node = torch.index_select(grad_output, 0, frame_id)
    return grad_node * node_mask[:, None], None


def frame_scalar_sum(
    node_scalar: torch.Tensor,
    n_node_per_frame: torch.Tensor,
) -> torch.Tensor:
    """Sum a node-major scalar over the node segment of each frame.

    Parameters
    ----------
    node_scalar : torch.Tensor
        Per-node scalar with shape ``(N, 1)``.
    n_node_per_frame : torch.Tensor
        Node count of each frame with shape ``(F,)``. The frames occupy
        contiguous spans of the node axis in this order.

    Returns
    -------
    torch.Tensor
        Per-frame total with shape ``(F, 1)`` and the input dtype.

    Notes
    -----
    Nodes past ``sum(n_node_per_frame)`` are padding of the flat node axis and
    contribute to no frame.
    """
    return torch.ops.deepmd.frame_scalar_sum(node_scalar, n_node_per_frame)


bind_operator(
    "frame_scalar_sum",
    _frame_scalar_sum_fake,
    backward=_frame_scalar_sum_backward,
    setup_context=_frame_scalar_sum_setup_context,
)
