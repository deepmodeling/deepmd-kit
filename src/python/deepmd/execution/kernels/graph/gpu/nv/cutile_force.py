# SPDX-License-Identifier: LGPL-3.0-or-later
# ruff: noqa: ANN001, ANN202
"""cuTile reductions of edge gradients for first-order inference.

The destination pass writes each node's force. The source pass subtracts
the outgoing gradients and attributes each virial ``-g ⊗ v`` to its source.
Both passes sum in float64 without storing a virial per edge.
"""

from __future__ import (
    annotations,
)

import math

import torch
from torch import (
    Tensor,
)

from deepmd.execution.kernels.launch.gpu.nv.cutile_configs import (
    CUTILE_AVAILABLE,
    tile_config,
)

if CUTILE_AVAILABLE:
    import cuda.tile as ct

__all__ = ["edge_force_assembly", "supports_extent"]

#: Consecutive nodes sharing the CSR reads of one block.
NODES_PER_BLOCK = 2
_INT32_MAX = torch.iinfo(torch.int32).max


def supports_extent(nodes: int, edges: int) -> bool:
    """Check 32-bit addressing of padded force, virial and edge tiles.

    A block reads one more row offset than nodes, and an edge tile may
    start at the last edge of a row. The four-lane edge and 16-lane
    virial storage bounds also cover these extra lanes.
    """
    return nodes <= _INT32_MAX // 16 and edges <= _INT32_MAX // 4


if CUTILE_AVAILABLE:

    @ct.kernel
    def _force_segment(
        grad,
        edge_vec,
        other,
        order,
        row_ptr,
        force,
        virial,
        identity_order: ct.Constant[int],
        source: ct.Constant[int],
        BE: ct.Constant[int],
        NODES: ct.Constant[int],
    ):
        """Reduce one endpoint's contribution to a run of extended atoms.

        The final block may extend past the last atom. Out-of-bounds
        gathers return zero, so those lanes have no edges to reduce.
        """
        base = ct.bid(0) * NODES
        # Two gathers rather than one window of ``NODES + 1``: a tile extent must
        # be a power of two, and both of these are coalesced reads of the same
        # cache lines.
        lane = ct.arange(NODES, dtype=ct.int32)
        starts = ct.gather(row_ptr, base + lane)
        stops = ct.gather(row_ptr, base + 1 + lane)
        for index in range(NODES):
            start = ct.extract(starts, (index,), (1,)).item()
            stop = ct.extract(stops, (index,), (1,)).item()
            acc_force = ct.zeros((4,), dtype=ct.float64)
            if source:
                acc_virial = ct.zeros((4, 4), dtype=ct.float64)
            for position in range(start, stop, BE):
                slot = position + ct.arange(BE, dtype=ct.int32)
                live = slot < stop
                entry = ct.where(live, slot, stop - 1)
                if not identity_order:
                    entry = ct.gather(order, entry, check_bounds=False)
                keep = ct.where(live.reshape((BE, 1)), 1.0, 0.0)
                g = (
                    ct.load_advanced_indexing(
                        grad, (entry, ct.Slice(0, 4)), padding_mode=ct.PaddingMode.ZERO
                    )
                    * keep
                )
                endpoint = ct.gather(other, entry, check_bounds=False)
                positional = ct.where(
                    (endpoint != base + index).reshape((BE, 1)), g, 0.0
                )
                acc_force = acc_force + ct.sum(positional.astype(ct.float64), axis=0)
                if source:
                    v = (
                        ct.load_advanced_indexing(
                            edge_vec,
                            (entry, ct.Slice(0, 4)),
                            padding_mode=ct.PaddingMode.ZERO,
                        )
                        * keep
                    )
                    outer = g.reshape((BE, 4, 1)) * v.reshape((BE, 1, 4))
                    acc_virial = acc_virial - ct.sum(outer.astype(ct.float64), axis=0)
            node = base + index
            out_force = acc_force.astype(force.dtype)
            if source:
                out_force = -out_force + ct.reshape(
                    ct.load(force, (node, 0), (1, 4), padding_mode=ct.PaddingMode.ZERO),
                    (4,),
                )
            ct.store(force, (node, 0), ct.reshape(out_force, (1, 4)))
            if source:
                out_virial = acc_virial.astype(virial.dtype).reshape((1, 16))
                ct.store(virial, (node, 0), out_virial)


def _launch_forward(
    grad: Tensor,
    edge_vec: Tensor,
    edge_index: Tensor,
    dst_order: Tensor,
    dst_row_ptr: Tensor,
    src_order: Tensor,
    src_row_ptr: Tensor,
) -> tuple[Tensor, Tensor]:
    """Launch the destination pass before the source pass on the same stream."""
    n_ext = dst_row_ptr.shape[0] - 1
    if n_ext == 0:
        return grad.new_empty((0, 3)), grad.new_empty((0, 9))
    config = tile_config("force_assembly", device=grad.device)
    # Pad vectors to four lanes and store each virial as a 4 x 4 tile.
    # Return the first three components and the leading 3 x 3 submatrix.
    grad_pad = grad.new_zeros((grad.shape[0], 4))
    grad_pad[:, :3] = grad
    vec_pad = edge_vec.new_zeros((edge_vec.shape[0], 4))
    vec_pad[:, :3] = edge_vec
    force = grad.new_empty((n_ext, 4))
    virial = grad.new_empty((n_ext, 16))
    stream = torch.cuda.current_stream(grad.device)
    for order, row_ptr, source in (
        (dst_order, dst_row_ptr, 0),
        (src_order, src_row_ptr, 1),
    ):
        ct.launch(
            stream,
            (math.ceil(n_ext / NODES_PER_BLOCK),),
            _force_segment,
            (
                grad_pad,
                vec_pad,
                edge_index[source].contiguous(),
                order.to(torch.int32),
                row_ptr.to(torch.int32),
                force,
                virial,
                int(order.numel() == 0),
                source,
                config.tile,
                NODES_PER_BLOCK,
            ),
        )
    return (
        force[:, :3].contiguous(),
        virial.reshape(n_ext, 4, 4)[:, :3, :3].reshape(n_ext, 9).contiguous(),
    )


@torch.library.custom_op("sezm_cutile::edge_force_assembly", mutates_args=())
def edge_force_assembly(
    grad: Tensor,
    edge_vec: Tensor,
    edge_index: Tensor,
    dst_order: Tensor,
    dst_row_ptr: Tensor,
    src_order: Tensor,
    src_row_ptr: Tensor,
) -> tuple[Tensor, Tensor]:
    """Assemble the force and per-atom virial from the per-edge energy gradient.

    Parameters
    ----------
    grad : Tensor
        Per-edge energy gradient with respect to the displacement, ``(E, 3)``.
    edge_vec : Tensor
        Per-edge displacement, ``(E, 3)``.
    edge_index : Tensor
        Source and destination indices with shape (2, E).
    dst_order, dst_row_ptr : Tensor
        Destination-sorted edge order and its CSR offsets over extended atoms.
        An empty order denotes destination-major edge storage.
    src_order, src_row_ptr : Tensor
        Source-sorted edge order and its CSR offsets over extended atoms.

    Returns
    -------
    tuple[Tensor, Tensor]
        Force ``(N_ext, 3)`` and per-atom virial ``(N_ext, 9)``.
    """
    return _launch_forward(
        grad.contiguous(),
        edge_vec.contiguous(),
        edge_index,
        dst_order,
        dst_row_ptr,
        src_order,
        src_row_ptr,
    )


@edge_force_assembly.register_fake
def _(grad, edge_vec, edge_index, dst_order, dst_row_ptr, src_order, src_row_ptr):
    n_ext = dst_row_ptr.shape[0] - 1
    return grad.new_empty((n_ext, 3)), grad.new_empty((n_ext, 9))
