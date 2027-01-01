# SPDX-License-Identifier: LGPL-3.0-or-later
"""Host evaluation and tracing rules for the compact DPA4C operators."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.atomic_model.geometry import (
    mask_graph_spin,
)
from deepmd.dpmodel.descriptor.dpa4c_nn.compressed import (
    ReferenceInputs,
    pullback_operand,
)
from deepmd.dpmodel.descriptor.dpa4c_nn.tables import (
    SCALAR_COUNT,
    SPIN_ARGUMENT_SLOT,
    TABLE_COUNT,
    check_split_tensors,
)
from deepmd.execution.kernels.dispatch import (
    bind_operator,
)
from deepmd.execution.neighbor.canonical_graph import (
    canonical_cpu_topology,
)

from .shapes import (
    backward_shapes,
    descriptor_shapes,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

# The compact descriptor takes the edge vectors, source indices, destination
# pointers and node types before its tables. The fused operators insert the
# source CSR and frame counts before the node types.
_DESCRIPTOR_TAIL_COUNT = TABLE_COUNT + SCALAR_COUNT
_DESCRIPTOR_ARGUMENT_COUNT = 4 + _DESCRIPTOR_TAIL_COUNT
_ENERGY_FORCE_TAIL_COUNT = _DESCRIPTOR_TAIL_COUNT + 15
_LONG_RANGE_TAIL_COUNT = _DESCRIPTOR_TAIL_COUNT + 32

# Single-contribution limit in eV/Å for the CUDA fixed-point force sums.
_FORCE_FIXED_LIMIT = 2.0**30
_FORCE_FIXED_TOTAL_LIMIT = 2.0**31


def _force_out_of_range(values: torch.Tensor, limit: float) -> torch.Tensor:
    return (~(values.abs() < limit)).any(1)


def _total_out_of_range(total: torch.Tensor) -> torch.Tensor:
    limit = _FORCE_FIXED_TOTAL_LIMIT
    return ((total < -limit) | (total >= limit)).any(1)


def _forward_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    *tail: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    check_split_tensors(*tail[_DESCRIPTOR_TAIL_COUNT:])
    return descriptor_shapes(edge_vec, atype, tail[:TABLE_COUNT], tail[TABLE_COUNT])


def _backward_fake(
    descriptor_gradient: torch.Tensor,
    state: torch.Tensor,
    edge_vec: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    check_split_tensors(*args[_DESCRIPTOR_ARGUMENT_COUNT - 1 :])
    return backward_shapes(edge_vec, args[3 + SPIN_ARGUMENT_SLOT])


def _energy_force_shapes(
    edge_vec: torch.Tensor,
    n_node: torch.Tensor,
    atype: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Allocate independent energy, force, virial and mask outputs."""
    nodes = atype.shape[0]
    frames = n_node.shape[0]
    return (
        edge_vec.new_empty(frames, 1, dtype=torch.float64),
        edge_vec.new_empty(nodes, 1, dtype=torch.float64),
        edge_vec.new_empty(nodes, 3, dtype=torch.float64),
        edge_vec.new_empty(frames, 3, 3, dtype=torch.float64),
        edge_vec.new_empty(nodes, 3, 3, dtype=torch.float32),
        edge_vec.new_empty(nodes, dtype=torch.int32),
    )


def _energy_force_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    n_node: torch.Tensor,
    n_local: torch.Tensor,
    atype: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, ...]:
    check_split_tensors(*args[_ENERGY_FORCE_TAIL_COUNT:])
    return _short_range_shapes(edge_vec, n_node, atype, args[SPIN_ARGUMENT_SLOT])


def _short_range_shapes(
    edge_vec: torch.Tensor,
    n_node: torch.Tensor,
    atype: torch.Tensor,
    spin: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Insert the magnetic force before the ownership mask for short-range models."""
    *values, mask = _energy_force_shapes(edge_vec, n_node, atype)
    magnetic = (
        edge_vec.new_empty(atype.shape[0], 3, dtype=torch.float64)
        if spin.ndim == 2
        else edge_vec.new_empty((0,), dtype=torch.float32)
    )
    return (*values, magnetic, mask)


def _long_range_energy_force_fake(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    n_node: torch.Tensor,
    n_local: torch.Tensor,
    atype: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, ...]:
    check_split_tensors(*args[_LONG_RANGE_TAIL_COUNT:])
    return _energy_force_shapes(edge_vec, n_node, atype)


def _cpu_energy_force(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    n_node: torch.Tensor,
    n_local: torch.Tensor,
    atype: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, ...]:
    """Reference sequence of the fused operator, evaluated in one run.

    The force and the virial are assembled by index reduction in fp64. The
    per-atom virial is attributed to the source nodes that the source CSR
    lists, and is zero when two-entry placeholders take the place of the CSR.
    A nonfinite frame energy or virial sets all forces of that frame to NaN,
    including magnetic forces.
    """
    from deepmd.dpmodel.neighbor.graph import (
        frame_id_from_n_node,
        node_ownership_mask,
        node_validity_mask,
    )

    check_split_tensors(*args[_ENERGY_FORCE_TAIL_COUNT:])
    node_count = atype.shape[0]
    edge_storage = edge_vec.shape[0]
    device = edge_vec.device
    complete = (
        source_row_ptr.numel() == node_count + 1
        and source_order.numel() == edge_storage
    )
    if not complete and not (source_row_ptr.numel() == 2 and source_order.numel() == 2):
        raise RuntimeError(
            "dpa4c_canonical_compress_energy_force: the source CSR must hold "
            f"{node_count + 1} row pointers and {edge_storage} positions, or two "
            "entries each to decline the per-atom virial; got "
            f"{source_row_ptr.numel()} and {source_order.numel()}"
        )
    if node_count == 0:
        # An empty node axis still requires zero frame totals.
        outputs = _short_range_shapes(edge_vec, n_node, atype, args[SPIN_ARGUMENT_SLOT])
        outputs[0].zero_()
        outputs[3].zero_()
        return outputs
    in_frame = node_validity_mask(n_node, node_count)
    real = in_frame & (atype >= 0)
    frame_id = frame_id_from_n_node(n_node, n_total=node_count)
    mask = real & node_ownership_mask(n_node, n_local, node_count, frame_id=frame_id)
    atype = torch.where(real, atype, torch.zeros_like(atype))
    descriptor_args = list(args[:_DESCRIPTOR_TAIL_COUNT])
    spin = descriptor_args[SPIN_ARGUMENT_SLOT]
    if spin.ndim == 2:
        descriptor_args[SPIN_ARGUMENT_SLOT] = mask_graph_spin(spin, real)
    seed = mask.to(torch.float64)
    # The reference reads cutoffs from the block records and uses only
    # forward fitting matrices. The tile and routes apply to CUDA kernels.
    ws, bs, resnets, w_head, b_head, bias_atom_e, act, _tile, pair_table = args[
        _DESCRIPTOR_TAIL_COUNT : _DESCRIPTOR_TAIL_COUNT + 9
    ]
    if len(ws) == len(bs) + 1:
        ws = ws[:-1]
    (
        _routes,
        blocks,
        halo_send,
        halo_swaps,
        communicator,
        _block_rcut,
    ) = (*args[_DESCRIPTOR_TAIL_COUNT + 9 :], *(None,) * 6)[:6]
    inputs = _cpu_inputs(
        edge_vec,
        source,
        destination_row_ptr,
        atype,
        *descriptor_args,
        blocks_record=blocks,
        exchange=_self_swap_exchange(halo_send, halo_swaps, communicator, n_local),
    )
    descriptor = inputs.descriptor()
    energy, saved = torch.ops.deepmd.graph_fitting(
        descriptor, atype, ws, bs, resnets, w_head, b_head, bias_atom_e, act
    )
    gradient = torch.ops.deepmd.graph_fitting_backward(
        seed.reshape(-1, 1), saved, ws, bs, resnets, w_head, act
    )
    edge_gradient, spin_gradient, edge_spin_gradient, pair_energy = inputs.cotangents(
        gradient, pair_table, seed
    )
    if pair_table.numel():
        energy = energy + pair_energy
    atom_energy = energy * seed[:, None]

    g = edge_gradient.to(torch.float64)
    vector = inputs.edge_vec.to(torch.float64)[:, None, :]
    outer = -(g[:, :, None] * vector)
    source_index, destination_index = inputs.edge_index
    # A periodic self-image changes under strain, but its displacement
    # is invariant under translation of its node. Retain nonfinite diagnostics.
    self_image = source_index == destination_index
    g = torch.where(self_image[:, None] & g.isfinite(), 0.0, g)
    destination_force = torch.zeros(
        node_count, 3, dtype=torch.float64, device=device
    ).index_add_(0, destination_index, g)
    force = destination_force.clone().index_add_(0, source_index, -g)
    # The fixed-point sums include edge contributions and destination
    # row totals. The on-site spin gradient enters after conversion to fp64.
    out_of_range = _force_out_of_range(destination_force, _FORCE_FIXED_LIMIT)
    out_of_range |= _total_out_of_range(force)
    out_of_range[source_index[_force_out_of_range(g, _FORCE_FIXED_LIMIT)]] = True
    if spin_gradient.ndim == 2:
        spin_edges = edge_spin_gradient.to(torch.float64)
        spin_force = torch.zeros_like(force).index_add_(0, source_index, spin_edges)
        out_of_range |= _total_out_of_range(spin_force)
        outside = _force_out_of_range(spin_edges, _FORCE_FIXED_LIMIT)
        out_of_range[source_index[outside]] = True
        force_mag = -(spin_gradient.to(torch.float64) + spin_force)
    else:
        force_mag = spin_gradient.new_empty((0,), dtype=torch.float32)
    atom_energy[out_of_range] = torch.nan
    node_virial = torch.zeros(
        node_count, 3, 3, dtype=torch.float64, device=device
    ).index_add_(0, destination_index, outer)
    # Padding nodes past the last frame belong to none: they enter no frame
    # total, as in the CUDA operator.
    virial = torch.zeros(
        n_node.shape[0], 3, 3, dtype=torch.float64, device=device
    ).index_add_(0, frame_id[in_frame], node_virial[in_frame])
    frame_energy = torch.zeros(
        n_node.shape[0], 1, dtype=torch.float64, device=device
    ).index_add_(0, frame_id[in_frame], atom_energy[in_frame])
    atom_virial = torch.zeros(node_count, 3, 3, dtype=torch.float64, device=device)
    if complete:
        listed = source_row_ptr[1:] - source_row_ptr[:-1]
        rows = torch.repeat_interleave(
            torch.arange(node_count, dtype=torch.int64, device=device), listed
        )
        positions = source_order[: int(source_row_ptr[-1])].to(torch.int64)
        atom_virial.index_add_(0, rows, outer[positions])
    # A fixed-point force cannot carry a non-finite value through the CUDA
    # operator, which marks the forces of a broken frame instead; padding
    # nodes past the last frame belong to none.
    broken = ~(
        torch.isfinite(frame_energy).all(1) & torch.isfinite(virial).flatten(1).all(1)
    )
    node_broken = broken[frame_id] & in_frame
    force[node_broken] = torch.nan
    if force_mag.ndim == 2:
        force_mag[node_broken] = torch.nan
    return (
        frame_energy,
        atom_energy,
        force,
        virial,
        atom_virial.to(torch.float32),
        force_mag,
        mask.to(torch.int32),
    )


def _self_swap_exchange(
    send_nodes: torch.Tensor | None,
    swaps: torch.Tensor | None,
    communicator: torch.Tensor | None,
    n_local: torch.Tensor,
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Use the common border exchange and its adjoint for a single CPU domain."""
    from deepmd.execution.runtime.communication import (
        BorderPlan,
    )

    if swaps is None and send_nodes is None and communicator is None:
        return None
    if swaps is None or send_nodes is None or communicator is None:
        raise RuntimeError(
            "A border plan requires send nodes, swaps and a communicator."
        )
    if communicator.numel() != 1 or int(communicator.item()) != 0:
        raise RuntimeError(
            "The CPU reference requires a single domain and a zero communicator."
        )
    if swaps.numel() == 0:
        return None
    if n_local.numel() != 1 or swaps.ndim != 2 or swaps.shape[1] != 5:
        raise RuntimeError("A halo requires one frame and a five-column swap table.")
    if int(swaps[0, 4]) != int(n_local[0]):
        raise RuntimeError("The first halo row must follow the owned nodes.")
    # The exchange adjoint saves its plan alongside the descriptor inputs.
    with torch.inference_mode(False):
        return BorderPlan(
            pullback_operand(send_nodes),
            pullback_operand(swaps),
            pullback_operand(communicator),
        ).exchange


def _cpu_inputs(
    edge_vec: torch.Tensor,
    source: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    *tail: Any,
    blocks_record: torch.Tensor | None = None,
    exchange: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> ReferenceInputs:
    """Decode the compact topology and table arguments for the CPU reference."""
    # The storage suffix has no endpoints, including on an empty node axis.
    count = int(destination_row_ptr[-1])
    edge_index, edge_mask, _ = canonical_cpu_topology(
        source[:count], destination_row_ptr
    )
    return ReferenceInputs.from_tables(
        edge_vec[:count],
        edge_index,
        edge_mask,
        atype,
        *tail,
        blocks_record=blocks_record,
        exchange=exchange,
    )


def _cpu_forward(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
    check_split_tensors(*args[_DESCRIPTOR_ARGUMENT_COUNT:])
    return _cpu_inputs(*args[:_DESCRIPTOR_ARGUMENT_COUNT]).forward()


def _cpu_backward(
    descriptor_gradient: torch.Tensor,
    state: torch.Tensor,
    *args: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    check_split_tensors(*args[_DESCRIPTOR_ARGUMENT_COUNT:])
    inputs = _cpu_inputs(*args[:_DESCRIPTOR_ARGUMENT_COUNT])
    edge, spin, edge_spin, _ = inputs.cotangents(descriptor_gradient)
    tail = args[0].shape[0] - edge.shape[0]
    if tail:
        edge = torch.nn.functional.pad(edge, (0, 0, 0, tail))
        if edge_spin.ndim == 2:
            edge_spin = torch.nn.functional.pad(edge_spin, (0, 0, 0, tail))
    return edge.contiguous(), spin.contiguous(), edge_spin.contiguous()


def _cpu_backward_inplace(
    *args: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gradients = _cpu_backward(*args)
    args[1].zero_()
    return gradients


bind_operator("dpa4c_canonical_compress", _forward_fake, _cpu_forward)
bind_operator("dpa4c_canonical_compress_backward", _backward_fake, _cpu_backward)
bind_operator(
    "dpa4c_canonical_compress_backward_inplace",
    _backward_fake,
    _cpu_backward_inplace,
)
bind_operator(
    "dpa4c_canonical_compress_energy_force", _energy_force_fake, _cpu_energy_force
)
bind_operator(
    "dpa4c_canonical_compress_long_range_energy_force",
    _long_range_energy_force_fake,
)
