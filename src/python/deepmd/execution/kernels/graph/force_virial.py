# SPDX-License-Identifier: LGPL-3.0-or-later
"""CSR force and virial reductions for first-order graph inference.

Both endpoints apply the edge mask because a CSR row may include invalid
edges. The source owns the full virial of an edge. The native schemas use a
symbolic node capacity so traced programs can resize the padded node axis.
"""

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.neighbor.local.graph import (
    NeighborGraph,
    frame_id_from_n_node,
    node_validity_mask,
)
from deepmd.execution.kernels.device.nv.launch.policy import (
    triton_infer_level,
    use_cutile_infer,
)
from deepmd.execution.kernels.matching.composition import (
    fused_operators_enabled,
)
from deepmd.execution.kernels.matching.registration import (
    bind_operator,
    operator_available,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
    is_nvidia,
)
from deepmd.tensors.segments import (
    segment_sum,
)

__all__ = [
    "canonical_edge_force_virial",
    "edge_force_virial",
    "frame_scalar_sum",
    "frame_scalar_sum_available",
    "op_available",
    "try_csr_force_virial",
]


def op_available() -> bool:
    """Whether the backend device carries ``deepmd::edge_force_virial``."""
    return operator_available("edge_force_virial")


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


def _force_outputs(
    g_e: torch.Tensor,
    n_frame: int,
    node_capacity: int,
    want_atom_virial: bool,
    edge_spin_gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # A graph without edges still carries a (0, 3) cotangent when spin is
    # present. Only a rank-one empty tensor denotes the absence of spin.
    if edge_spin_gradient.ndim == 2:
        torch._check(edge_spin_gradient.shape == g_e.shape)
    else:
        torch._check(edge_spin_gradient.shape == (0,))
    return (
        g_e.new_empty(node_capacity, 3),
        g_e.new_empty(node_capacity if want_atom_virial else 0, 3, 3),
        g_e.new_empty(n_frame, 3, 3),
        g_e.new_empty(node_capacity, 3)
        if edge_spin_gradient.ndim == 2
        else g_e.new_empty(0),
    )


def _fake(
    g_e: torch.Tensor,
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    destination_order: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    source_row_ptr: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    edge_spin_gradient: torch.Tensor,
    node_capacity: int,
    want_atom_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _force_outputs(
        g_e,
        n_node_per_frame.shape[0],
        node_capacity,
        want_atom_virial,
        edge_spin_gradient,
    )


def _canonical_fake(
    g_e: torch.Tensor,
    edge_vec: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    edge_spin_gradient: torch.Tensor,
    node_capacity: int,
    want_atom_virial: bool,
    source: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _force_outputs(
        g_e,
        n_node_per_frame.shape[0],
        node_capacity,
        want_atom_virial,
        edge_spin_gradient,
    )


bind_operator("edge_force_virial", _fake)
bind_operator("canonical_edge_force_virial", _canonical_fake)
bind_operator(
    "frame_scalar_sum",
    _frame_scalar_sum_fake,
    backward=_frame_scalar_sum_backward,
    setup_context=_frame_scalar_sum_setup_context,
)


def edge_force_virial(
    g_e: torch.Tensor,
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    destination_order: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    source_row_ptr: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    edge_spin_gradient: torch.Tensor,
    node_capacity: int,
    want_atom_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble force and virial from the per-edge energy gradient.

    Matches the array-API reference up to floating summation order:
    ``force[k] = sum_{dst=k} g_e - sum_{src=k} g_e``, the atom virial is
    attributed full-to-src as ``-g_e (x) edge_vec``, and the per-frame virial
    reduces the (implicit) atom virial over each frame's atoms.

    Parameters
    ----------
    g_e : torch.Tensor
        Per-edge energy gradient with shape (E, 3).
    edge_vec : torch.Tensor
        Per-edge displacement with shape (E, 3), same dtype as ``g_e``.
    edge_index : torch.Tensor
        ``[src, dst]`` node endpoints with shape (2, E), int64. The CSR
        rows determine the incidence lists. Self images contribute to the
        virial and magnetic force but have no positional response.
    edge_mask : torch.Tensor
        Valid-edge mask with shape (E,), bool.
    destination_order, source_order : torch.Tensor
        Edge permutations grouped by destination/source with shape (E,).
        An empty destination permutation denotes destination-major storage.
    destination_row_ptr, source_row_ptr : torch.Tensor
        Destination/source CSR offsets with shape (N + 1,), int64.
    n_node_per_frame : torch.Tensor
        Per-frame node counts with shape (nf,), int64.
    edge_spin_gradient : torch.Tensor
        Per-edge magnetic cotangent with shape (E, 3), or a rank-one empty
        sentinel when the model carries no magnetic degree of freedom.
    node_capacity : int
        Padded node-axis size ``N`` (may be a ``SymInt`` under tracing).
    want_atom_virial : bool
        Whether to materialize the per-atom virial.

    Returns
    -------
    force : torch.Tensor
        Per-atom force with shape (N, 3).
    atom_virial : torch.Tensor
        Per-atom virial with shape (N, 3, 3), or an empty (0, 3, 3) tensor
        when not requested.
    virial : torch.Tensor
        Per-frame virial with shape (nf, 3, 3).
    spin_gradient : torch.Tensor
        Per-source energy derivative with shape (N, 3). Its sum with the
        on-site derivative is negated to obtain the magnetic force.
        Empty when no spin cotangent is supplied.
    """
    return torch.ops.deepmd.edge_force_virial(
        g_e.contiguous(),
        edge_vec.contiguous(),
        edge_index.contiguous(),
        edge_mask.contiguous(),
        destination_order.contiguous(),
        destination_row_ptr.contiguous(),
        source_order.contiguous(),
        source_row_ptr.contiguous(),
        n_node_per_frame,
        edge_spin_gradient.contiguous(),
        node_capacity,
        want_atom_virial,
    )


def canonical_edge_force_virial(
    g_e: torch.Tensor,
    edge_vec: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    source_row_ptr: torch.Tensor,
    source_order: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    edge_spin_gradient: torch.Tensor,
    node_capacity: int,
    want_atom_virial: bool,
    source: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble force and virial from a compact canonical edge stream.

    Parameters
    ----------
    g_e
        Per-edge energy gradient with shape ``(S, 3)``.
    edge_vec
        Per-edge displacement with shape ``(S, 3)``.
    destination_row_ptr, source_row_ptr
        Destination and source CSR offsets with shape ``(N + 1,)``.
    source_order
        Edge storage positions grouped by source with shape ``(S,)``.
    n_node_per_frame
        Per-frame node counts with shape ``(nf,)``.
    edge_spin_gradient
        Per-edge magnetic cotangent with shape ``(S, 3)``, or an empty
        vector with shape ``(0,)`` when spin is absent.
    node_capacity
        Flat node count ``N``.
    want_atom_virial
        Whether to materialize the per-node virial.
    source
        Source indices in edge order. If absent, the operator identifies
        self images from the intersection of the two CSR views.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        Force, optional atom virial, frame virial, and the per-source total of
        the magnetic cotangent, the last a rank-one empty sentinel when no
        spin cotangent was supplied.
    """
    return torch.ops.deepmd.canonical_edge_force_virial(
        g_e.contiguous(),
        edge_vec.contiguous(),
        destination_row_ptr.contiguous(),
        source_row_ptr.contiguous(),
        source_order.contiguous(),
        n_node_per_frame,
        edge_spin_gradient.contiguous(),
        node_capacity,
        want_atom_virial,
        source,
    )


def try_csr_force_virial(
    g_e: torch.Tensor,
    edge_vec: torch.Tensor,
    graph: NeighborGraph,
    *,
    node_capacity: int,
    do_atomic_virial: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None:
    """Reduce both endpoints of a full-neighborhood graph when CSR is available.

    Both CSR views must span the requested node axis. A padded graph can
    request a shorter axis containing just the nodes in the frame counts.
    Return force, optional atomic virial and frame virial, or ``None`` when
    the topology or target requires the array implementation.
    """
    destination_order = graph.destination_order
    destination_row_ptr = graph.destination_row_ptr
    source_order, source_row_ptr = graph.source_order, graph.source_row_ptr
    if (
        (destination_order is None and not graph.destination_sorted)
        or destination_row_ptr is None
        or source_order is None
        or source_row_ptr is None
        or destination_row_ptr.shape[0] != node_capacity + 1
        or source_row_ptr.shape[0] != node_capacity + 1
    ):
        return None
    if graph.destination_sorted:
        destination_order = graph.edge_index.new_empty(0)
    n_node = graph.n_node
    if fused_operators_enabled() and op_available():
        force, atom_virial, virial, _ = edge_force_virial(
            g_e,
            edge_vec,
            graph.edge_index,
            graph.edge_mask,
            destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
            n_node,
            edge_vec.new_empty(0),
            node_capacity,
            do_atomic_virial,
        )
    else:
        if not is_nvidia(backend_device_type()):
            return None
        if g_e.is_cuda and use_cutile_infer():
            from deepmd.execution.kernels.device.nv.graph.cutile_force import (
                edge_force_assembly,
                supports_extent,
            )

            if not supports_extent(node_capacity, g_e.shape[0]):
                return None
        elif triton_infer_level() >= 1:
            from deepmd.execution.kernels.device.nv.graph.triton_force import (
                edge_force_assembly,
            )
        else:
            return None

        # A CSR row can include excluded edges. Mask both factors before
        # the unmasked reduction so their outer product is exactly zero.
        active = graph.edge_mask[:, None]
        force, atom_virial_flat = edge_force_assembly(
            torch.where(active, g_e, 0.0),
            torch.where(active, edge_vec.detach(), 0.0),
            graph.edge_index,
            destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
        )
        atom_virial = atom_virial_flat.reshape(-1, 3, 3)
        frame_id = frame_id_from_n_node(n_node, force.shape[0])
        virial = segment_sum(atom_virial, frame_id, n_node.shape[0])
    return force, atom_virial if do_atomic_virial else None, virial
