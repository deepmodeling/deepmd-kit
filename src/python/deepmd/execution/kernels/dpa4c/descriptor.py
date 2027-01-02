# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generic graph operators and autograd for compressed degree-wise DPA4C.

The native operator evaluates the complete DPA4C graph descriptor: the tabulated
radial branch and its shared mode profiles, the ordered PairFiLM amplitude, one
destination reduction that produces both envelope masses and every degree-wise
moment, the invariant readout, and the fixed output calibration. Its analytical
backward runs one node-readout VJP and one edge recomputation scan.

In a bridged model, the contact clamp maps each pair separation before
the radial table and cutoff envelope are evaluated. The bond direction
still follows the true geometry. The backward pass propagates the table
and envelope derivatives through the slope of the clamp.

The analytical pair potential of a bridged model has its own cutoff.
Its energy and slope share their exponentials and require no saved state.
The backward edge scan evaluates both, weights the slope by the energy
cotangent of each node, and returns the pair energies separately.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4c.compression.features import (
    compressed_features,
)
from deepmd.dpmodel.descriptor.dpa4c.compression.profile import (
    supports_compression_profile,
)
from deepmd.execution.geometry.csr import (
    attach_edge_csr,
)
from deepmd.execution.kernels.dpa4c.availability import (
    op_available,
)
from deepmd.execution.kernels.dpa4c.shapes import (
    backward_shapes,
    descriptor_shapes,
)
from deepmd.execution.kernels.dpa4c.tables import (
    SCALAR_COUNT,
    SPIN_ARGUMENT_SLOT,
    TABLE_COUNT,
    check_split_tensors,
    compressed_operator_arguments,
)
from deepmd.execution.kernels.matching.composition import (
    fused_operators_enabled,
)
from deepmd.execution.kernels.matching.registration import (
    bind_operator,
    native_atom_types,
)
from deepmd.execution.runtime.target import (
    backend_device_type,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )


def descriptor_supported(descriptor: Any) -> bool:
    """Match the table profile to the target, independently of the readout."""
    if not supports_compression_profile(descriptor):
        return False
    if backend_device_type() == "cpu":
        return descriptor.spin is None
    from deepmd.execution.kernels.device.nv.readout.dpa4c import (
        cuda_shape_available,
    )

    return cuda_shape_available(descriptor)


def single_reduction(descriptor: Any) -> bool:
    """Check whether the graph needs only one reduction of the frozen tables."""
    return not descriptor.has_message_passing() and not descriptor.has_additive_energy()


# The six leading tensors are the edge vectors, endpoints, mask, destination
# permutation and row pointers, and node types. The destination-order flag
# precedes the geometry scalars. The saved tensors start with the opaque state.
_TENSOR_INPUT_COUNT = 6 + TABLE_COUNT
_DESCRIPTOR_INPUT_COUNT = _TENSOR_INPUT_COUNT + 1 + SCALAR_COUNT
_SPIN_SAVED_SLOT = 1 + 6 + SPIN_ARGUMENT_SLOT


def _forward_fake(
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    destination_order: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    *tail: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    first_scalar = TABLE_COUNT + 1
    check_split_tensors(*tail[first_scalar + SCALAR_COUNT :])
    return descriptor_shapes(edge_vec, atype, tail[:TABLE_COUNT], tail[first_scalar])


def _backward_fake(
    descriptor_gradient: torch.Tensor,
    state: torch.Tensor,
    edge_vec: torch.Tensor,
    edge_index: torch.Tensor,
    edge_mask: torch.Tensor,
    destination_order: torch.Tensor,
    destination_row_ptr: torch.Tensor,
    atype: torch.Tensor,
    *tail: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pair_slot = TABLE_COUNT + 1 + SCALAR_COUNT
    check_split_tensors(*tail[pair_slot + 2 :])
    pair_table = tail[pair_slot]
    return (
        *backward_shapes(edge_vec, tail[SPIN_ARGUMENT_SLOT]),
        edge_vec.new_empty(
            (atype.shape[0], 1) if pair_table.numel() else (0,),
            dtype=torch.float64,
        ),
    )


def _setup_context(ctx: Any, inputs: tuple, output: tuple) -> None:
    check_split_tensors(*inputs[_DESCRIPTOR_INPUT_COUNT:])
    ctx.save_for_backward(output[1], *inputs[:_TENSOR_INPUT_COUNT])
    ctx.scalars = inputs[_TENSOR_INPUT_COUNT:_DESCRIPTOR_INPUT_COUNT]
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)


def _backward(
    ctx: Any,
    descriptor_gradient: torch.Tensor,
    state_gradient: torch.Tensor | None,
) -> tuple:
    """Return the coordinate cotangent of one compressed descriptor call.

    Raises
    ------
    RuntimeError
        If the magnetic moment requires a gradient. Reducing the per-edge
        contribution onto its source nodes requires a source CSR, which
        the native descriptor operator does not receive.
    """
    del state_gradient
    tensors = ctx.saved_tensors
    if tensors[_SPIN_SAVED_SLOT].requires_grad:
        raise RuntimeError(
            "Use deepmd.execution.kernels.dpa4c.descriptor.dpa4c_graph_compress "
            "with source CSR topology to compute magnetic forces."
        )
    # This operator differentiates the descriptor alone, without a pair potential.
    no_pair = descriptor_gradient.new_empty(0)
    edge_gradient = torch.ops.deepmd.dpa4c_graph_compress_backward(
        descriptor_gradient,
        *tensors,
        *ctx.scalars,
        no_pair,
        no_pair,
    )[0]
    # An explicit empty tensor list has an empty list of gradient slots.
    return (
        edge_gradient,
        *([] if isinstance(flag, list) else None for flag in ctx.needs_input_grad[1:]),
    )


bind_operator(
    "dpa4c_graph_compress",
    _forward_fake,
    backward=_backward,
    setup_context=_setup_context,
)
bind_operator("dpa4c_graph_compress_backward", _backward_fake)


def reduce_edge_spin_gradient(
    edge_spin_gradient: torch.Tensor,
    source_order: torch.Tensor,
    source_row_ptr: torch.Tensor,
) -> torch.Tensor:
    """Reduce a per-edge magnetic cotangent onto its source nodes.

    The source CSR groups the outgoing edges of a node contiguously, so the
    reduction is a segment sum over a gathered edge axis. That fixes the
    summation order from the topology rather than from arrival order, which an
    atomic scatter would not.

    The permutation is gathered in full rather than sliced to the physical
    edge count. The segments consume only the leading rows, which the source
    grouping already reserves for the physical edges, and reading the count
    off the row pointers would turn a device value into a Python integer that
    symbolic tracing cannot resolve.

    Parameters
    ----------
    edge_spin_gradient
        Per-edge magnetic cotangent with shape ``(E, 3)``.
    source_order
        Source-grouped edge permutation with shape ``(E,)``.
    source_row_ptr
        Source CSR offsets with shape ``(N + 1,)``.

    Returns
    -------
    torch.Tensor
        Per-node magnetic cotangent with shape ``(N, 3)``.
    """
    ordered = torch.index_select(
        edge_spin_gradient,
        0,
        source_order.to(torch.int64),
    )
    return torch.segment_reduce(
        ordered,
        "sum",
        lengths=(source_row_ptr[1:] - source_row_ptr[:-1]).to(torch.int64),
        axis=0,
        unsafe=True,
    )


class _CompressedDescriptor(torch.autograd.Function):
    """Combine on-site and neighbor spin gradients for a magnetic force.

    The operator emits the on-site magnetic gradient per node and the
    neighbour part per edge, because a destination-major scan does not own the
    source of an edge. Reducing the second onto source nodes needs the source
    CSR, which the operator schema does not carry, so the reduction lives here
    where the graph is in scope.
    """

    @staticmethod
    def forward(
        ctx: Any,
        edge_vec: torch.Tensor,
        spin: torch.Tensor,
        source_order: torch.Tensor,
        source_row_ptr: torch.Tensor,
        operator_args: tuple,
    ) -> torch.Tensor:
        descriptor, state = torch.ops.deepmd.dpa4c_graph_compress(
            edge_vec, *operator_args
        )
        tensors = (edge_vec, *operator_args)
        ctx.save_for_backward(
            source_order, source_row_ptr, state, *tensors[:_TENSOR_INPUT_COUNT]
        )
        ctx.scalars = tensors[_TENSOR_INPUT_COUNT:]
        return descriptor

    @staticmethod
    def backward(ctx: Any, descriptor_gradient: torch.Tensor) -> tuple:
        source_order, source_row_ptr, *tensors = ctx.saved_tensors
        no_pair = descriptor_gradient.new_empty(0)
        (
            edge_gradient,
            spin_gradient,
            edge_spin_gradient,
            _pair_energy,
        ) = torch.ops.deepmd.dpa4c_graph_compress_backward(
            descriptor_gradient.contiguous(),
            *tensors,
            *ctx.scalars,
            no_pair,
            no_pair,
        )
        spin_gradient = spin_gradient + reduce_edge_spin_gradient(
            edge_spin_gradient,
            source_order,
            source_row_ptr,
        )
        return edge_gradient, spin_gradient, None, None, None


def graph_arguments(
    descriptor: Any,
    graph: Any,
    atype: torch.Tensor,
    spin: torch.Tensor | None,
) -> tuple:
    """Pack the generic descriptor inputs following the edge vectors."""
    if graph.destination_order is None or graph.destination_row_ptr is None:
        raise ValueError("Compressed DPA4C requires destination CSR topology.")
    return (
        graph.edge_index.contiguous(),
        graph.edge_mask.contiguous(),
        graph.destination_order.contiguous(),
        graph.destination_row_ptr.contiguous(),
        atype,
        *compressed_operator_arguments(descriptor, spin),
        bool(graph.destination_sorted),
        int(descriptor.lmax),
        *descriptor._compression_scalars,
    )


def dpa4c_graph_compress(
    descriptor: Any,
    graph: Any,
    atype: torch.Tensor,
    spin: torch.Tensor | None = None,
    *,
    exchange: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Evaluate the compressed DPA4C graph descriptor.

    Parameters
    ----------
    descriptor
        Compressed DPA4C descriptor.
    graph
        NeighborGraph with optional destination and source permutations.
    atype
        Flat node types with shape ``(N,)``.
    spin
        Per-node magnetic moments with shape ``(N, 3)``, or ``None``.
    exchange
        Refresh halo rows between consecutive message-passing blocks.

    Returns
    -------
    torch.Tensor
        Invariant features with shape ``(N, descriptor.get_dim_out())``
        and the dtype of ``graph.edge_vec``.

    Notes
    -----
    The native descriptor uses destination CSR for the edge scan. Backward
    through magnetic moments also needs source CSR. When the native operator
    cannot evaluate a model, differentiable tensor operations use the same
    frozen radial and type tables.
    """
    atype = native_atom_types(atype)
    magnetic_gradient = spin is not None and spin.requires_grad
    fused = (
        fused_operators_enabled()
        and single_reduction(descriptor)
        and op_available(spin is not None)
        and descriptor_supported(descriptor)
    )
    if not fused:
        return compressed_features(descriptor, graph, atype, spin, exchange=exchange)

    # Group active edges after pair exclusions and cutoff selection.
    if (
        graph.destination_order is None
        or graph.destination_row_ptr is None
        or (
            magnetic_gradient
            and (graph.source_order is None or graph.source_row_ptr is None)
        )
    ):
        graph = attach_edge_csr(graph, atype.shape[0])
    operator_args = graph_arguments(descriptor, graph, atype, spin)
    if magnetic_gradient:
        descriptor_output = _CompressedDescriptor.apply(
            graph.edge_vec.contiguous(),
            spin,
            graph.source_order.contiguous(),
            graph.source_row_ptr.contiguous(),
            operator_args,
        )
    else:
        descriptor_output, _state = torch.ops.deepmd.dpa4c_graph_compress(
            graph.edge_vec.contiguous(),
            *operator_args,
        )
    return descriptor_output.to(graph.edge_vec.dtype)
