# SPDX-License-Identifier: LGPL-3.0-or-later
"""3-body angle graph: pairs of edges sharing a center within a_rcut.

Angles reference edges (angle_index into [0,E)); edge_vec stays the only
geometry leaf. a_sel is normalization-only (not a truncation), and a_rcut
filters the edges passed to center_edge_pairs.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import array_api_compat

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import Array

import dataclasses

from deepmd.dpmodel.array_api import (
    xp_nonempty_count,
    xp_take_rows,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)

from .graph import (
    GraphLayout,
    NeighborGraph,
    pad_and_guard_angles,
)
from .pairs import (
    center_edge_pairs,
)
from .segment import (
    segment_sum,
)


def build_angle_index(
    edge_index: Array,
    edge_vec: Array,
    edge_mask: Array,
    n_total: int,
    a_rcut: float,
    *,
    ordered: bool = False,
    include_self: bool = False,
    layout: GraphLayout | None = None,
) -> tuple[Array, Array]:
    """Build angle index for 3-body terms.

    Parameters
    ----------
    edge_index : Array
        Shape (2, E) [src, dst] SoA edge indices.
    edge_vec : Array
        Shape (E, 3) edge vectors (neighbor - center).
    edge_mask : Array
        Shape (E,) boolean validity mask for edges.
    n_total : int
        Total number of nodes.
    a_rcut : float
        Angle cutoff. Only edges with norm < a_rcut participate in angles.
    ordered : bool, optional
        If True, include both (a, b) and (b, a) pairs (ordered pairs).
    include_self : bool, optional
        If True, include self-angle pairs (a, a).
    layout : GraphLayout or None, optional
        A positive static angle capacity requires at least one edge slot.
        Dynamic layouts omit guard angles when the edge axis is empty.

    Returns
    -------
    angle_index : Array
        Shape (2, A) index pairs into the edge list.
    angle_mask : Array
        Shape (A,) boolean mask for valid angles.
    """
    xp = array_api_compat.array_namespace(edge_index)
    cap = layout.angle_capacity if layout is not None else None
    n_edges = edge_index.shape[1]
    if cap is not None and cap > 0 and n_edges == 0:
        raise ValueError(f"angle_capacity={cap} requires at least one edge slot")
    # DPA3 uses a strict angular cutoff even when the edge cutoff is inclusive.
    dist = safe_for_vector_norm(edge_vec, axis=-1)  # (E,)
    a_edge_mask = xp.astype(edge_mask, xp.bool) & (dist < a_rcut)
    # Compact enumeration drops invalid pairs before any capacity padding.
    q_e, k_e, _ = center_edge_pairs(
        edge_index[1, :],
        a_edge_mask,
        n_total,
        include_self=include_self,
        ordered=ordered,
    )
    angle_index = xp.stack([q_e, k_e], axis=0)  # (2, A_real)
    return pad_and_guard_angles(
        angle_index, cap, min_angles=xp_nonempty_count(n_edges, 2)
    )


def attach_angles(
    graph: NeighborGraph,
    a_rcut: float,
    *,
    ordered: bool = False,
    include_self: bool = False,
    layout: GraphLayout | None = None,
) -> NeighborGraph:
    """Attach angle_index/angle_mask to an existing edge-only NeighborGraph.

    Parameters
    ----------
    graph : NeighborGraph
        Input graph (edge fields must be populated).
    a_rcut : float
        Angle cutoff radius. Only edges with norm < a_rcut participate.
    ordered : bool, optional
        If True, include both (a, b) and (b, a) angle pairs.
    include_self : bool, optional
        If True, include self-angle pairs (a, a).
    layout : GraphLayout or None, optional
        If provided, uses layout.angle_capacity and layout.node_capacity.
        Positive angle capacity requires at least one edge slot for padding.

    Returns
    -------
    NeighborGraph
        A new NeighborGraph with angle_index and angle_mask populated;
        all edge/node fields are unchanged.
    """
    xp = array_api_compat.array_namespace(graph.edge_index)
    if layout is not None and layout.node_capacity is not None:
        n_total = layout.node_capacity
    else:
        n_total = int(xp.sum(graph.n_node))
    ai, am = build_angle_index(
        graph.edge_index,
        graph.edge_vec,
        graph.edge_mask,
        n_total,
        a_rcut,
        ordered=ordered,
        include_self=include_self,
        layout=layout,
    )
    return dataclasses.replace(graph, angle_index=ai, angle_mask=am)


def graph_angle_cos(
    angle_index: Array | tuple[Array, Array],
    edge_vec: Array,
    eps: float = 1e-6,
    *,
    length: Array | None = None,
) -> Array:
    """Compute the regularized cosine for each pair of edge vectors.

    Parameters
    ----------
    angle_index
        Edge indices with shape (2, A) or a pair of arrays with shape (A,).
    edge_vec
        Neighbor displacements with shape (E, 3).
    eps
        Added to each norm. The cosine is scaled by ``1 - eps``.
    length
        Optional differentiable norms of ``edge_vec`` with shape (E, 1).

    Returns
    -------
    Array
        Cosines with shape (A,). Padded pairs require masking before reduction.
    """
    xp = array_api_compat.array_namespace(edge_vec)
    if length is None:
        length = safe_for_vector_norm(edge_vec, axis=-1, keepdims=True)
    # Each edge can participate in many pairs. Normalize on the edge axis.
    unit = edge_vec / (length + eps)
    if isinstance(angle_index, tuple):
        first, second = angle_index
    else:
        first, second = angle_index[0, :], angle_index[1, :]
    va = xp_take_rows(unit, first)
    vb = xp_take_rows(unit, second)
    return xp.sum(va * vb, axis=-1) * (1.0 - eps)


def angle_to_edge_sum(data: Array, angle_index: Array, num_edges: int) -> Array:
    """Aggregate per-angle data to the angle's query edge (edge_a).

    Unlike ``edge_force_virial``, this does NOT take an ``angle_mask`` and
    does not zero padding internally: guard angles point at edge
    ``pad_value`` (an in-range real edge, e.g. edge 0), so their ``data``
    lands on that edge unless already zeroed. Callers MUST zero ``data`` at
    padded angle slots (``data * angle_mask``) before calling this.

    Parameters
    ----------
    data : Array
        Shape (A,) or (A, ...) per-angle data to aggregate. Must already be
        zero at padded (``angle_mask == False``) slots.
    angle_index : Array
        Shape (2, A) angle index pairs into edges.
    num_edges : int
        Total number of edges (E).

    Returns
    -------
    Array
        Shape (E,) or (E, ...) aggregated per-edge data.
    """
    return segment_sum(data, angle_index[0, :], num_edges)


def angle_to_node_sum(
    data: Array, angle_index: Array, edge_index: Array, num_nodes: int
) -> Array:
    """Aggregate per-angle data to the shared center (dst of edge_a).

    Unlike ``edge_force_virial``, this does NOT take an ``angle_mask`` and
    does not zero padding internally: guard angles point at node
    ``edge_index[1, pad_value]`` (an in-range real node), so their ``data``
    lands on that node unless already zeroed. Callers MUST zero ``data`` at
    padded angle slots (``data * angle_mask``) before calling this.

    Parameters
    ----------
    data : Array
        Shape (A,) or (A, ...) per-angle data to aggregate. Must already be
        zero at padded (``angle_mask == False``) slots.
    angle_index : Array
        Shape (2, A) angle index pairs into edges.
    edge_index : Array
        Shape (2, E) edge indices [src, dst].
    num_nodes : int
        Total number of nodes (N).

    Returns
    -------
    Array
        Shape (N,) or (N, ...) aggregated per-node data.
    """
    xp = array_api_compat.array_namespace(data)
    center = xp.take(edge_index[1, :], angle_index[0, :], axis=0)
    return segment_sum(data, center, num_nodes)


def angle_padding_fraction(graph: NeighborGraph) -> float:
    """Return the fraction of angle slots that are padding (guard entries).

    Parameters
    ----------
    graph : NeighborGraph
        A graph with ``angle_mask`` set (i.e., after :func:`attach_angles`
        with a static ``GraphLayout.angle_capacity``).

    Returns
    -------
    float
        ``1 - A_real / A_max`` where ``A_real`` is the count of valid angles
        and ``A_max`` is ``angle_mask.shape[0]``.  Returns ``0.0`` when the
        mask is empty.
    """
    if graph.angle_mask is None:
        return 0.0
    xp = array_api_compat.array_namespace(graph.angle_mask)
    total = graph.angle_mask.shape[0]
    if total == 0:
        return 0.0
    real = int(xp.sum(xp.astype(graph.angle_mask, xp.int64)))
    return 1.0 - real / total
