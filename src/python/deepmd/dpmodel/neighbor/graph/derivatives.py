# SPDX-License-Identifier: LGPL-3.0-or-later
"""Scatter the derivatives of directed edges and unordered pairs.

For a displacement ``r_src - r_dst`` with energy gradient ``g``, the force
contributions are ``-g`` on the source and ``+g`` on the destination.
The virial is the negative outer product of the gradient and displacement.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import array_api_compat

from .graph import (
    frame_id_from_n_node,
)
from .segment import (
    segment_sum,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )


def edge_force_virial(
    g_e: Array,
    edge_vec: Array,
    edge_index: Array,
    edge_mask: Array,
    n_node: Array,
    node_capacity: int | None = None,
    *,
    compute_virial: bool = True,
    virial_precision: object | None = None,
    ignore_self_force: bool = False,
) -> tuple[Array, Array | None, Array | None]:
    """Compute forces and virials from directed edge gradients.

    Assign each edge virial to its source atom, then sum atomic virials
    within each frame. Frame sizes and edge counts can vary independently.

    Parameters
    ----------
    g_e
        (E, 3) per-edge gradient ``dE/d(edge_vec)``.
    edge_vec
        (E, 3) per-edge displacement ``r_src - r_dst``, zero for padding.
    edge_index
        (2, E) ``[src, dst]`` node endpoints of each edge.
    edge_mask
        (E,) validity mask. Masked edges contribute neither force nor virial.
    n_node
        (nf,) node counts. Frames occupy consecutive blocks before padding.
    node_capacity
        Node axis length N, defaulting to ``sum(n_node)``. Padding nodes
        receive zero force and virial.
    compute_virial
        Whether to assemble the per-atom and frame virials. Both are
        ``None`` when only forces are requested.
    virial_precision
        Accumulation dtype for the frame virial. The default uses the
        per-atom virial dtype.
    ignore_self_force
        Cancel the two force terms of edges sharing an owner before the
        scatter. Their periodic translations still contribute to the virial.

    Returns
    -------
    force
        (N, 3) per-node force.
    atom_virial
        (N, 3, 3) per-node virial.
    virial
        (nf, 3, 3) per-frame virial.
    """
    return _displacement_derivatives(
        g_e,
        edge_vec if compute_virial else None,
        edge_index,
        edge_mask,
        n_node,
        node_capacity,
        split_virial=False,
        virial_precision=virial_precision,
        ignore_self_force=ignore_self_force,
    )


def pair_force_virial(
    g_p: Array,
    pair_vec: Array,
    pair_index: Array,
    pair_mask: Array,
    n_node: Array,
    node_capacity: int | None = None,
    *,
    compute_virial: bool = True,
) -> tuple[Array, Array | None, Array | None]:
    """Compute forces and virials from unordered pairs listed once per frame.

    Each endpoint receives half the pair virial, independent of the order
    of the two atoms. Atomic virials are summed separately for each frame.

    Parameters
    ----------
    g_p
        (P, 3) per-pair gradient ``dE/d(pair_vec)``.
    pair_vec
        (P, 3) per-pair displacement ``r_src - r_dst``.
    pair_index
        (2, P) ``[src, dst]`` node endpoints of each pair.
    pair_mask
        (P,) validity mask. Masked pairs contribute neither force nor virial.
    n_node
        (nf,) per-frame node counts.
    node_capacity
        Node axis length N, defaulting to ``sum(n_node)``. Padding nodes
        receive zero force and virial.
    compute_virial
        Whether to assemble the per-atom and frame virials. Both are
        ``None`` when only forces are requested.

    Returns
    -------
    force
        (N, 3) per-node force.
    atom_virial
        (N, 3, 3) per-node virial, half of each pair virial per endpoint.
    virial
        (nf, 3, 3) per-frame virial.
    """
    return _displacement_derivatives(
        g_p,
        pair_vec if compute_virial else None,
        pair_index,
        pair_mask,
        n_node,
        node_capacity,
        split_virial=True,
    )


def _displacement_derivatives(
    gradient: Array,
    vector: Array | None,
    index: Array,
    mask: Array,
    n_node: Array,
    node_capacity: int | None,
    *,
    split_virial: bool,
    virial_precision: object | None = None,
    ignore_self_force: bool = False,
) -> tuple[Array, Array | None, Array | None]:
    """Scatter signed endpoint forces and, when a vector is supplied, virials."""
    xp = array_api_compat.array_namespace(gradient)
    # A supplied capacity remains symbolic under export; converting it to int
    # would specialize the dynamic node axis to the trace sample.
    n_out = node_capacity if node_capacity is not None else int(xp.sum(n_node))
    nf = n_node.shape[0]
    if isinstance(n_out, int) and n_out == 0:
        # Discard guards without detaching empty outputs from the energy tape.
        g = gradient[:0, ...]
        src = dst = index[0, :0]
        if vector is not None:
            vector = vector[:0, ...]
    else:
        # Modulo leaves real endpoints unchanged and bounds masked sentinels after
        # export removes symbolic equalities between the input and output axes.
        g = gradient * xp.astype(mask[:, None], gradient.dtype)
        src = index[0, ...] % n_out
        dst = index[1, ...] % n_out
    # Forces between two sites of one owner cancel identically. Keeping
    # them in the sums can obscure smaller contributions from other atoms.
    pair_force = (
        xp.where((src != dst)[:, None], g, xp.zeros_like(g)) if ignore_self_force else g
    )
    force = segment_sum(pair_force, dst, n_out) - segment_sum(pair_force, src, n_out)
    if vector is None:
        return force, None, None

    # The gradient index is first in the virial outer product.
    outer = g[:, :, None] * vector[:, None, :]
    if split_virial:
        half = -0.5 * outer
        atom_virial = segment_sum(half, src, n_out) + segment_sum(half, dst, n_out)
    else:
        atom_virial = segment_sum(-outer, src, n_out)
    # Both endpoints share a frame. Reducing the N nodes instead of the E
    # edges avoids contended updates to the same per-frame accumulator.
    node_frame = frame_id_from_n_node(n_node, n_total=n_out)
    values = atom_virial
    if virial_precision is not None:
        values = xp.astype(values, virial_precision, copy=False)
    virial = segment_sum(values, node_frame, nf)
    return force, atom_virial, virial
