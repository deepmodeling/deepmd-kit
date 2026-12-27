# SPDX-License-Identifier: LGPL-3.0-or-later
"""Assemble per-node force and virial from a per-edge gradient g_e = dE/d(edge_vec).

The autograd that produces g_e (grad(E, edge_vec)) is wired in the torch/jax
backend later; this pure-array-API assembly is shared by all backends.

Conventions (see the unified edge-nlist design discussion, wanghan-iapcm/deepmd-kit#4):
  edge_vec_e = r_src - r_dst ;  F_k = sum_{dst=k} g - sum_{src=k} g
  per-edge virial w_e = -g_e (x) edge_vec_e
  atom virial attributed FULL-TO-src (canonical TF==pt-legacy convention);
  a pair set (pair_force_virial) splits its pair virial evenly between the
  two endpoints instead
  per-frame virial = sum over the edges of that frame of w_e  (DeePMD virials
  are per frame; a multi-frame NeighborGraph must NOT collapse frames)
Padding/guard edges (edge_mask == 0) are zeroed before any scatter.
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
) -> tuple[Array, Array | None, Array | None]:
    """Assemble per-node force/atom-virial and PER-FRAME virial from ``g_e``.

    Handles the fully general layout: multi-frame, RAGGED (different per-frame
    node and edge counts), padding/guard EDGES (``edge_mask == 0``), and a padded
    NODE axis (``node_capacity`` > ``sum(n_node)``).

    Parameters
    ----------
    g_e
        (E, 3) per-edge gradient ``dE/d(edge_vec)``.
    edge_vec
        (E, 3) per-edge displacement ``r_src - r_dst``; padding edges are zero.
    edge_index
        (2, E) ``[src, dst]`` node endpoints of each edge.
    edge_mask
        (E,) boolean valid-edge mask; padding/guard edges (``False``) are zeroed
        before any scatter.
    n_node
        (nf,) per-frame REAL node counts. Real nodes occupy the compact prefix
        ``[0, sum(n_node))`` frame-major; ``nf = n_node.shape[0]``.
    node_capacity
        Size of the (possibly padded) node axis ``N``. ``None`` => ``sum(n_node)``
        (no node padding — the torch/eager case). When set (jax static ``N_max``),
        force/atom_virial are sized to it; padding nodes (never referenced by an
        edge) get zero. Frame assignment is unaffected (padding nodes are not
        ``dst`` of any real edge).
    compute_virial
        Whether to assemble the per-atom and frame virials. Both are
        ``None`` when only forces are requested.

    Returns
    -------
    force
        (N, 3) per-node force.
    atom_virial
        (N, 3, 3) per-node virial, full-to-``src`` attribution.
    virial
        (nf, 3, 3) PER-FRAME virial. A multi-frame graph keeps each frame's
        virial separate (DeePMD virials are per frame); edges are assigned to a
        frame via the frame of their ``dst`` node.
    """
    return _displacement_derivatives(
        g_e,
        edge_vec if compute_virial else None,
        edge_index,
        edge_mask,
        n_node,
        node_capacity,
        split_virial=False,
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
    """Assemble per-node force/atom-virial and PER-FRAME virial of a pair set.

    A pair set lists every unordered pair once (see
    :class:`~deepmd.dpmodel.neighbor.graph.pair_graph.PairGraph`), so its
    per-pair gradient ``g_p = dE/d(pair_vec)`` acts on both endpoints:
    ``pair_vec = r_src - r_dst`` gives ``F_dst += g_p`` and ``F_src -= g_p``,
    as for an edge. The pair virial ``w = -g_p (x) pair_vec`` is split evenly
    between the two endpoints, which keeps the atomic virial independent of
    the order in which a pair is listed; its per-frame sum is the sum of
    ``w`` over the pairs of that frame.

    Parameters
    ----------
    g_p
        (P, 3) per-pair gradient ``dE/d(pair_vec)``.
    pair_vec
        (P, 3) per-pair displacement ``r_src - r_dst``.
    pair_index
        (2, P) ``[src, dst]`` node endpoints of each pair.
    pair_mask
        (P,) boolean real-pair mask; guard pairs (``False``) are zeroed
        before any scatter.
    n_node
        (nf,) per-frame node counts.
    node_capacity
        Size of the node axis ``N``; ``None`` takes ``sum(n_node)``.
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
) -> tuple[Array, Array | None, Array | None]:
    """Scatter signed endpoint forces and, when a vector is supplied, virials."""
    xp = array_api_compat.array_namespace(gradient)
    # A supplied capacity remains symbolic under export; converting it to int
    # would specialize the dynamic node axis to the trace sample.
    n_out = node_capacity if node_capacity is not None else int(xp.sum(n_node))
    nf = n_node.shape[0]
    if isinstance(n_out, int) and n_out == 0:
        device = array_api_compat.device(gradient)
        force = xp.zeros((0, 3), dtype=gradient.dtype, device=device)
        if vector is None:
            return force, None, None
        return (
            force,
            xp.zeros((0, 3, 3), dtype=gradient.dtype, device=device),
            xp.zeros((nf, 3, 3), dtype=gradient.dtype, device=device),
        )
    # Modulo leaves real endpoints unchanged and bounds masked sentinels after
    # export removes symbolic equalities between the input and output axes.
    g = gradient * xp.astype(mask[:, None], gradient.dtype)
    src = index[0, ...] % n_out
    dst = index[1, ...] % n_out
    force = segment_sum(g, dst, n_out) - segment_sum(g, src, n_out)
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
    virial = segment_sum(atom_virial, node_frame, nf)
    return force, atom_virial, virial
