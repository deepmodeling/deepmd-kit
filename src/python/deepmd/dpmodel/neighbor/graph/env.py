# SPDX-License-Identifier: LGPL-3.0-or-later
"""Radial and full environment rows for graph edges.

The full environment row is the smooth switch times
``[1 / (r + p), dx / (r + p)^2, dy / (r + p)^2, dz / (r + p)^2]``,
where p is the protection offset. Slot-independent statistics allow
normalization by center type alone. Slot-dependent statistics require
the index of the selected edge within the center's neighborhood.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    xp_take_rows,
)
from deepmd.dpmodel.neighbor.env_mat import (
    edge_geometry,
    normalize_slot_rows,
    raw_edge_env_mat,
)
from deepmd.dpmodel.precision import (
    get_xp_precision,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.array_api import (
        Array,
    )

    from .graph import (
        NeighborGraph,
    )


class SlotEnvMat(NamedTuple):
    """Geometry and normalized rows of occupied slots with their statistics."""

    dst: Array
    env: Array
    sw: Array
    vec: Array
    length: Array
    davg: Array
    dstd: Array

    def vacant(self) -> Array:
        """Normalize zero geometry once per center type and slot."""
        xp = array_api_compat.array_namespace(self.davg)
        zero = xp.zeros(
            (), dtype=self.env.dtype, device=array_api_compat.device(self.env)
        )
        return normalize_slot_rows(zero, self.davg, self.dstd)


def slot_env_mat(
    graph: NeighborGraph,
    atype: Array,
    edges: Array,
    slot: Array,
    davg: Array,
    dstd: Array,
    rcut: float,
    rcut_smth: float,
    protection: float,
    *,
    precision: str,
    keep: Array | None = None,
    radial_only: bool = False,
    use_exp_switch: bool = False,
) -> SlotEnvMat:
    """Evaluate selected edges with per-center-type, per-slot statistics.

    The tables have shape (ntypes, nnei, D), with D = 1 for radial rows
    and D = 4 for full rows. Each index in ``edges`` pairs with an absolute
    column in ``slot``, including the offset of its species block.
    Each selected edge has a real displacement, including at zero distance.
    The optional eligibility vector ``keep`` protects excluded inverse distances
    while retaining the slot order and occupancy.
    The length and switch both have shape (E, 1). Geometry and normalized
    rows use the descriptor precision independently of the statistics dtype.
    """
    xp = array_api_compat.array_namespace(graph.edge_vec)
    dst = xp_take_rows(graph.edge_index[1, :], edges)
    vec = xp_take_rows(graph.edge_vec, edges)
    vec = xp.astype(vec, get_xp_precision(xp, precision), copy=False)
    direction, length = edge_geometry(vec)
    env, sw = raw_edge_env_mat(
        direction,
        length,
        rcut,
        rcut_smth,
        protection,
        radial_only=radial_only,
        keep=keep,
        use_exp_switch=use_exp_switch,
    )
    _, nnei, dim = davg.shape
    centers = xp_take_rows(atype, dst)
    index = centers * nnei + slot
    avg = xp_take_rows(xp.reshape(davg, (-1, dim)), index)
    std = xp_take_rows(xp.reshape(dstd, (-1, dim)), index)
    env = normalize_slot_rows(xp.astype(env, vec.dtype, copy=False), avg, std)
    sw = xp.astype(sw, vec.dtype, copy=False)
    length = xp.astype(length, vec.dtype, copy=False)
    return SlotEnvMat(dst, env, sw, vec, length, davg, dstd)


def edge_env_mat(
    edge_vec: Array,
    center_type: Array,
    davg: Array,
    dstd: Array,
    rcut: float,
    rcut_smth: float,
    protection: float = 0.0,
    edge_mask: Array | None = None,
    return_sw: bool = False,
) -> Array | tuple[Array, Array]:
    """Compute the per-edge environment-matrix 4-vector.

    Parameters
    ----------
    edge_vec
        (E, 3) displacement vectors r_src - r_dst (neighbor minus center);
        padding edges must have ``edge_vec = 0``.
    center_type
        (E,) int — atom type of the center (dst) atom for each edge.
    davg
        (ntypes, 4) per-center-type mean (slot-independent).
    dstd
        (ntypes, 4) per-center-type standard deviations (slot-independent).
    rcut
        Outer cutoff radius.
    rcut_smth
        Inner radius where the smooth switch begins.
    protection
        Small additive offset to avoid exact division-by-zero on
        atoms that are numerically at the same position (default 0).
    edge_mask
        Boolean validity mask with shape (E,). Padding edges receive a unit
        length offset before adding ``protection``. Without an explicit mask,
        lengths below 1e-10 are treated as unit lengths.
    return_sw
        Whether to return the smooth switch values alongside the rows.

    Returns
    -------
    Array
        (E, 4) normalized environment-matrix vectors.
        Padding edges (``edge_vec = 0``) produce nonzero values but are
        masked by ``NeighborGraph.edge_mask`` downstream.
        When ``return_sw`` is True, returns ``(em, sw)`` where ``sw`` is the
        (E, 1) smooth switch, zeroed on masked edges.
    """
    xp = array_api_compat.array_namespace(edge_vec)
    dev = array_api_compat.device(edge_vec)

    direction, length = edge_geometry(edge_vec)
    if edge_mask is not None:
        length = length + xp.astype(xp.logical_not(edge_mask)[:, None], length.dtype)
    else:
        length = xp.where(length < 1e-10, xp.ones_like(length), length)

    em, sw = raw_edge_env_mat(direction, length, rcut, rcut_smth, protection)
    em = xp.astype(em, edge_vec.dtype, copy=False)
    sw = xp.astype(sw, edge_vec.dtype, copy=False)

    # Place NumPy statistics on the displacement tensor's device.
    avg = xp.take(xp.asarray(davg, device=dev), center_type, axis=0)  # (E, 4)
    std = xp.take(xp.asarray(dstd, device=dev), center_type, axis=0)  # (E, 4)

    env = (em - avg) / std
    if not return_sw:
        return env
    if edge_mask is not None:
        sw = sw * xp.astype(edge_mask[:, None], sw.dtype)
    return env, sw
