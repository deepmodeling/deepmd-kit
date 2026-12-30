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
    Any,
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.array_api import (
    xp_take_rows,
)
from deepmd.dpmodel.common import (
    get_xp_precision,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.dpmodel.neighbor.env_mat import (
    compute_exp_sw,
    compute_smooth_weight,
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
        return _scale_slot_rows(-self.davg, self.dstd, self.env.dtype)


def _scale_slot_rows(centered: Array, std: Array, dtype: Any) -> Array:
    """Round after both subtraction and division, as in EnvMat.call."""
    xp = array_api_compat.array_namespace(centered)
    centered = xp.astype(centered, dtype, copy=False)
    return xp.astype(centered / std, dtype, copy=False)


def raw_edge_env_mat(
    edge_vec: Array,
    length: Array,
    rcut: float,
    rcut_smth: float,
    protection: float,
    *,
    radial_only: bool = False,
    use_exp_switch: bool = False,
) -> tuple[Array, Array]:
    """Return unnormalized environment rows and the smooth switch.

    Each displacement in ``edge_vec`` has its length in ``length`` with shape
    (E, 1). The caller protects padded lengths before evaluating the switch.
    """
    xp = array_api_compat.array_namespace(edge_vec)
    denom = length + protection
    rows = 1.0 / denom
    if not radial_only:
        rows = xp.concat([rows, edge_vec / (denom**2)], axis=-1)
    switch = compute_exp_sw if use_exp_switch else compute_smooth_weight
    sw = switch(length, rcut_smth, rcut)
    return rows * sw, sw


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
    radial_only: bool = False,
    use_exp_switch: bool = False,
) -> SlotEnvMat:
    """Evaluate selected edges with per-center-type, per-slot statistics.

    The tables have shape (ntypes, nnei, D), with D = 1 for radial rows
    and D = 4 for full rows. Each index in ``edges`` pairs with an absolute
    column in ``slot``, including the offset of its species block.
    Each selected edge has a real displacement, including at zero distance.
    The length and switch both have shape (E, 1). Geometry and normalized
    rows use the descriptor precision independently of the statistics dtype.
    """
    xp = array_api_compat.array_namespace(graph.edge_vec)
    dst = xp_take_rows(graph.edge_index[1, :], edges)
    vec = xp_take_rows(graph.edge_vec, edges)
    vec = xp.astype(vec, get_xp_precision(xp, precision), copy=False)
    length = safe_for_vector_norm(vec, axis=-1, keepdims=True)
    env, sw = raw_edge_env_mat(
        vec,
        length,
        rcut,
        rcut_smth,
        protection,
        radial_only=radial_only,
        use_exp_switch=use_exp_switch,
    )
    _, nnei, dim = davg.shape
    centers = xp_take_rows(atype, dst)
    index = centers * nnei + slot
    avg = xp_take_rows(xp.reshape(davg, (-1, dim)), index)
    std = xp_take_rows(xp.reshape(dstd, (-1, dim)), index)
    env = _scale_slot_rows(env - avg, std, env.dtype)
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

    Mirrors the math in ``_make_env_mat`` / ``EnvMat.call`` (env_mat.py)
    for a single edge batch instead of a dense (nf, nloc, nnei) tensor.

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
        (ntypes, 4) per-center-type inverse-std (slot-independent).
    rcut
        Outer cutoff radius.
    rcut_smth
        Inner radius where the smooth switch begins.
    protection
        Small additive offset to avoid exact division-by-zero on
        atoms that are numerically at the same position (default 0).
    edge_mask
        (E,) boolean valid-edge mask. When provided, the length of INVALID
        (padding) edges has 1 added to it before adding ``protection`` ---
        matching the dense ``_make_env_mat`` (``length = length + ~mask``),
        which guards padding by mask rather than by a length threshold.
        When ``None``, fall back to the ``length < 1e-10`` zero-guard
        (back-compat for callers without a mask).

    Returns
    -------
    Array
        (E, 4) normalized environment-matrix vectors.
        Padding edges (``edge_vec = 0``) produce nonzero values but are
        masked by ``NeighborGraph.edge_mask`` downstream.
        When ``return_sw`` is True, returns ``(em, sw)`` where ``sw`` is the
        (E, 1) smooth switch, zeroed on padding edges (mirrors the dense
        ``_make_env_mat`` mask; consumed by the smooth attention branch).
    """
    xp = array_api_compat.array_namespace(edge_vec)
    dev = array_api_compat.device(edge_vec)

    # ── geometry ───────────────────────────────────────────────────────────
    # (E, 1) lengths; safe_for_vector_norm returns 0 for zero vectors
    length = safe_for_vector_norm(edge_vec, axis=-1, keepdims=True)

    # Guard against 1/0 on padding edges.  When an edge_mask is provided,
    # match the dense _make_env_mat exactly: add 1 to the length of INVALID
    # (padding) edges by mask (not by a length threshold), so a real edge and
    # a padding edge never share the same protection arithmetic.  Otherwise
    # fall back to the length<1e-10 zero-guard (back-compat).
    if edge_mask is not None:
        length = length + xp.astype(xp.logical_not(edge_mask)[:, None], length.dtype)
    else:
        length = xp.where(length < 1e-10, xp.ones_like(length), length)

    em, sw = raw_edge_env_mat(edge_vec, length, rcut, rcut_smth, protection)

    # ── per-type normalization (indexed by center-atom type) ───────────────
    # davg/dstd must be asarray'd to ensure device placement when called with
    # numpy stats on a torch/jax edge_vec.
    avg = xp.take(xp.asarray(davg, device=dev), center_type, axis=0)  # (E, 4)
    std = xp.take(xp.asarray(dstd, device=dev), center_type, axis=0)  # (E, 4)

    if return_sw:
        # per-edge switch, zeroed on padding edges — mirrors the dense
        # ``_make_env_mat`` (``weight = weight * mask``); used by the smooth
        # attention branch.
        if edge_mask is not None:
            sw_out = sw * xp.astype(edge_mask[:, None], sw.dtype)
        else:
            sw_out = sw
        return (em - avg) / std, sw_out
    return (em - avg) / std
