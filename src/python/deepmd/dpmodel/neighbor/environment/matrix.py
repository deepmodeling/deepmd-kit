# SPDX-License-Identifier: LGPL-3.0-or-later
"""Radial and full environment rows for dense slots and graph edges.

The full environment row is the smooth switch times
``[1 / (r + p), dx / (r + p)^2, dy / (r + p)^2, dz / (r + p)^2]``,
where p is the protection offset. Slot-independent statistics allow
normalization by center type alone. Slot-dependent statistics require
the index of the selected edge within the center's neighborhood.
"""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    NamedTuple,
)

import array_api_compat

from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_for_vector_norm,
)
from deepmd.tensors.array_api import (
    Array,
    NativeOP,
    xp_take_along_axis,
    xp_take_first_n,
    xp_take_rows,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.neighbor.local.graph import (
        NeighborGraph,
    )


def validate_switch(rmin: float, rmax: float, *, exponential: bool) -> None:
    """Validate the finite smoothing interval for the selected cutoff envelope."""
    if not math.isfinite(rmin) or not math.isfinite(rmax):
        raise ValueError(
            f"Switch radii must be finite, got rmin={rmin} and rmax={rmax}."
        )
    if exponential and not 0 < rmin < rmax:
        raise ValueError(
            f"The exponential switch requires 0 < rmin < rmax, "
            f"got rmin={rmin} and rmax={rmax}."
        )
    if rmin >= rmax:
        raise ValueError(
            f"The smooth switch requires rmin < rmax, got rmin={rmin} and rmax={rmax}."
        )


def compute_smooth_weight(
    distance: Array,
    rmin: float,
    rmax: float,
) -> Array:
    r"""Compute the quintic cutoff weight.

    With :math:`u=(r-r_s)/(r_c-r_s)` clipped to :math:`[0,1]`, the weight is

    .. math::

       w(r)=1-10u^3+15u^4-6u^5.

    Thus :math:`w=1` for :math:`r\le r_s`, :math:`w=0` for
    :math:`r\ge r_c`, and the value and first two derivatives are continuous
    at both boundaries.
    """
    validate_switch(rmin, rmax, exponential=False)
    xp = array_api_compat.array_namespace(distance)
    # Evaluate the smaller tail directly. Subtracting a near-unit
    # polynomial from one can produce a negative weight at the cutoff.
    lower = distance <= 0.5 * (rmin + rmax)
    offset = xp.where(lower, distance - rmin, rmax - distance)
    u = xp.where(offset < 0.0, xp.zeros_like(offset), offset) / (rmax - rmin)
    tail = u * u * u * (10.0 + u * (6.0 * u - 15.0))
    return xp.where(lower, 1.0 - tail, tail)


def compute_exp_sw(
    distance: Array,
    rmin: float,
    rmax: float,
) -> Array:
    r"""Compute the exponential switch used for neighbor updates.

    For a clipped distance :math:`\bar r=\min(\max(r,0),r_c)`, this computes

    .. math::

       w(r)=\exp\!\left[-\exp\!\left(\frac{20}{r_s}
       (\bar r-r_s)\right)\right].
    """
    validate_switch(rmin, rmax, exponential=True)
    xp = array_api_compat.array_namespace(distance)
    slope = 20.0 / rmin
    # exp(-exp(7)) and its derivatives underflow even in float64. Bounding
    # the inner argument there avoids multiplying zero by infinity in backward.
    upper = min(rmax, rmin + 7.0 / slope)
    distance = xp.where(distance < 0.0, xp.zeros_like(distance), distance)
    distance = xp.where(distance > upper, xp.full_like(distance, upper), distance)
    return xp.exp(-xp.exp(slope * (distance - rmin)))


def slot_displacements(coord_ext: Array, nlist: Array) -> tuple[Array, Array]:
    """Gather center-relative displacements and the occupancy mask on the slot axis."""
    xp = array_api_compat.array_namespace(coord_ext, nlist)
    nf, nloc, nnei = nlist.shape
    if coord_ext.ndim == 2:
        coord_ext = xp.reshape(coord_ext, (nf, coord_ext.shape[1] // 3, 3))
    occupied = nlist >= 0
    lookup = xp.where(occupied, nlist, xp.zeros_like(nlist))
    index = xp.broadcast_to(
        xp.reshape(lookup, (nf, nloc * nnei, 1)), (nf, nloc * nnei, 3)
    )
    images = xp_take_along_axis(coord_ext, index, 1)
    centers = xp_take_first_n(coord_ext, 1, nloc)
    # Vacant slots may refer to a distant image or a nonfinite
    # placeholder. Mask both endpoints before subtracting them.
    mask = occupied[..., None]
    images = xp.reshape(images, (nf, nloc, nnei, 3))
    centers = centers[:, :, None, :]
    diff = xp.where(mask, images, xp.zeros_like(images)) - xp.where(
        mask, centers, xp.zeros_like(centers)
    )
    return diff, mask


def edge_geometry(diff: Array) -> tuple[Array, Array]:
    """Keep displacement and norm in the same precision for the geometric pullback.

    In half precision, the two derivative terms of a direction divided by
    distance squared can overflow separately even when their sum is finite.
    """
    xp = array_api_compat.array_namespace(diff)
    if diff.dtype == getattr(xp, "float16", None):
        diff = xp.astype(diff, xp.float32)
    return diff, safe_for_vector_norm(diff, axis=-1, keepdims=True)


def raw_edge_env_mat(
    edge_vec: Array,
    length: Array,
    rcut: float,
    rcut_smth: float,
    protection: float,
    *,
    radial_only: bool = False,
    keep: Array | None = None,
    use_exp_switch: bool = False,
) -> tuple[Array, Array]:
    """Return unnormalized environment rows and the smooth switch.

    Displacements and lengths have shapes (..., 3) and (..., 1) on the
    same leading axes. The caller protects the lengths of padded edges.
    """
    xp = array_api_compat.array_namespace(edge_vec)
    dtype = length.dtype
    promote = dtype == getattr(xp, "float16", None)
    if promote:
        # The squared denominator can underflow before the displacement
        # cancels one power of the distance.
        length = xp.astype(length, xp.float32)
    denom = length + protection
    if keep is not None:
        # Exclusions erase normalized rows after the geometry calculation.
        # Preserve the switch and regular directional rows exposed by callers.
        singular = ~xp.astype(keep[..., None], xp.bool, copy=False) & (denom == 0)
        denom = xp.where(singular, xp.ones_like(denom), denom)
    rows = 1.0 / denom
    if not radial_only:
        rows = xp.concat([rows, edge_vec / (denom**2)], axis=-1)
    switch = compute_exp_sw if use_exp_switch else compute_smooth_weight
    sw = switch(length, rcut_smth, rcut)
    rows = rows * sw
    if promote:
        return xp.astype(rows, dtype), xp.astype(sw, dtype)
    return rows, sw


def normalize_slot_rows(rows: Array, avg: Array | None, std: Array | None) -> Array:
    """Round to the geometry dtype after each step of slot normalization."""
    xp = array_api_compat.array_namespace(rows)
    dtype = rows.dtype
    if avg is not None:
        rows = xp.astype(rows - avg, dtype, copy=False)
    if std is not None:
        rows = xp.astype(rows / std, dtype, copy=False)
    return rows


class EnvMat(NativeOP):
    r"""Construct radial or full local environment matrices.

    For center atom :math:`i` and neighbor :math:`j`, let
    :math:`\mathbf r_{ji}=\mathbf r_j-\mathbf r_i` and
    :math:`r_{ji}=\lVert\mathbf r_{ji}\rVert`.  Before optional
    type-dependent normalization, the full row is

    .. math::

       \mathcal R_{ij}=w(r_{ji})\left(
       \frac{1}{r_{ji}+p},
       \frac{\mathbf r_{ji}}{(r_{ji}+p)^2}\right),

    where :math:`p` is ``protection``.  In radial-only mode only the first
    component is returned.  If statistics are supplied, the final matrix is
    :math:`(\mathcal R_{ij}-\mu_{t_i j})/\sigma_{t_i j}`.
    """

    def __init__(
        self,
        rcut: float,
        rcut_smth: float,
        protection: float = 0.0,
        use_exp_switch: bool = False,
    ) -> None:
        self.rcut = rcut
        self.rcut_smth = rcut_smth
        self.protection = protection
        self.use_exp_switch = use_exp_switch

    def call(
        self,
        coord_ext: Array,
        atype_ext: Array,
        nlist: Array,
        davg: Array | None = None,
        dstd: Array | None = None,
        radial_only: bool = False,
        *,
        keep: Array | None = None,
    ) -> tuple[Array, Array, Array]:
        """Mask padded geometry before normalizing each slot.

        The row width D is 1 for radial rows and 4 for full rows.

        Parameters
        ----------
        coord_ext
            Extended coordinates with shape (nf, nall, 3) or (nf, 3 * nall).
        atype_ext
            Extended atom types with shape (nf, nall).
        nlist
            Neighbor indices with shape (nf, nloc, nnei). A vacant slot
            contains -1. Every slot of a negative-type center must be vacant.
        davg
            Optional means with shape (ntypes, nnei, D).
        dstd
            Optional standard deviations with shape (ntypes, nnei, D).
        radial_only
            Whether to return only the radial component.
        keep
            Optional pair eligibility with the shape of the neighbor list.
            Coincident excluded neighbors have no inverse-distance singularity.

        Returns
        -------
        env_mat
            Normalized environment rows with shape (nf, nloc, nnei, D).
        diff
            Neighbor displacements with shape (nf, nloc, nnei, 3).
        switch
            Smooth cutoff weights with shape (nf, nloc, nnei, 1).
        """
        xp = array_api_compat.array_namespace(coord_ext, atype_ext, nlist)
        nf, nloc, nnei = nlist.shape
        diff, mask = slot_displacements(coord_ext, nlist)
        vec, length = edge_geometry(diff)
        length = length + xp.astype(~mask, length.dtype)
        em, sw = raw_edge_env_mat(
            vec,
            length,
            self.rcut,
            self.rcut_smth,
            self.protection,
            radial_only=radial_only,
            keep=keep,
            use_exp_switch=self.use_exp_switch,
        )
        em = xp.astype(em, diff.dtype, copy=False)
        sw = xp.astype(sw, diff.dtype, copy=False)
        mask = xp.astype(mask, diff.dtype)
        em, sw = em * mask, sw * mask

        atype = xp_take_first_n(atype_ext, 1, nloc)
        center_is_real = atype >= 0
        # Virtual atoms use a negative type sentinel.  Never pass that sentinel to
        # ``take``: NumPy treats -1 as the final real type, while stricter array
        # namespaces may reject it.  Type zero is only a safe placeholder because
        # the gathered rows are neutralized below.
        safe_atype = xp.where(center_is_real, atype, xp.zeros_like(atype))
        center_mask = xp.reshape(center_is_real, (nf, nloc, 1, 1))
        # A virtual center has an empty neighbor row and needs only a neutral
        # offset and scale. A second mask on the outputs introduces a type
        # dependency that can corrupt forces in compiled DPA2 evaluation.
        center_avg = center_std = None
        if davg is not None:
            center_avg = xp.reshape(
                xp.take(davg, xp.reshape(safe_atype, (-1,)), axis=0), em.shape
            )
            center_avg = xp.where(center_mask, center_avg, xp.zeros_like(center_avg))
        if dstd is not None:
            center_std = xp.reshape(
                xp.take(dstd, xp.reshape(safe_atype, (-1,)), axis=0), em.shape
            )
            # A neutral scale avoids hidden divide-by-zero/NaN values in the
            # masked branch, which is important for differentiable backends.
            center_std = xp.where(center_mask, center_std, xp.ones_like(center_std))
        return normalize_slot_rows(em, center_avg, center_std), diff, sw

    def serialize(
        self,
    ) -> dict:
        return {
            "rcut": self.rcut,
            "rcut_smth": self.rcut_smth,
            "protection": self.protection,
            "use_exp_switch": self.use_exp_switch,
        }

    @classmethod
    def deserialize(
        cls,
        data: dict,
    ) -> EnvMat:
        return cls(**data)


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
