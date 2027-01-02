# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Edge cache construction utilities for DPA4/SeZM.

This module defines the shared procedures that assemble per-edge geometry,
radial features, rotation blocks, and normalization terms used by the SeZM
descriptor.
"""

from __future__ import (
    annotations,
)

import math
from collections.abc import (
    Callable,
)
from dataclasses import (
    dataclass,
    field,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat

from deepmd.dpmodel.descriptor.dpa4.equivariant.wigner import (
    build_edge_quaternion,
    quaternion_multiply,
    quaternion_z_rotation,
)
from deepmd.dpmodel.math.safe_gradient import (
    safe_norm,
)
from deepmd.tensors.array_api import (
    xp_add_at,
    xp_asarray_nodetach,
    xp_hint_dynamic_size,
    xp_nonempty_count,
    xp_take_rows,
    xp_uniform,
)

if TYPE_CHECKING:
    import numpy as np

WignerCalculatorFn = Callable[[Any], "tuple[Any, Any]"]
# Distance and keep weight to the keep-weighted envelope and radial basis, the
# fused replacement of applying the two modules separately.
FusedRadialFn = Callable[[Any, Any], "tuple[Any, Any]"]


@dataclass
class EdgeCache:
    """
    Edge feature cache for one cutoff within a forward evaluation.

    All per-edge arrays are aligned on the same edge axis (E).

    Parameters
    ----------
    src
        Source node indices with shape (E,).
    dst
        Destination node indices with shape (E,).
    edge_type_feat
        Per-edge type embeddings with shape (E, C), computed as src+dst.
    edge_vec
        Edge vectors with shape (E, 3) in Å.
    edge_len
        Regularized read distances with shape (E, 1) in Å for the network.
    cutoff_geometry
        For a graph with multiple radii, the physical squared distances
        with shape (E,) in Å² and the regularized read distances with shape
        (E, 1) in Å. Both precede conversion to the network precision.
    edge_rbf
        Radial basis with shape (E, n_radial), masked on invalid edges.
        It includes a basis envelope only when the radial exponent is nonzero.
    edge_env
        C^3 cutoff envelope weights with shape (E, 1).
    deg
        Envelope-squared smooth degree with shape (N,), computed as
        ``sum(edge_env**2)`` over incoming edges.
        Used for smooth normalization in EnvironmentInitialEmbedding.
    inv_sqrt_deg
        Inverse square root smooth degree normalization with shape (N, 1, 1).
    D_full
        Block-diagonal Wigner-D matrix with shape (E, D, D) where D=(lmax+1)^2.
        Used for efficient batched rotation. None if not available.
    Dt_full
        Transpose of D_full with shape (E, D, D). None if not available.
    edge_quat
        Per-edge global-to-local quaternion actually used to build ``D_full`` and
        ``Dt_full`` with shape (E, 4). Includes the optional random local-Z roll.
    D_to_m_cache, Dt_from_m_cache
        Separate forward and inverse projections keyed by ``"lmax:mmax"``.
        A value of None disables reuse for that direction.
    wigner_runs
        Packed rotations by maximum degree. Reuse requires the same edge
        quaternion precision. None disables caching.
    csr_cache
        Lazy cache for endpoint CSR views used by segmented accelerated
        operators, keyed by endpoint role (``"dst"`` or ``"src"``). Built once
        per step and shared by every consumer.
    edge_mask
        Optional additional validity mask for standalone operations with
        shape (E,) or (E, 1). None applies no further mask. Graph caches
        already fold invalid slots into zero envelope and radial weights.
        Standalone callers supply degrees computed over the same valid edges.
    destination_message
        Destination features with shape (N, D, C_wide) for a two-source
        convolution.
    source_message
        Exchanged source features with shape (N, D, C_wide). The local
        node features remain available for destination products.
    attention
        Local scalar view, local query and exchanged key. The exchanged
        tensors keep their accumulation precision until the edge gather.
    accumulation_dtype
        Precision of the input displacements, promoted to at least the
        geometry compute precision. Standalone caches without a displacement
        precision use the precision of each message.
    """

    src: Any
    dst: Any
    edge_type_feat: Any
    edge_vec: Any
    edge_len: Any
    edge_rbf: Any
    edge_env: Any
    deg: Any
    inv_sqrt_deg: Any
    D_full: Any = None
    Dt_full: Any = None
    D_to_m_cache: dict[str, Any] | None = field(default_factory=dict)
    Dt_from_m_cache: dict[str, Any] | None = field(default_factory=dict)
    csr_cache: dict[str, Any] | None = field(default_factory=dict)
    edge_quat: Any = None
    edge_mask: Any = None
    destination_message: Any = None
    source_message: Any = None
    attention: tuple[Any, Any, Any] | None = None
    wigner_runs: dict[int, Any] | None = field(default_factory=dict)
    accumulation_dtype: Any = None
    cutoff_geometry: tuple[Any, Any] | None = None

    def source_rows(self, local: Any) -> Any:
        """Gather source values before converting back to message precision."""
        values = local if self.source_message is None else self.source_message
        return node_rows(values, self.src, self.accumulation_dtype, local.dtype)

    def attention_scalars(self, local: Any) -> Any:
        """Return the common view used by attention and the output gate."""
        return local[:, 0, :] if self.attention is None else self.attention[0]


def sum_to_nodes(values: Any, indices: Any, count: int, dtype: Any) -> Any:
    """Accumulate edge contributions before rounding the completed node rows."""
    xp = array_api_compat.array_namespace(values)
    dtype = values.dtype if dtype is None else dtype
    zeros = xp.zeros((count, *values.shape[1:]), dtype=dtype, device=values.device)
    sums = xp_add_at(zeros, indices, xp.astype(values, dtype, copy=False))
    return xp.astype(sums, values.dtype, copy=False)


def node_rows(values: Any, indices: Any, dtype: Any, output_dtype: Any = None) -> Any:
    """Gather edges with the same accumulation precision in the adjoint.

    A node can supply several edges. Casting before the gather makes the
    transpose sum their gradients before rounding to the node feature dtype.
    """
    xp = array_api_compat.array_namespace(values)
    dtype = values.dtype if dtype is None else dtype
    rows = xp_take_rows(xp.astype(values, dtype, copy=False), indices)
    output_dtype = values.dtype if output_dtype is None else output_dtype
    return xp.astype(rows, output_dtype, copy=False)


def clamped_edge_geometry(
    edge_vec: Any, read_distance: Callable[[Any], tuple[Any, Any]], eps: float
) -> tuple[Any, Any]:
    """Map the physical radius while preserving each nonzero bond direction.

    Coincident atoms have a zero direction and the same frozen read radius as
    any other contact on the plateau. Regularize the radius after the clamp so
    that angular and radial consumers see the same effective geometry.
    """
    xp = array_api_compat.array_namespace(edge_vec)
    squared = xp.sum(edge_vec * edge_vec, axis=-1, keepdims=True)
    nonzero = squared > 0
    denominator = xp.linalg.vector_norm(
        xp.where(nonzero, edge_vec, xp.ones_like(edge_vec)), axis=-1, keepdims=True
    )
    length = xp.where(nonzero, denominator, xp.zeros_like(denominator))
    read, unchanged = read_distance(length)
    direction = xp.where(nonzero, edge_vec / denominator, xp.zeros_like(edge_vec))
    mapped = xp.where(unchanged, edge_vec, direction * read)
    # Keep the same squared norm as the unclamped path on identity edges.
    read_squared = xp.where(unchanged, squared, read * read)
    return mapped, xp.sqrt(read_squared + eps * eps)


def apply_edge_mask(cache: EdgeCache) -> EdgeCache:
    """Fold an explicit validity mask into the envelope and cutoff geometry.

    Graph caches already carry zero envelopes on invalid slots and leave
    ``edge_mask`` as ``None``, so this returns ``cache`` unchanged with no
    array work. A standalone cache carrying ``edge_mask`` returns a shallow
    copy whose ``edge_env`` is zeroed on invalid slots and whose ``edge_mask``
    is cleared to ``None``, so downstream consumers neither omit nor reapply
    the mask.
    """
    if cache.edge_mask is None:
        return cache
    xp = array_api_compat.array_namespace(cache.edge_env)
    mask = xp.reshape(
        xp_asarray_nodetach(xp, cache.edge_mask, device=cache.edge_env.device),
        cache.edge_env.shape,
    )
    active = mask if mask.dtype == xp.bool else mask > 0
    edge_env = xp.where(active, cache.edge_env, xp.zeros_like(cache.edge_env))
    geometry = cache.cutoff_geometry
    if geometry is not None:
        squared, read_length = geometry
        geometry = (xp.where(active[:, 0], squared, xp.inf), read_length)
    return replace(cache, edge_env=edge_env, edge_mask=None, cutoff_geometry=geometry)


def restrict_edge_cache(
    cache: EdgeCache,
    rcut: float,
    *,
    deg_norm_floor: Any,
    edge_envelope: Callable[..., Any],
    radial_basis: Callable[..., Any],
) -> EdgeCache:
    """Restrict a cache to a smaller cutoff and evaluate its cutoff weights.

    The edges inside ``rcut`` are compacted in their existing order. When the
    graph has at least one node, two masked tail edges keep the symbolic edge
    axis at least two even for an empty neighborhood; a zero-node graph adds
    no tail slots so endpoints remain in bounds. Lazy CSR and Wigner views are
    local to this cache. Basis parameters remain shared, while both envelopes
    use ``rcut``.

    Parameters
    ----------
    cache : EdgeCache
        Parent geometry cache covering the requested radius. Pair spin
        conditioning is applied by the descriptor after restriction.
    rcut : float
        Cutoff radius in Å.
    deg_norm_floor : float or 0-d array
        Density floor already rescaled for this radius.
    edge_envelope, radial_basis : Callable
        Shared modules accepting distances with shape (E, 1) and a cutoff
        override through the ``rcut`` keyword.

    Returns
    -------
    EdgeCache
        Retained edges followed by two masked slots when nodes are present,
        with local normalization and independent lazy views. Geometry includes
        any contact clamp of the parent cache.
    """
    cache = apply_edge_mask(cache)
    if cache.cutoff_geometry is None:
        raise ValueError("Cutoff restriction requires a multi-radius graph cache.")
    squared, read_length = cache.cutoff_geometry
    xp = array_api_compat.array_namespace(cache.edge_vec)
    device = cache.edge_vec.device
    n_nodes = cache.deg.shape[0]
    guards = xp_nonempty_count(n_nodes, 2)
    # === Step 1. Select active edges in their existing order ===
    keep = squared < rcut**2
    indices = xp.nonzero(keep)[0]
    xp_hint_dynamic_size(indices)
    retained = xp.ones_like(indices, dtype=xp.bool)

    def select(value: Any) -> Any:
        tail = xp.zeros((guards, *value.shape[1:]), dtype=value.dtype, device=device)
        return xp.concat((xp.take(value, indices, axis=0), tail), axis=0)

    # === Step 2. Append masked slots and evaluate the local envelopes ===
    src, dst = select(cache.src), select(cache.dst)
    edge_vec = select(cache.edge_vec)
    mask = xp.concat((retained, xp.zeros((guards,), dtype=xp.bool, device=device)))
    weight = xp.astype(mask[:, None], edge_vec.dtype, copy=False)
    zeros = xp.zeros((weight.shape[0], 2), dtype=edge_vec.dtype, device=device)
    edge_vec = edge_vec + xp.concat((zeros, 1.0 - weight), axis=1)
    # A coincident pair has a zero direction but a nonzero clamped radius.
    length = select(read_length) + (1.0 - weight)
    edge_env = edge_envelope(length, rcut=rcut) * weight
    edge_rbf = radial_basis(length, rcut=rcut) * weight
    edge_quat = None
    if cache.edge_quat is not None:
        zeros = xp.zeros((weight.shape[0], 3), dtype=edge_vec.dtype, device=device)
        edge_quat = select(cache.edge_quat) + xp.concat((1.0 - weight, zeros), axis=1)
    # === Step 3. Initialize normalization and cutoff-local lazy views ===
    return _finalize_edge_cache(
        n_nodes=n_nodes,
        src=src,
        dst=dst,
        edge_type_feat=select(cache.edge_type_feat),
        accumulation_dtype=cache.accumulation_dtype,
        edge_vec=edge_vec,
        edge_len=xp.astype(length, edge_vec.dtype, copy=False),
        edge_rbf=edge_rbf,
        edge_env=edge_env,
        D_full=None if cache.D_full is None else select(cache.D_full),
        Dt_full=None if cache.Dt_full is None else select(cache.Dt_full),
        edge_quat=edge_quat,
        deg_norm_floor=deg_norm_floor,
    )


def _edge_cache_from_arrays(
    *,
    type_ebed: Any,
    edge_index: Any,
    edge_vec: Any,
    edge_mask: Any,
    compute_dtype: Any,
    eps: float,
    deg_norm_floor: Any,
    read_distance: Callable[[Any], tuple[Any, Any]] | None,
    edge_envelope: Callable[[Any], Any],
    radial_basis: Callable[[Any], Any],
    random_gamma: bool,
    wigner_calc: WignerCalculatorFn | None,
    need_quaternion: bool = False,
    gamma: Any = None,
    rng: np.random.Generator | None = None,
    fused_radial: FusedRadialFn | None = None,
    variable_cutoffs: bool = False,
) -> EdgeCache:
    """
    Build the global edge cache from a sparse edge list.

    The incoming graph mask already includes model and descriptor pair
    exclusions. Invalid slots use a finite direction and zero weights.

    Parameters
    ----------
    type_ebed
        Per-node type embedding with shape (N, C), where N=nf*nloc.
    edge_index
        Edge indices with shape (2, E).
    edge_vec
        Edge vectors with shape (E, 3) in Å.
    edge_mask
        Edge mask with shape (E,). True means keep.
    compute_dtype
        Promoted compute dtype used for geometry and radial features.
    variable_cutoffs
        Retain the geometry needed to restrict the graph to smaller radii.
    eps
        Small positive epsilon for safe norm.
    deg_norm_floor
        Floor added to the envelope-squared degree before inverse-sqrt
        normalization (see :func:`_finalize_edge_cache`).
    read_distance
        Optional contact-clamp map returning the read lengths and a mask of
        edges at or above their data edge, both with shape (E, 1).
    edge_envelope
        C^3 edge envelope module.
    radial_basis
        Radial basis module.
    fused_radial
        Optional fused replacement of ``edge_envelope`` and ``radial_basis``,
        returning both keep-weighted results from one pass over the distance.
    random_gamma
        Whether to apply a random roll around the local +Z axis before
        constructing Wigner-D blocks.
    wigner_calc
        Callable that converts edge-aligned quaternions into packed Wigner-D
        blocks.
    need_quaternion
        Keep the edge quaternion for zonal or packed rotations even when
        ``wigner_calc`` is None and no dense matrices are needed.
    gamma
        Optional per-edge roll angles with shape (E,), used only when
        ``random_gamma`` is True. Missing angles are uniform in ``[0, 2*pi)``.
    rng
        Reference stream for drawing missing angles on non-PyTorch arrays.

    Returns
    -------
    EdgeCache
        Per-edge cache.
    """
    xp = array_api_compat.array_namespace(type_ebed, edge_index, edge_vec)
    device = edge_vec.device
    n_nodes = type_ebed.shape[0]
    src = xp.astype(edge_index[0, ...], xp.int64, copy=False)
    dst = xp.astype(edge_index[1, ...], xp.int64, copy=False)

    # === Step 1. Normalize mask ===
    edge_keep = xp.astype(edge_mask, xp.bool, copy=False)

    # === Step 2. Preserve the input precision through the radial expansion ===
    # Block membership depends on the physical displacement before contact
    # regularization. A rounded envelope can vanish even inside the cutoff.
    if variable_cutoffs:
        squared = xp.where(edge_keep, xp.sum(edge_vec**2, axis=-1), xp.inf)
    accumulation_dtype = xp.result_type(edge_vec.dtype, compute_dtype)
    edge_vec = xp.astype(edge_vec, accumulation_dtype, copy=False)
    edge_keep_f = xp.astype(edge_keep, compute_dtype, copy=False)[:, None]
    edge_vec = edge_vec * edge_keep_f
    # Masked-out edges (zeroed above) are assigned the canonical +z direction so the
    # length normalization and quaternion construction remain finite. Padding the
    # keep-complement into the z channel constructs this term entirely on device.
    zeros2 = xp.zeros((edge_keep_f.shape[0], 2), dtype=edge_vec.dtype, device=device)
    edge_vec = edge_vec + xp.concat([zeros2, 1.0 - edge_keep_f], axis=-1)

    # === Step 3. Edge length, envelope, and radial basis ===
    if read_distance is None:
        edge_len = safe_norm(edge_vec, eps)
    else:
        edge_vec, edge_len = clamped_edge_geometry(edge_vec, read_distance, eps)
    edge_vec = xp.astype(edge_vec, compute_dtype, copy=False)
    if fused_radial is not None:
        edge_env, edge_rbf = fused_radial(edge_len, edge_keep_f)
    else:
        edge_env = edge_envelope(edge_len) * edge_keep_f  # (E, 1)
        edge_rbf = radial_basis(edge_len) * edge_keep_f  # (E, n_radial)

    # === Step 4. Edge quaternion -> Wigner-D blocks ===
    cutoff_geometry = (squared, edge_len) if variable_cutoffs else None
    edge_len = xp.astype(edge_len, compute_dtype, copy=False)
    D_full, Dt_full, edge_quat = _build_edge_wigner(
        edge_vec=edge_vec,
        edge_len=edge_len,
        eps=eps,
        random_gamma=random_gamma,
        wigner_calc=wigner_calc,
        gamma=gamma,
        rng=rng,
        need_quaternion=need_quaternion,
    )  # (E, D, D), (E, D, D), (E, 4)

    # === Step 5. Edge type features ===
    edge_type_feat = xp.take(type_ebed, src, axis=0) + xp.take(type_ebed, dst, axis=0)
    edge_type_feat = edge_type_feat * xp.astype(
        edge_keep_f, edge_type_feat.dtype, copy=False
    )

    return _finalize_edge_cache(
        n_nodes=n_nodes,
        src=src,
        dst=dst,
        edge_type_feat=edge_type_feat,
        accumulation_dtype=accumulation_dtype,
        edge_vec=edge_vec,
        edge_len=edge_len,
        edge_rbf=edge_rbf,
        edge_env=edge_env,
        D_full=D_full,
        Dt_full=Dt_full,
        edge_quat=edge_quat,
        deg_norm_floor=deg_norm_floor,
        cutoff_geometry=cutoff_geometry,
    )


def _build_edge_wigner(
    *,
    edge_vec: Any,
    edge_len: Any,
    eps: float,
    random_gamma: bool,
    wigner_calc: WignerCalculatorFn | None,
    gamma: Any = None,
    rng: np.random.Generator | None = None,
    need_quaternion: bool,
) -> tuple[Any, Any, Any]:
    """
    Build packed Wigner-D blocks from edge vectors.

    Parameters
    ----------
    edge_vec
        Edge vectors with shape (E, 3) in Å.
    edge_len
        Edge lengths with shape (E, 1).
    eps
        Small positive epsilon used in quaternion construction.
    random_gamma
        Whether to apply a random roll around the local +Z axis.
    wigner_calc
        Callable that converts edge-aligned quaternions into packed Wigner-D
        blocks.
    gamma
        Optional per-edge roll angles with shape (E,), used only when
        ``random_gamma`` is True. Missing angles are uniform in ``[0, 2*pi)``.
    rng
        Reference stream for drawing missing angles on non-PyTorch arrays.
    need_quaternion
        Whether the initial embedding or a packed rotation needs the
        quaternion without dense Wigner matrices.

    Returns
    -------
    tuple[Array, Array, Array]
        Packed Wigner-D matrices ``(D_full, Dt_full)`` with shape ``(E, D, D)``
        (or ``None`` when ``wigner_calc`` is None) and the quaternion with
        shape ``(E, 4)``. All three entries are None for a global-frame graph
        without angular initialization.
    """
    xp = array_api_compat.array_namespace(edge_vec)
    device = edge_vec.device
    # Preserve the training generator's position across rotation strategies.
    if random_gamma and gamma is None:
        gamma = xp_uniform(edge_vec, edge_vec.shape[0], 0.0, 2.0 * math.pi, rng=rng)
    if wigner_calc is None and not need_quaternion:
        return None, None, None

    # === Step 1. Build edge-aligned quaternions ===
    edge_quat = build_edge_quaternion(
        edge_vec,
        edge_len=edge_len,
        eps=eps,
    )

    # === Step 2. Apply optional random local-Z roll ===
    if random_gamma:
        gamma = xp.astype(
            xp_asarray_nodetach(xp, gamma, device=device), edge_quat.dtype, copy=False
        )
        edge_quat = quaternion_multiply(quaternion_z_rotation(gamma), edge_quat)

    # === Step 3. Convert quaternions to packed Wigner-D blocks ===
    if wigner_calc is None:
        return None, None, edge_quat
    D_full, Dt_full = wigner_calc(edge_quat)
    return D_full, Dt_full, edge_quat


def _finalize_edge_cache(
    *,
    n_nodes: int,
    accumulation_dtype: Any,
    src: Any,
    dst: Any,
    edge_type_feat: Any,
    edge_vec: Any,
    edge_len: Any,
    edge_rbf: Any,
    edge_env: Any,
    D_full: Any,
    Dt_full: Any,
    edge_quat: Any,
    deg_norm_floor: Any,
    cutoff_geometry: tuple[Any, Any] | None = None,
) -> EdgeCache:
    """Complete the edge cache with smooth destination degrees.

    Each degree is the sum of squared incoming envelopes. The factor
    ``(deg + deg_norm_floor) ** (-1/2)`` limits amplification near the
    cutoff in sparse neighborhoods.
    """
    xp = array_api_compat.array_namespace(edge_vec, dst)
    # === Step 1. Build smooth destination degrees ===
    edge_env = xp.astype(edge_env, edge_vec.dtype, copy=False)
    edge_rbf = xp.astype(edge_rbf, edge_vec.dtype, copy=False)
    env_flat = edge_env[..., 0]
    deg = sum_to_nodes(env_flat * env_flat, dst, n_nodes, accumulation_dtype)
    inv_sqrt_deg = xp.reshape(
        1.0 / xp.sqrt(deg + deg_norm_floor), (n_nodes, 1, 1)
    )  # (N, 1, 1)

    return EdgeCache(
        src=src,
        dst=dst,
        accumulation_dtype=accumulation_dtype,
        edge_type_feat=edge_type_feat,
        edge_vec=edge_vec,
        edge_len=edge_len,
        cutoff_geometry=cutoff_geometry,
        edge_rbf=edge_rbf,
        edge_env=edge_env,
        deg=deg,
        inv_sqrt_deg=inv_sqrt_deg,
        D_full=D_full,
        Dt_full=Dt_full,
        edge_quat=edge_quat,
    )


def edge_cache_to_dtype(cache: EdgeCache, dtype: Any) -> EdgeCache:
    """Cast features, retain CSR topology and invalidate rotation projections."""
    xp = array_api_compat.array_namespace(cache.edge_vec)

    def cast(value: Any) -> Any:
        return None if value is None else xp.astype(value, dtype, copy=False)

    # The CSR indices survive a precision change. Packed rotations depend on
    # the quaternion values and must be rebuilt after rounding.
    runs = cache.wigner_runs
    if runs is not None:
        matching = cache.edge_quat is not None and cache.edge_quat.dtype == dtype
        runs = dict(runs) if matching else {}
    return EdgeCache(
        src=cache.src,
        dst=cache.dst,
        accumulation_dtype=cache.accumulation_dtype,
        edge_type_feat=cast(cache.edge_type_feat),
        # Keep raw geometry and cutoff weights in compute precision so
        # half-precision blocks do not truncate directions or underflow norms.
        edge_vec=cache.edge_vec,
        edge_len=cache.edge_len,
        cutoff_geometry=cache.cutoff_geometry,
        edge_rbf=cache.edge_rbf,
        edge_env=cache.edge_env,
        deg=cache.deg,
        inv_sqrt_deg=cache.inv_sqrt_deg,
        D_full=cast(cache.D_full),
        Dt_full=cast(cache.Dt_full),
        D_to_m_cache=None if cache.D_to_m_cache is None else {},
        Dt_from_m_cache=None if cache.Dt_from_m_cache is None else {},
        csr_cache=None if cache.csr_cache is None else dict(cache.csr_cache),
        edge_quat=cast(cache.edge_quat),
        edge_mask=cache.edge_mask,
        destination_message=cast(cache.destination_message),
        wigner_runs=runs,
    )
