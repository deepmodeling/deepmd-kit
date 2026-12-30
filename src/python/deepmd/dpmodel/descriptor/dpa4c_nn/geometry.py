# SPDX-License-Identifier: LGPL-3.0-or-later
"""Degree-wise real Cartesian geometry for DPA4C."""

from __future__ import (
    annotations,
)

import itertools
import math
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from deepmd.dpmodel.array_api import (
        Array,
    )

from deepmd.dpmodel.math.cartesian_harmonics import (
    MAX_ANGULAR_DEGREE as MAX_ANGULAR_DEGREE,
)
from deepmd.dpmodel.math.cartesian_harmonics import (
    build_angular_basis as build_angular_basis,
)
from deepmd.dpmodel.math.cartesian_harmonics import packed_l2_to_stf as packed_l2_to_stf

SUPPORTED_CHANNELS = (8, 16, 32, 64, 128)
SUPPORTED_LMAX = (2, 3, 4)
#: Optional lower bound in Å for sums of covalent radii. The descriptor
#: uses the pair-specific data edges of ContactClamp for radial distances.
MIN_COVALENT_DIAMETER = 1.2


def padded_covalent_radii(type_map: Sequence[str], precision: str) -> np.ndarray:
    """Return covalent radii in Å with a final padding radius of 1 Å."""
    from deepmd.dpmodel.elements.radii import (
        covalent_radii_from_type_map,
    )
    from deepmd.dpmodel.precision import (
        PRECISION_DICT,
    )

    radii = np.ones(len(type_map) + 1, dtype=np.float64)
    radii[: len(type_map)] = covalent_radii_from_type_map(list(type_map))
    return radii.astype(PRECISION_DICT[precision.lower()])


def derive_degree_channels(channels: object, lmax: object) -> list[int]:
    """Derive the fixed degree-wise channel profile.

    The non-scalar widths follow the scalar width sublinearly: each
    non-scalar degree costs ``2 * l + 1`` moment accumulators per channel and
    a Gram quadratic in its width, so a linear profile would let the angular
    blocks dominate both the reduction payload and the output width. Round the
    square root of the scalar width up to a power of two for degree one.
    Halve that width for degree two. Both widths have a minimum of four.
    Degrees three and above keep a single channel.

    Parameters
    ----------
    channels
        Scalar degree-zero channel width.
    lmax
        Maximum angular degree.

    Returns
    -------
    list[int]
        Channel widths for degrees zero through ``lmax``.

    Raises
    ------
    TypeError
        If either argument is not an integer.
    ValueError
        If ``channels`` or ``lmax`` is outside the compiled profile set.
    """
    if not isinstance(channels, int) or isinstance(channels, bool):
        raise TypeError(f"`channels` must be an integer, got {type(channels).__name__}")
    if channels not in SUPPORTED_CHANNELS:
        raise ValueError(
            f"`channels` must be one of {SUPPORTED_CHANNELS}, got {channels}"
        )
    if not isinstance(lmax, int) or isinstance(lmax, bool):
        raise TypeError(f"`lmax` must be an integer, got {type(lmax).__name__}")
    if lmax not in SUPPORTED_LMAX:
        raise ValueError(f"`lmax` must be one of {SUPPORTED_LMAX}, got {lmax}")

    exponent = channels.bit_length() - 1
    degree_one = max(4, 1 << ((exponent + 1) // 2))
    degree_two = max(4, degree_one >> 1)
    return [channels, degree_one, degree_two] + [1] * (lmax - 2)


def validate_degree_channels(degree_channels: Sequence[int]) -> list[int]:
    """Validate an explicit degree-wise channel profile ``[C_0, C_1, ..., C_lmax]``."""
    profile = list(degree_channels)
    if len(profile) < 3 or len(profile) - 1 not in SUPPORTED_LMAX:
        raise ValueError(
            f"`degree_channels` length must imply lmax in {SUPPORTED_LMAX}, got {profile}"
        )
    out: list[int] = []
    for idx, width in enumerate(profile):
        if not isinstance(width, int) or isinstance(width, bool) or width < 1:
            raise ValueError(
                f"`degree_channels[{idx}]` must be a positive integer, got {width!r}"
            )
        out.append(int(width))
    if out[0] < 8 or out[0] % 8 != 0:
        raise ValueError(
            f"`degree_channels[0]` (C_0) must be >= 8 and divisible by 8, got {out[0]}"
        )
    for idx, width in enumerate(out[1:], start=1):
        if width > out[0]:
            raise ValueError(
                f"`degree_channels[{idx}]` ({width}) must not exceed "
                f"`degree_channels[0]` ({out[0]})"
            )
    return out


def degree_offsets(degree_channels: Sequence[int]) -> tuple[int, ...]:
    """Return offsets for the flat degree-wise moment representation.

    Parameters
    ----------
    degree_channels
        Channel widths for degrees zero through ``lmax``.

    Returns
    -------
    tuple[int, ...]
        Cumulative offsets with length ``len(degree_channels) + 1``.
    """
    offsets = [0]
    for degree, width in enumerate(degree_channels):
        offsets.append(offsets[-1] + (2 * degree + 1) * int(width))
    return tuple(offsets)


def antipodal_cubature_degree7() -> tuple[np.ndarray, np.ndarray]:
    """Return the exact 11-pair positive antipodal cubature (degree 7, half-weights)."""
    s105 = math.sqrt(105.0)
    u = 0.25 - 3.0 * s105 / 140.0
    v = 0.25 + 3.0 * s105 / 140.0
    ring_a = 49.0 / 108.0 - s105 / 324.0
    ring_b = 49.0 / 108.0 + s105 / 324.0
    pts = [[0.0, 0.0, 1.0]]
    hw = [0.5 * (5.0 / 54.0)]
    rho_u, z_u = math.sqrt(1.0 - u), math.sqrt(u)
    rho_v, z_v = math.sqrt(1.0 - v), math.sqrt(v)
    for k in range(5):
        phi = 2.0 * math.pi * k / 5.0
        pts.append([rho_u * math.cos(phi), rho_u * math.sin(phi), z_u])
        hw.append(0.5 * (ring_a / 5.0))
    for k in range(5):
        phi = 2.0 * math.pi * k / 5.0 + math.pi / 5.0
        pts.append([rho_v * math.cos(phi), rho_v * math.sin(phi), z_v])
        hw.append(0.5 * (ring_b / 5.0))
    return np.asarray(pts, dtype=np.float64), np.asarray(hw, dtype=np.float64)


def antipodal_cubature_degree9() -> tuple[np.ndarray, np.ndarray]:
    """Return the exact 16-pair icosahedron + face-center rule (degree 9, half-weights)."""
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            pt
            for a, b in itertools.product((1.0, -1.0), repeat=2)
            for pt in (
                (0.0, a, b * golden),
                (a, b * golden, 0.0),
                (b * golden, 0.0, a),
            )
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    edge = 1.0 / math.sqrt(5.0)
    faces = np.array(
        [
            verts[a] + verts[b] + verts[c]
            for a, b, c in itertools.combinations(range(len(verts)), 3)
            if all(
                abs(verts[i] @ verts[j] - edge) < 1e-9
                for i, j in ((a, b), (b, c), (a, c))
            )
        ],
        dtype=np.float64,
    )
    faces /= np.linalg.norm(faces, axis=1, keepdims=True)
    pts = np.concatenate([verts, faces], axis=0)
    wts = np.concatenate(
        [
            np.full(12, 5.0 / 168.0, dtype=np.float64),
            np.full(20, 9.0 / 280.0, dtype=np.float64),
        ]
    )
    # Extract one representative per antipodal pair.
    used = np.zeros(len(pts), dtype=bool)
    hp, hw = [], []
    for i in range(len(pts)):
        if used[i]:
            continue
        j = int(np.argmin(np.linalg.norm(pts + pts[i], axis=1)))
        used[i] = used[j] = True
        hp.append(pts[i])
        hw.append(wts[i])
    return np.asarray(hp, dtype=np.float64), np.asarray(hw, dtype=np.float64)


def build_antipodal_harmonic_tables(
    points: np.ndarray,
    half_weights: np.ndarray,
    lmax: int,
) -> dict[str, np.ndarray]:
    """Build parity-split antipodal hemisphere synthesis and analysis tables.

    Uses unit-orthonormal spherical harmonics ``Y_l = sqrt(2l + 1) B_l`` so
    that ``sum_q (2 * hw_q) * (F_e(q)^2 + F_o(q)^2) == sum_l ||U_l||_F^2``
    holds by Parseval's theorem whenever the antipodal cubature is exact
    through degree ``2 * lmax``.

    Parameters
    ----------
    points : np.ndarray
        Positive-hemisphere quadrature directions with shape ``(G, 3)``.
    half_weights : np.ndarray
        Single-point quadrature weights with shape ``(G,)`` summing to ``0.5``.
    lmax : int
        Maximum angular degree.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary containing ``n_hemi``, ``weights``, ``s_e``, ``s_o``,
        ``a_e``, and ``a_o``.
    """
    basis = np.asarray(build_angular_basis(points, lmax), dtype=np.float64)
    # Rescale Racah B_l by sqrt(2l + 1) -> unit-orthonormal on (S^2, dOmega / 4pi).
    scale = np.array(
        [math.sqrt(2 * ell + 1) for ell in range(lmax + 1) for _ in range(2 * ell + 1)],
        dtype=np.float64,
    )
    ortho = basis * scale[None, :]
    even_hi_idx = [
        m for ell in range(2, lmax + 1, 2) for m in range(ell * ell, (ell + 1) ** 2)
    ]
    odd_idx = [
        m for ell in range(1, lmax + 1, 2) for m in range(ell * ell, (ell + 1) ** 2)
    ]
    w_full = 2.0 * half_weights  # sums to 1.0 over the hemisphere
    s_e = np.ascontiguousarray(ortho[:, even_hi_idx])  # (G, K_e)
    s_o = np.ascontiguousarray(ortho[:, odd_idx])  # (G, K_o)
    # Analysis matrices project hemisphere values back to orthonormal coefficients.
    a_e = np.ascontiguousarray((s_e * w_full[:, None]).T)  # (K_e, G)
    a_o = np.ascontiguousarray((s_o * w_full[:, None]).T)  # (K_o, G)
    return {
        "n_hemi": np.asarray(len(points), dtype=np.int64),
        "weights": np.ascontiguousarray(w_full),
        "s_e": s_e,
        "s_o": s_o,
        "a_e": a_e,
        "a_o": a_o,
    }


def hemisphere_synthesize(
    coeff: Array,
    mat: Array,
    n_nodes: int,
    n_hemi: int,
    channels: int,
    xp: Any,
) -> Array:
    """Synthesize harmonic coefficients ``(N, K, C)`` onto ``(N, G, C)`` via one GEMM."""
    flat = xp.reshape(
        xp.permute_dims(coeff, (1, 0, 2)), (coeff.shape[1], n_nodes * channels)
    )
    grid = xp.matmul(mat, flat)
    return xp.permute_dims(xp.reshape(grid, (n_hemi, n_nodes, channels)), (1, 0, 2))


def hemisphere_analyze(
    grid: Array,
    mat: Array,
    n_nodes: int,
    n_hemi: int,
    channels: int,
    xp: Any,
) -> Array:
    """Analyze hemisphere grid values ``(N, G, C)`` back to harmonics ``(N, K, C)``."""
    flat = xp.reshape(xp.permute_dims(grid, (1, 0, 2)), (n_hemi, n_nodes * channels))
    coeff = xp.matmul(mat, flat)
    return xp.permute_dims(
        xp.reshape(coeff, (mat.shape[0], n_nodes, channels)), (1, 0, 2)
    )
