# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Quaternion-based Wigner-D and edge-frame utilities for DPA4/SeZM.

This module defines the quaternion helpers and Wigner-D evaluator used to
construct edge-aligned SO(3) rotation blocks in SeZM.
"""

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
)
from itertools import (
    permutations,
    product,
)
from typing import (
    Any,
    ClassVar,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.array_api import (
    NativeOP,
    xp_asarray_nodetach,
    xp_matmul,
    xp_take_along_axis,
)
from deepmd.dpmodel.binding import (
    set_buffer,
)
from deepmd.dpmodel.precision import (
    DEFAULT_PRECISION,
    get_xp_precision,
)

from .utils import (
    safe_norm,
)


@dataclass(frozen=True)
class WignerPolynomialCoefficients:
    """Runtime tables for evaluating one half of each complex Wigner block.

    The remaining entries follow from conjugate symmetry,
    ``D^l_{-m',-m} = (-1)^(m' - m) * conj(D^l_{m',m})``. The flat gather
    restores the packed matrix from primary, derived and zero entries.
    """

    size: int
    coefficients: np.ndarray
    degree: np.ndarray
    ra_power: np.ndarray
    rb_power: np.ndarray
    rb_sign: np.ndarray
    derived_primary_idx: np.ndarray
    derived_sign: np.ndarray
    flat_gather_idx: np.ndarray


@dataclass(frozen=True)
class _MonomialGroup:
    """One or two adjacent degrees evaluated in a common monomial basis."""

    degrees: tuple[int, ...]
    coefficient_name: str
    exponent_name: str


_POLY_LMIN = 11


def _monomial_groups(lmax: int) -> tuple[_MonomialGroup, ...]:
    """Pair odd degrees with the following even degree when present."""
    groups = []
    stop = min(lmax + 1, _POLY_LMIN)
    for first in range(3, stop, 2):
        degrees = tuple(range(first, min(first + 2, stop)))
        last = degrees[-1]
        name = f"C_l{first}" if first == last else f"C_combined_l{first}l{last}"
        groups.append(_MonomialGroup(degrees, name, f"exp_l{last}"))
    return tuple(groups)


def generate_monomials(
    n_vars: int,
    total_degree: int,
) -> list[tuple[int, ...]]:
    """List exponent tuples of a fixed total degree in lexicographic order.

    Each tuple has length ``n_vars`` and sums to ``total_degree``. Its
    position identifies the same column in the fit and derivative tables.
    """
    monomials: list[tuple[int, ...]] = []

    def _recurse(
        remaining_vars: int,
        remaining_degree: int,
        current: list[int],
    ) -> None:
        if remaining_vars == 1:
            monomials.append((*current, remaining_degree))
            return
        for i in range(remaining_degree + 1):
            _recurse(remaining_vars - 1, remaining_degree - i, [*current, i])

    _recurse(n_vars, total_degree, [])
    return monomials


def quaternion_normalize(q: Any, eps: float = 1e-7) -> Any:
    """Normalize quaternions with a differentiable epsilon floor."""
    return q / safe_norm(q, eps)


def quaternion_multiply(q1: Any, q2: Any) -> Any:
    """Hamilton product for batched quaternions in ``(w, x, y, z)`` order."""
    xp = array_api_compat.array_namespace(q1, q2)
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return xp.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quaternion_to_rotation_matrix(q: Any) -> Any:
    """
    Convert unit quaternions to 3x3 rotation matrices.

    The returned matrix is the active rotation represented by ``q``. In SeZM this is
    the global->local edge rotation, so multiplying the edge direction by this matrix
    sends it to local ``+Z``.
    """
    xp = array_api_compat.array_namespace(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    x2 = x * x
    y2 = y * y
    z2 = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    return xp.stack(
        [
            xp.stack(
                [1.0 - 2.0 * (y2 + z2), 2.0 * (xy - wz), 2.0 * (xz + wy)],
                axis=-1,
            ),
            xp.stack(
                [2.0 * (xy + wz), 1.0 - 2.0 * (x2 + z2), 2.0 * (yz - wx)],
                axis=-1,
            ),
            xp.stack(
                [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (x2 + y2)],
                axis=-1,
            ),
        ],
        axis=-2,
    )


def quaternion_z_rotation(gamma: Any) -> Any:
    """
    Create quaternions for a rotation about the local ``+Z`` axis.

    Parameters
    ----------
    gamma
        Roll angles in radians with shape ``(E,)``.

    Returns
    -------
    Array
        Quaternions with shape ``(E, 4)`` in ``(w, x, y, z)`` order.
    """
    xp = array_api_compat.array_namespace(gamma)
    half_gamma = 0.5 * gamma
    w = xp.cos(half_gamma)
    x = xp.zeros_like(gamma)
    y = xp.zeros_like(gamma)
    z = xp.sin(half_gamma)
    return xp.stack([w, x, y, z], axis=-1)


def _smooth_step_cinf(x: Any) -> Any:
    """
    Smooth ``C^inf`` step on ``[0, 1]``.

    This function equals exactly 0 and 1 at the endpoints, and transitions with all
    derivatives vanishing there. It is used only to blend the two valid quaternion
    charts; the geometric constraint itself is still enforced by the charts.
    """
    xp = array_api_compat.array_namespace(x)
    x_clamped = xp.clip(x, min=0.0, max=1.0)
    eps = float(xp.finfo(x_clamped.dtype).eps)
    left = xp.exp(-1.0 / xp.clip(x_clamped, min=eps))
    right = xp.exp(-1.0 / xp.clip(1.0 - x_clamped, min=eps))
    interior = left / (left + right)
    return xp.where(
        x_clamped <= 0.0,
        xp.zeros_like(x_clamped),
        xp.where(x_clamped >= 1.0, xp.ones_like(x_clamped), interior),
    )


def quaternion_nlerp(
    q0: Any,
    q1: Any,
    weight: Any,
    *,
    eps: float = 1e-7,
) -> Any:
    """
    Normalized linear interpolation on the shortest quaternion arc.

    ``q`` and ``-q`` represent the same spatial rotation. Aligning signs before the
    interpolation guarantees that the blended chart stays on the shorter great-circle
    segment in ``S^3``.
    """
    xp = array_api_compat.array_namespace(q0, q1, weight)
    dot = xp.sum(q0 * q1, axis=-1, keepdims=True)
    q1_aligned = xp.where(dot < 0.0, -q1, q1)
    blended = (1.0 - weight[..., None]) * q0 + weight[..., None] * q1_aligned
    return quaternion_normalize(blended, eps)


def _build_edge_quaternion_chart_pos_z(
    edge_unit: Any,
    eps: float,
) -> Any:
    """Quaternion chart regular away from the ``-Z`` pole."""
    xp = array_api_compat.array_namespace(edge_unit)
    x = edge_unit[..., 0]
    y = edge_unit[..., 1]
    z = edge_unit[..., 2]
    q = xp.stack([1.0 + z, y, -x, xp.zeros_like(x)], axis=-1)
    return quaternion_normalize(q, eps)


def _build_edge_quaternion_chart_neg_z(
    edge_unit: Any,
    eps: float,
) -> Any:
    """Quaternion chart regular away from the ``+Z`` pole."""
    xp = array_api_compat.array_namespace(edge_unit)
    x = edge_unit[..., 0]
    y = edge_unit[..., 1]
    z = edge_unit[..., 2]
    q = xp.stack([-x, xp.zeros_like(x), 1.0 - z, y], axis=-1)
    return quaternion_normalize(q, eps)


def build_edge_quaternion(
    edge_vec: Any,
    *,
    edge_len: Any = None,
    eps: float = 1e-7,
) -> Any:
    """
    Build stable edge quaternions for the SeZM local ``+Z`` convention.

    Both charts align the edge with local ``+Z`` and may differ by a roll
    about that axis. The ``+Z`` chart is regular away from the ``-Z`` pole
    and the ``-Z`` chart is regular away from the ``+Z`` pole. Their overlap
    uses sign-aligned normalized interpolation with a smooth blend weight.

    Parameters
    ----------
    edge_vec
        Edge vectors with shape ``(E, 3)``.
    edge_len
        Optional edge lengths with shape ``(E, 1)``. When omitted, lengths are
        recomputed from ``edge_vec``.
    eps
        Numerical floor used in vector and quaternion normalization.

    Returns
    -------
    Array
        Regularized quaternions with shape ``(E, 4)`` in ``(w, x, y, z)`` order.
    """
    xp = array_api_compat.array_namespace(edge_vec)
    if edge_len is None:
        edge_len = safe_norm(edge_vec, eps)
    else:
        edge_len = xp.sqrt(edge_len * edge_len + eps * eps)
    edge_unit = edge_vec / edge_len
    q_pos = _build_edge_quaternion_chart_pos_z(edge_unit, eps)
    q_neg = _build_edge_quaternion_chart_neg_z(edge_unit, eps)
    blend = _smooth_step_cinf(0.5 * (edge_unit[..., 2] + 1.0))
    return quaternion_nlerp(q_neg, q_pos, blend, eps=eps)


class WignerDCalculator(NativeOP):
    """
    Quaternion-driven Wigner-D blocks for the SeZM packed real spherical basis.

    The scalar block is the identity. Degrees one and two use a Cartesian
    rotation and a degree-four quaternion contraction, respectively. Degrees
    three through ten share monomial projections in adjacent pairs. Higher
    degrees use the generic polynomial evaluator.

    The descriptor owns the record. It supplies the precision, angular cutoff
    and degree-one convention when restoring the calculator.
    """

    _SMALL_ORDER_CACHE_CPU_FP64: ClassVar[dict[str, np.ndarray] | None] = None

    def __init__(
        self,
        lmax: int,
        *,
        eps: float = 1e-7,
        precision: str = DEFAULT_PRECISION,
    ) -> None:
        self.lmax = int(lmax)
        if self.lmax < 0:
            raise ValueError("`lmax` must be non-negative")
        self.precision = precision
        self.eps = float(eps)
        self.dim_full = (self.lmax + 1) ** 2
        self.poly_lmin = _POLY_LMIN
        self._groups = _monomial_groups(self.lmax)
        self.poly_offset = self.poly_lmin * self.poly_lmin

        set_buffer(self, "l1_perm", np.array([1, 2, 0], dtype=np.int64))
        l1_sign = np.array([-1.0, -1.0, 1.0], dtype=np.float64)
        set_buffer(self, "l1_sign_outer", np.outer(l1_sign, l1_sign))

        if self.lmax >= self.poly_lmin:
            self.poly_coeffs = self._precompute_wigner_coefficients(
                self.lmax,
                lmin=self.poly_lmin,
            )
            U_re, U_im, U_re_t, U_im_t = self._assemble_block_diagonal_real_basis(
                lmin=self.poly_lmin, lmax=self.lmax
            )
            set_buffer(self, "poly_u_re", U_re)
            set_buffer(self, "poly_u_im", U_im)
            set_buffer(self, "poly_u_re_t", U_re_t)
            set_buffer(self, "poly_u_im_t", U_im_t)

        # Functional block-diagonal assembly: precompute a gather index mapping each
        # flat ``(row, col)`` of ``D_full`` to its slot in the concatenated per-degree
        # block values (the trailing slot holds the off-block zero). Degree ``l``
        # occupies rows/cols ``[l**2, (l+1)**2)`` regardless of which kernel produced
        # it, so the index is fully determined by ``lmax``. A gather avoids
        # in-place block assignment during export.
        dim = self.dim_full
        small_lmax = min(self.lmax, self.poly_lmin - 1)
        segments = [(ell * ell, 2 * ell + 1) for ell in range(small_lmax + 1)]
        if self.lmax >= self.poly_lmin:
            segments.append((self.poly_offset, dim - self.poly_offset))
        n_values = sum(block_dim * block_dim for _, block_dim in segments)
        full_idx = np.full(dim * dim, n_values, dtype=np.int64)
        base = 0
        for offset, block_dim in segments:
            local = np.arange(block_dim, dtype=np.int64)
            rows = offset + local[:, None]
            cols = offset + local[None, :]
            src = base + (local[:, None] * block_dim + local[None, :])
            full_idx[(rows * dim + cols).reshape(-1)] = src.reshape(-1)
            base += block_dim * block_dim
        set_buffer(self, "full_gather_idx", full_idx)

        if self.lmax >= 2:
            kernels = self._get_small_order_cache_cpu_fp64(self.lmax)
            self._set_small_order_kernels(kernels)

    def call(self, edge_quaternion: Any) -> tuple[Any, Any]:
        """
        Build packed block-diagonal Wigner-D matrices from edge quaternions.

        Parameters
        ----------
        edge_quaternion
            Unit quaternions with shape ``(E, 4)`` representing the global->local
            edge rotation.

        Returns
        -------
        tuple[Array, Array]
            ``(D_full, Dt_full)`` with shape ``(E, (lmax+1)^2, (lmax+1)^2)``.
        """
        xp = array_api_compat.array_namespace(edge_quaternion)
        device = array_api_compat.device(edge_quaternion)
        n_edge = edge_quaternion.shape[0]
        blocks, poly = self._rotation_blocks(edge_quaternion, lmin=0)
        if poly is not None:
            blocks.append(poly)

        # Off-diagonal entries gather a scalar zero block. Its (E, 1, 1)
        # shape keeps the padding distinct from (E, 1) distance adjoints
        # during common subexpression elimination.
        blocks.append(xp.zeros_like(blocks[0]))
        values = xp.concat(
            [xp.reshape(b, (n_edge, b.shape[-1] * b.shape[-1])) for b in blocks],
            axis=1,
        )
        idx = xp_asarray_nodetach(xp, self.full_gather_idx, device=device)
        D_full = xp.reshape(
            xp.take(values, idx, axis=1),
            (n_edge, self.dim_full, self.dim_full),
        )
        Dt_full = xp.matrix_transpose(D_full)
        return D_full, Dt_full

    def forward_zonal(
        self,
        edge_quaternion: Any,
        lmin: int = 1,
    ) -> Any:
        """
        Build local ``m=0`` to global coupling for GIE.

        The returned layout matches the packed node rows for degrees
        ``lmin..lmax``: each degree contributes ``2l+1`` values in packed
        ``m=-l..l`` order. These values are equivalent to gathering
        ``Dt_full[:, row(l, m), col(l, 0)]`` from :meth:`call` over the
        same degree range.

        Parameters
        ----------
        edge_quaternion
            Unit quaternions with shape ``(E, 4)`` representing the global->local
            edge rotation.
        lmin
            First degree to return.

        Returns
        -------
        Array
            Zonal coupling with shape
            ``(E, max(0, (lmax + 1) ** 2 - lmin ** 2))``.
        """
        lmin = int(lmin)
        if lmin < 1:
            raise ValueError("`lmin` must be >= 1")
        xp = array_api_compat.array_namespace(edge_quaternion)
        if self.lmax < lmin:
            return xp.zeros(
                (edge_quaternion.shape[0], 0),
                dtype=get_xp_precision(xp, self.precision),
                device=array_api_compat.device(edge_quaternion),
            )
        blocks, poly = self._rotation_blocks(edge_quaternion, lmin)
        zonal = [block[:, degree, :] for degree, block in enumerate(blocks, lmin)]
        if poly is not None:
            for degree in range(max(lmin, self.poly_lmin), self.lmax + 1):
                offset = degree * degree - self.poly_offset
                end = offset + 2 * degree + 1
                zonal.append(poly[:, offset + degree, offset:end])
        return xp.concat(zonal, axis=1)

    def _rotation_blocks(
        self, edge_quaternion: Any, lmin: int
    ) -> tuple[list[Any], Any | None]:
        """Evaluate individual low degrees and one packed high-degree matrix."""
        xp = array_api_compat.array_namespace(edge_quaternion)
        dtype = get_xp_precision(xp, self.precision)
        device = array_api_compat.device(edge_quaternion)
        q = quaternion_normalize(xp.astype(edge_quaternion, dtype), eps=self.eps)
        n_edge = q.shape[0]
        blocks = []
        if lmin == 0:
            blocks.append(xp.ones((n_edge, 1, 1), dtype=dtype, device=device))
        if lmin <= 1 <= self.lmax:
            blocks.append(self._compute_l1_block(q))
        if lmin <= 2 <= self.lmax:
            blocks.append(self._compute_l2_block(q))

        for group in self._groups:
            last = group.degrees[-1]
            if last < lmin:
                continue
            monomials = self._monomial_matrix(q, group.exponent_name, 2 * last)
            coeff = xp_asarray_nodetach(
                xp,
                getattr(self, f"_small_order_{group.coefficient_name}"),
                dtype=dtype,
                device=device,
            )
            flat = xp_matmul(monomials, xp.permute_dims(coeff, (1, 0)))
            offset = 0
            for degree in group.degrees:
                width = 2 * degree + 1
                end = offset + width * width
                if degree >= lmin:
                    block = xp.reshape(flat[:, offset:end], (n_edge, width, width))
                    blocks.append(block)
                offset = end

        poly = None
        if self.lmax >= self.poly_lmin:
            poly = self._polynomial_blocks(
                q,
                self.poly_coeffs,
                (self.poly_u_re, self.poly_u_im, self.poly_u_re_t, self.poly_u_im_t),
            )
        return blocks, poly

    @classmethod
    def _get_small_order_cache_cpu_fp64(cls, lmax: int) -> dict[str, np.ndarray]:
        """Generate the required low-order kernel coefficients on CPU fp64."""
        target_lmax = min(lmax, _POLY_LMIN - 1)
        if cls._SMALL_ORDER_CACHE_CPU_FP64 is None:
            cls._SMALL_ORDER_CACHE_CPU_FP64 = {}
        cache = cls._SMALL_ORDER_CACHE_CPU_FP64
        if f"exp_l{target_lmax}" not in cache:
            cache.update(cls._generate_small_order_cache_cpu_fp64(target_lmax))
        return cache

    def _set_small_order_kernels(self, kernels: dict[str, np.ndarray]) -> None:
        """Bind only the tables for the configured degrees on the calculator."""
        set_buffer(self, "_small_order_C_l2", kernels["C_l2"], persistent=False)
        for group in self._groups:
            for name in (group.coefficient_name, group.exponent_name):
                set_buffer(
                    self, f"_small_order_{name}", kernels[name], persistent=False
                )

    @classmethod
    def _generate_small_order_cache_cpu_fp64(cls, lmax: int) -> dict[str, np.ndarray]:
        """Fit float64 monomial coefficients to generic Wigner blocks.

        The fit uses a seeded sample of unit quaternions. The cache retains
        both odd-degree projections and paired projections so that smaller
        angular cutoffs can reuse the tables.
        """
        rng = np.random.default_rng(20260404)

        max_monomials = math.comb(2 * lmax + 3, 3)
        n_fit = min(2048, max(128, 2 * max_monomials))
        q_fit = rng.standard_normal((n_fit, 4))
        q_fit = quaternion_normalize(q_fit, eps=float(np.finfo(np.float64).eps))
        ref_blocks = cls._compute_generic_reference_blocks(q_fit, lmax=lmax)

        monomials: dict[int, list[tuple[int, ...]]] = {}
        cache: dict[str, np.ndarray] = {}
        for degree in range(2, lmax + 1):
            terms = generate_monomials(4, 2 * degree)
            monomials[degree] = terms
            exponents = np.array(terms, dtype=np.int64)
            coeff = cls._solve_monomial_coefficients(
                q_fit, ref_blocks[degree], exponents
            )
            if degree == 2:
                # Descending exponent order follows the first occurrence of
                # each monomial in a row-major fourfold quaternion product.
                cache["exp_l2"] = np.ascontiguousarray(exponents[::-1])
                cache["C_l2"], cache["C_l2_monomial"] = cls._build_l2_tables(
                    coeff[:, ::-1], cache["exp_l2"]
                )
            else:
                cache[f"exp_l{degree}"] = exponents
                cache[f"C_l{degree}"] = coeff

        for group in _monomial_groups(lmax):
            if len(group.degrees) == 2:
                odd, even = group.degrees
                cache[group.coefficient_name] = cls._combine_monomial_coefficients(
                    cache[f"C_l{odd}"],
                    cache.pop(f"C_l{even}"),
                    monomials[odd],
                    monomials[even],
                )
        return cache

    @classmethod
    def _compute_generic_reference_blocks(
        cls,
        edge_quaternion: Any,
        *,
        lmax: int,
    ) -> dict[int, np.ndarray]:
        """Evaluate the generic SeZM polynomial path and extract per-degree blocks."""
        coeffs = cls._precompute_wigner_coefficients(
            lmax,
            lmin=2,
        )
        basis = cls._assemble_block_diagonal_real_basis(lmin=2, lmax=lmax)
        D_ref = cls._polynomial_blocks(edge_quaternion, coeffs, basis)
        ref_blocks: dict[int, np.ndarray] = {}
        offset = 0
        for ell in range(2, lmax + 1):
            block_size = 2 * ell + 1
            block_end = offset + block_size
            ref_blocks[ell] = D_ref[:, offset:block_end, offset:block_end]
            offset = block_end
        return ref_blocks

    @classmethod
    def _solve_monomial_coefficients(
        cls,
        edge_quaternion: np.ndarray,
        D_block: np.ndarray,
        monomial_exponents: np.ndarray,
    ) -> np.ndarray:
        """Solve the flattened monomial coefficient matrix for one low-order block."""
        max_power = int(monomial_exponents.sum(axis=1).max())
        powers = cls._precompute_powers(edge_quaternion, max_power)
        M = cls._build_monomial_matrix(powers, monomial_exponents)
        Y = np.reshape(D_block, (edge_quaternion.shape[0], -1))
        return np.ascontiguousarray(np.linalg.lstsq(M, Y, rcond=None)[0].T)

    @staticmethod
    def _build_l2_tables(
        coeff: np.ndarray,
        exponents: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct dense and compact degree-two tables from the same fit.

        Each monomial splits equally over its distinct index permutations.
        Summing the shares in float64 preserves the rounding of the dense
        coefficients in the compact representation.
        """
        dense = np.zeros((5, 5, 4, 4, 4, 4), dtype=coeff.dtype)
        compact = np.zeros((len(exponents), 25), dtype=coeff.dtype)
        for column, powers in enumerate(exponents):
            indices = np.repeat(np.arange(4, dtype=np.int64), powers)
            tuples = set(permutations(indices))
            values = coeff[:, column]
            share = np.where(np.abs(values) < 1e-15, 0.0, values) / len(tuples)
            for a, b, c, d in tuples:
                dense[:, :, a, b, c, d] = share.reshape(5, 5)
                compact[column] += share
        return dense, compact

    @staticmethod
    def _combine_monomial_coefficients(
        odd_coeff: np.ndarray,
        even_coeff: np.ndarray,
        odd_terms: list[tuple[int, ...]],
        even_terms: list[tuple[int, ...]],
    ) -> np.ndarray:
        """Lift the odd block to the next degree's monomial basis.

        Multiplication by the sum of squared quaternion components raises
        the polynomial degree by two and preserves values on the unit sphere.
        The odd block precedes the even block in the shared projection.
        """
        index = {term: i for i, term in enumerate(even_terms)}
        lifted = np.zeros((odd_coeff.shape[0], len(even_terms)), dtype=odd_coeff.dtype)
        for column, (a, b, c, d) in enumerate(odd_terms):
            for term in (
                (a + 2, b, c, d),
                (a, b + 2, c, d),
                (a, b, c + 2, d),
                (a, b, c, d + 2),
            ):
                lifted[:, index[term]] += odd_coeff[:, column]
        return np.concatenate([lifted, even_coeff], axis=0)

    @staticmethod
    def _precompute_powers(
        q: Any,
        max_power: int,
    ) -> Any:
        """Precompute powers ``q_i^k`` as a dense table with shape ``(4, max_power+1, E)``.

        Explicit multiplication keeps the short power chain pointwise in
        forward and backward evaluation.
        """
        xp = array_api_compat.array_namespace(q)
        components = xp.permute_dims(q, (1, 0))
        ones = xp.ones_like(components)
        if max_power == 0:
            return ones[:, None, :]
        powers = [ones, components]
        for _ in range(max_power - 1):
            powers.append(powers[-1] * components)
        return xp.stack(powers, axis=1)

    @staticmethod
    def _build_monomial_matrix(
        powers: Any,
        monomial_exponents: Any,
    ) -> Any:
        """Assemble the monomial design matrix for one fixed degree.

        The four gathered factor rows are combined by explicit multiplies:
        ``prod(dim=0)`` lowers to a ``cumprod`` scan pair (forward plus
        leave-one-out backward) on the large ``(4, M, E)`` intermediate,
        while two multiply levels keep the chain pointwise and fusable.
        """
        xp = array_api_compat.array_namespace(powers)
        n_mono = monomial_exponents.shape[0]
        n_edge = powers.shape[-1]
        gather_idx = xp.broadcast_to(
            xp.permute_dims(monomial_exponents, (1, 0))[:, :, None],
            (4, n_mono, n_edge),
        )
        selected = xp_take_along_axis(powers, gather_idx, axis=1)
        product = (selected[0] * selected[1]) * (selected[2] * selected[3])
        return xp.permute_dims(product, (1, 0))

    def _monomial_matrix(
        self,
        edge_quaternion: Any,
        exp_name: str,
        max_power: int,
    ) -> Any:
        """Evaluate one degree kernel's monomial basis via the dense power-table chain."""
        xp = array_api_compat.array_namespace(edge_quaternion)
        device = array_api_compat.device(edge_quaternion)
        powers = self._precompute_powers(edge_quaternion, max_power)
        return self._build_monomial_matrix(
            powers,
            xp_asarray_nodetach(
                xp, getattr(self, f"_small_order_{exp_name}"), device=device
            ),
        )

    def _compute_l1_block(self, edge_quaternion: Any) -> Any:
        """Compute the vector block directly from the Cartesian rotation matrix."""
        xp = array_api_compat.array_namespace(edge_quaternion)
        device = array_api_compat.device(edge_quaternion)
        rot_mat = quaternion_to_rotation_matrix(edge_quaternion)
        perm = xp_asarray_nodetach(xp, self.l1_perm, device=device)
        rot_perm = xp.take(xp.take(rot_mat, perm, axis=-2), perm, axis=-1)
        sign = xp_asarray_nodetach(
            xp, self.l1_sign_outer, dtype=edge_quaternion.dtype, device=device
        )
        return rot_perm * sign

    def _compute_l2_block(self, edge_quaternion: Any) -> Any:
        """Compute the ``l=2`` block from the degree-4 quaternion contraction."""
        xp = array_api_compat.array_namespace(edge_quaternion)
        device = array_api_compat.device(edge_quaternion)
        n_edge = edge_quaternion.shape[0]
        q2 = edge_quaternion[..., :, None] * edge_quaternion[..., None, :]
        q4 = q2[..., :, :, None, None] * q2[..., None, None, :, :]
        c_l2 = xp_asarray_nodetach(
            xp,
            self._small_order_C_l2,
            dtype=edge_quaternion.dtype,
            device=device,
        )
        # einsum "nabcd,ijabcd->nij" as a flattened matmul over the (a, b, c, d) axes.
        q4_flat = xp.reshape(q4, (n_edge, 256))
        c_flat = xp.reshape(c_l2, (25, 256))
        out = xp_matmul(q4_flat, xp.permute_dims(c_flat, (1, 0)))
        return xp.reshape(out, (n_edge, 5, 5))

    @staticmethod
    def _complex_powers(re: Any, im: Any, degree: int) -> tuple[Any, Any]:
        """Tabulate complex powers from zero through the largest angular order."""
        xp = array_api_compat.array_namespace(re)
        real = [xp.ones_like(re)]
        imag = [xp.zeros_like(im)]
        for _ in range(degree):
            x, y = real[-1], imag[-1]
            real.append(x * re - y * im)
            imag.append(x * im + y * re)
        return xp.stack(real, axis=1), xp.stack(imag, axis=1)

    @staticmethod
    def _build_complex_to_real_sh_block(ell: int) -> np.ndarray:
        """
        Build the complex-to-real basis transform for one ``ell`` block.

        The packed real basis follows the SeZM convention
        ``m = -ell, ..., +ell`` inside each block. This unitary transform defines the
        real tesseral basis used by the packed ``D_full`` layout.
        """
        size = 2 * ell + 1
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        U = np.zeros((size, size), dtype=np.complex128)
        for m in range(-ell, ell + 1):
            row = m + ell
            if m == 0:
                U[row, ell] = 1.0
            elif m > 0:
                U[row, m + ell] = inv_sqrt2
                U[row, -m + ell] = ((-1) ** m) * inv_sqrt2
            else:
                U[row, -m + ell] = -1j * inv_sqrt2
                U[row, m + ell] = ((-1) ** m) * 1j * inv_sqrt2
        return U

    @classmethod
    def _assemble_block_diagonal_real_basis(
        cls, *, lmin: int, lmax: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Assemble the complex-to-real basis and its contiguous transposes."""
        size = (lmax + 1) ** 2 - lmin * lmin
        real = np.zeros((size, size), dtype=np.float64)
        imag = np.zeros_like(real)
        for degree in range(lmin, lmax + 1):
            block = cls._build_complex_to_real_sh_block(degree)
            start = degree * degree - lmin * lmin
            rows = slice(start, start + 2 * degree + 1)
            real[rows, rows] = block.real
            imag[rows, rows] = block.imag
        return real, imag, np.ascontiguousarray(real.T), np.ascontiguousarray(imag.T)

    @staticmethod
    def _quaternion_to_ra_rb_real(
        q: Any,
    ) -> tuple[Any, Any, Any, Any]:
        """
        Decompose quaternion components into the Cayley-Klein pair used by the generic path.

        For ``q = (w, x, y, z)`` the SeZM real-basis convention is aligned by

        ``Ra = w - i z`` and ``Rb = y - i x``.

        This pairing matches the packed SeZM real spherical-harmonics ordering used by
        the block-diagonal ``D_full`` layout.
        """
        w = q[..., 0]
        x = q[..., 1]
        y = q[..., 2]
        z = q[..., 3]
        return w, -z, y, -x

    @classmethod
    def _precompute_wigner_coefficients(
        cls, lmax: int, *, lmin: int = 0
    ) -> WignerPolynomialCoefficients:
        """Tabulate the homogeneous quaternion polynomials and symmetry gather."""
        if lmin < 0:
            raise ValueError("`lmin` must be non-negative")
        if lmax < lmin:
            raise ValueError("`lmax` must be >= `lmin`")

        # Pick one representative of each conjugate pair. The nonnegative
        # row half of the antidiagonal includes the fixed point (0, 0).
        primary = []
        derived = []
        for ell in range(lmin, lmax + 1):
            for mp, m in product(range(-ell, ell + 1), repeat=2):
                if mp + m > 0 or (mp + m == 0 and mp >= 0):
                    primary.append((ell, mp, m))
                else:
                    derived.append((ell, mp, m))

        # Every off-block position gathers the trailing zero in the packed
        # array of primary and derived values. The central index of each
        # degree block is ell**2 + ell relative to the full basis.
        n_primary = len(primary)
        size = (lmax + 1) ** 2 - lmin * lmin
        gather = np.full((size, size), n_primary + len(derived), dtype=np.int64)
        coefficients = np.zeros((lmax + 1, n_primary), dtype=np.float64)
        degree = np.empty(n_primary, dtype=np.int64)
        for idx, (ell, mp, m) in enumerate(primary):
            center = ell * (ell + 1) - lmin * lmin
            gather[center + mp, center + m] = idx
            scale = math.sqrt(
                math.comb(2 * ell, ell + mp) / math.comb(2 * ell, ell + m)
            )
            first = max(0, mp - m)
            last = min(ell + mp, ell - m)
            degree[idx] = last - first
            for rho in range(first, last + 1):
                coefficients[rho - first, idx] = (
                    (-1) ** rho
                    * math.comb(ell + mp, rho)
                    * math.comb(ell - mp, ell - m - rho)
                    * scale
                )

        derived_primary_idx = np.empty(len(derived), dtype=np.int64)
        derived_sign = np.empty(len(derived), dtype=np.float64)
        for idx, (ell, mp, m) in enumerate(derived):
            center = ell * (ell + 1) - lmin * lmin
            gather[center + mp, center + m] = n_primary + idx
            derived_primary_idx[idx] = gather[center - mp, center - m]
            derived_sign[idx] = (-1) ** (mp - m)

        _, rows, cols = np.asarray(primary, dtype=np.int64).T
        return WignerPolynomialCoefficients(
            size=size,
            coefficients=coefficients,
            degree=degree,
            ra_power=rows + cols,
            rb_power=np.abs(cols - rows),
            rb_sign=np.where(cols < rows, -1.0, 1.0),
            derived_primary_idx=derived_primary_idx,
            derived_sign=derived_sign,
            flat_gather_idx=gather.reshape(-1),
        )

    @classmethod
    def _polynomial_blocks(
        cls,
        q: Any,
        coeffs: WignerPolynomialCoefficients,
        basis: tuple[Any, Any, Any, Any],
    ) -> Any:
        """Evaluate the generic Wigner polynomials in the packed real basis."""
        ra_re, ra_im, rb_re, rb_im = cls._quaternion_to_ra_rb_real(q)
        D_re, D_im = cls._wigner_d_matrix_realpair(ra_re, ra_im, rb_re, rb_im, coeffs)
        return cls._wigner_d_pair_to_real(D_re, D_im, basis)

    @staticmethod
    def _wigner_d_matrix_realpair(
        ra_re: Any,
        ra_im: Any,
        rb_re: Any,
        rb_im: Any,
        coeffs: WignerPolynomialCoefficients,
    ) -> tuple[Any, Any]:
        """
        Evaluate the complex Wigner blocks in real/imaginary form.

        Each primary entry factors into ``Ra ** (mp + m)``, a power of
        ``Rb`` or its conjugate, and a homogeneous polynomial in the squared
        magnitudes. Keeping the complex powers in Cartesian form preserves
        transverse derivatives when either factor vanishes at a pole.
        """
        xp = array_api_compat.array_namespace(ra_re)
        device = array_api_compat.device(ra_re)
        n_batch = ra_re.shape[0]
        output_dtype = ra_re.dtype
        f64 = xp.float64
        ra_re = xp.astype(ra_re, f64, copy=False)
        ra_im = xp.astype(ra_im, f64, copy=False)
        rb_re = xp.astype(rb_re, f64, copy=False)
        rb_im = xp.astype(rb_im, f64, copy=False)

        def cv(arr: np.ndarray) -> Any:
            return xp_asarray_nodetach(xp, arr, device=device)

        lmax = coeffs.coefficients.shape[0] - 1
        ra_sq = (ra_re * ra_re + ra_im * ra_im)[:, None]
        rb_sq = (rb_re * rb_re + rb_im * rb_im)[:, None]
        coefficients = cv(coeffs.coefficients)
        degree = cv(coeffs.degree)
        # Step k evaluates the degree-k sum by multiplying the preceding
        # terms by |Ra|² and appending the pure |Rb|^(2k) term.
        value = coefficients[0, :][None, :]
        rb_term = rb_sq
        for k in range(1, lmax + 1):
            updated = value * ra_sq + coefficients[k, :][None, :] * rb_term
            value = xp.where(degree[None, :] >= k, updated, value)
            rb_term = rb_term * rb_sq

        def powers(re: Any, im: Any, indices: np.ndarray) -> tuple[Any, Any]:
            real, imag = WignerDCalculator._complex_powers(re, im, 2 * lmax)
            index = cv(indices)
            return xp.take(real, index, axis=1), xp.take(imag, index, axis=1)

        ar, ai = powers(ra_re, ra_im, coeffs.ra_power)
        br, bi = powers(rb_re, rb_im, coeffs.rb_power)
        bi = bi * cv(coeffs.rb_sign)[None, :]
        result_re = value * (ar * br - ai * bi)
        result_im = value * (ar * bi + ai * br)

        # Symmetry completion + scatter as one functional gather (see
        # ``_precompute_wigner_coefficients`` for ``flat_gather_idx``).
        derived_primary_idx = cv(coeffs.derived_primary_idx)
        derived_sign = cv(coeffs.derived_sign)
        zero_col = xp.zeros((n_batch, 1), dtype=f64, device=device)
        flat_idx = cv(coeffs.flat_gather_idx)

        def assemble(primary: Any, sign: Any) -> Any:
            derived = sign[None, :] * xp.take(primary, derived_primary_idx, axis=1)
            packed = xp.concat([primary, derived, zero_col], axis=1)
            matrix = xp.reshape(
                xp.take(packed, flat_idx, axis=1),
                (n_batch, coeffs.size, coeffs.size),
            )
            return xp.astype(matrix, output_dtype)

        return assemble(result_re, derived_sign), assemble(result_im, -derived_sign)

    @staticmethod
    def _wigner_d_pair_to_real(
        D_re: Any,
        D_im: Any,
        basis: tuple[Any, Any, Any, Any],
    ) -> Any:
        """Compute the real part of the basis change U D U^H."""
        xp = array_api_compat.array_namespace(D_re)
        device = array_api_compat.device(D_re)
        U_re, U_im, U_re_t, U_im_t = basis
        U_re = xp_asarray_nodetach(xp, U_re, dtype=D_re.dtype, device=device)
        U_im = xp_asarray_nodetach(xp, U_im, dtype=D_re.dtype, device=device)
        U_re_t = xp_asarray_nodetach(xp, U_re_t, dtype=D_re.dtype, device=device)
        U_im_t = xp_asarray_nodetach(xp, U_im_t, dtype=D_re.dtype, device=device)

        temp_re = xp_matmul(D_re, U_re_t) + xp_matmul(D_im, U_im_t)
        temp_im = xp_matmul(D_im, U_re_t) - xp_matmul(D_re, U_im_t)
        return xp_matmul(U_re, temp_re) - xp_matmul(U_im, temp_im)
