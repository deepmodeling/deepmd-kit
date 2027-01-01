# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verified spherical-grid quadrature tables and separable factorizations."""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import numpy as np
import torch

__all__ = [
    "GRID_PRODUCT_ATOL",
    "GRID_PRODUCT_RTOL",
    "bind_training_grid",
    "product_tensor",
    "scalar_product_weights",
    "separable_grid",
    "verified_grid_tables",
]


GRID_PRODUCT_ATOL = 1e-7
GRID_PRODUCT_RTOL = 2e-7


def product_tensor(synthesis: np.ndarray, analysis: np.ndarray) -> np.ndarray:
    """Contract two grid projectors of shape (grid, coeff) into (out, in, in)."""
    synthesis = np.asarray(synthesis, dtype=np.float64)
    analysis = np.asarray(analysis, dtype=np.float64)
    return np.einsum("gi,gj,gk->ijk", analysis, synthesis, synthesis, optimize=True)


def scalar_product_weights(
    grid: Any, *, project_inversion: bool
) -> torch.Tensor | None:
    """Verify the scalar product against the actual spherical projectors.

    The normalized Gram residual bounds both adjoints in the Haar metric.
    An inversion-projected grid evaluates its two parity blocks independently.
    A full grid also needs the cross-parity coefficients to vanish.
    """
    if (
        grid._scalar_product_weight is None
        or grid.projector.lebedev_precision < 2 * grid.lmax
    ):
        return None
    diagonal = grid._scalar_product_weight.flatten()
    basis = grid._to_grid_mat.detach().to(device="cpu", dtype=torch.float64)
    basis = basis / diagonal.detach().to(device="cpu", dtype=torch.float64).sqrt()
    weights = grid._from_grid_t.detach()[:, :1].to(device="cpu", dtype=torch.float64)
    if project_inversion:
        slots = torch.arange(basis.shape[1], dtype=torch.int64, device="cpu")
        odd = (slots.sqrt().long() % 2).bool()
        sections = (basis[:, ~odd], basis[:, odd])
    else:
        sections = (basis,)
    for section in sections:
        error = section.T @ (weights * section)
        error.diagonal().sub_(1)
        if not torch.isfinite(error).all() or (
            torch.linalg.matrix_norm(error, ord=2) > torch.finfo(torch.float32).eps
        ):
            return None
    return diagonal


def separable_grid(
    degree: int,
    synthesis: torch.Tensor,
    analysis: torch.Tensor,
    *,
    project_inversion: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Factor a spherical product only if its bilinear coefficients agree.

    The polar rule integrates polynomials through degree 3L. The uniform
    azimuthal rule has more than 3L points. Their positive polar nodes and
    first-quadrant azimuths each represent eight reflected directions.
    An inversion-projected source omits odd-parity triples by construction.
    A direct product must match the full coefficient map, including zeros.
    """
    from deepmd.dpmodel.math.spherical_harmonics import (
        real_spherical_harmonics,
    )

    rings = 3 * degree // 4 + 1
    mu, weights = np.polynomial.legendre.leggauss(2 * rings)
    mu, weights = mu[rings:], weights[rings:] / rings
    points = np.stack((np.zeros_like(mu), mu, np.sqrt(1 - mu**2)), axis=1)
    slots = np.arange((degree + 1) ** 2, dtype=np.int64)
    ell = np.sqrt(slots).astype(int)
    order = slots - ell * (ell + 1)
    # At phi = 0 the positive orders give both sine and cosine amplitudes.
    harmonic = real_spherical_harmonics(points, degree)
    values = harmonic[:, ell * (ell + 1) + abs(order)]
    angles = (np.arange(rings, dtype=np.float64) + 0.5) * (np.pi / (2 * rings))
    modes = np.arange(-degree, degree + 1, dtype=np.int64)
    phase = np.outer(angles, abs(modes))
    fourier = np.where(modes < 0, np.sin(phase), np.cos(phase))

    # Integrate the actual FP32 factors in FP64. A triple survives only
    # if its three signs multiply to +1 for every reflection generator.
    fourier = fourier.astype(np.float32)

    def coefficients(
        t: np.ndarray, f: np.ndarray, signs: np.ndarray | None
    ) -> np.ndarray:
        tensor = product_tensor(t, f)
        if signs is None:
            return tensor
        parity = signs[:, None, None] ^ signs[None, :, None] ^ signs[None, None, :]
        tensor[parity != 0] = 0
        return tensor

    source = coefficients(
        synthesis.detach().cpu().double().numpy(),
        analysis.detach().cpu().double().numpy(),
        ell % 2 if project_inversion else None,
    )
    # Inversion, a half-turn about the polar axis and azimuthal reflection.
    signs = 4 * (ell % 2) + 2 * (order % 2) + (order < 0)

    # A ring weight can multiply the analysis row or be split evenly
    # between the two synthesis rows. Both represent the same trilinear
    # integral, but rounding the factors to FP32 affects different entries.
    # Frozen parity projections keep the analysis-weighted convention.
    candidates = [(values, values * weights[:, None])]
    if not project_inversion:
        candidates.append((values * np.sqrt(weights[:, None]), values))
    for basis, dual in candidates:
        polar = np.stack((basis, dual * (2 * ell + 1))).astype(np.float32)
        fields = polar.astype(np.float64)[:, :, None, :] * fourier[:, degree + order]
        target = coefficients(*fields.reshape(2, -1, len(slots)), signs)
        if np.allclose(target, source, rtol=GRID_PRODUCT_RTOL, atol=GRID_PRODUCT_ATOL):
            return torch.from_numpy(polar), torch.from_numpy(fourier)
    return None


def verified_grid_tables(
    grid: Any,
    scalar_only: bool,
    *,
    separable_degrees: tuple[int, ...] = (5, 6),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack verified single-frame contractions or retain the original tables.

    For a scalar output the product has degree at most twice the input
    degree. The actual frozen projectors must also reproduce the Haar
    metric D in both parity blocks. Bounding the spectral norm of
    D^(-1/2) G D^(-1/2) - I bounds the bilinear form and both adjoints
    in the corresponding weighted norms, including after FP32 rounding.
    """
    synthesis, analysis = grid._to_grid_mat, grid._from_grid_t
    order = grid._grid_order
    if order is None:
        order = torch.as_tensor(
            np.argsort(grid._grid_parity(), kind="stable"), device=synthesis.device
        )
    tables = synthesis, analysis.contiguous(), order
    if not grid.parity or grid.n_frames != 1:
        return tables
    if not scalar_only and grid.lmax not in separable_degrees:
        return tables

    # The half-sphere rule omits cross-parity terms by construction.
    # The verification uses the same partition as the packed CUDA kernel.
    slots = torch.arange((grid.lmax + 1) ** 2, dtype=torch.int64, device="cpu")
    odd = (slots.sqrt().long() % 2).bool()
    parts = slots[~odd], slots[odd]
    if not torch.equal(order.cpu(), torch.cat(parts)):
        return tables
    if not scalar_only:
        factors = separable_grid(grid.lmax, synthesis, analysis, project_inversion=True)
        return (*factors, order.new_empty(0)) if factors is not None else tables
    diagonal = scalar_product_weights(grid, project_inversion=True)
    if diagonal is None:
        return tables
    return diagonal, analysis.new_empty(0), order.new_empty(0)


@torch.inference_mode(False)
def _refresh_training_grid(grid: Any, incompatible_keys: Any = None) -> None:
    """Verify the current projector, including matrices loaded from a checkpoint."""
    del incompatible_keys
    synthesis = grid._to_grid_mat
    analysis = grid._from_grid_t
    grid._training_polar = None
    grid._training_azimuth = None
    grid._training_scalar = False
    if (
        synthesis.is_meta
        or synthesis.dtype != torch.float32
        or synthesis.shape != analysis.shape
        or synthesis.shape[1] != (grid.lmax + 1) ** 2
    ):
        return
    grid._training_scalar = (
        scalar_product_weights(grid, project_inversion=False) is not None
    )
    factors = separable_grid(grid.lmax, synthesis, analysis, project_inversion=False)
    if factors is not None:
        polar, azimuth = factors
        grid._training_polar = polar.to(synthesis.device).contiguous()
        grid._training_azimuth = azimuth.to(synthesis.device).contiguous()


def bind_training_grid(grid: Any) -> None:
    """Prepare verified separable quadrature for single-frame grid branches."""
    if (
        not 2 <= grid.lmax <= 6
        or grid.n_frames != 1
        or grid.channels % 32
        or grid.op_type != "branch"
        or grid._project_inversion
    ):
        return
    grid.register_buffer("_training_polar", None, persistent=False)
    grid.register_buffer("_training_azimuth", None, persistent=False)
    _refresh_training_grid(grid)
    grid.register_load_state_dict_post_hook(_refresh_training_grid)
