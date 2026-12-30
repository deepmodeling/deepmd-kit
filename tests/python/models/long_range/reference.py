# SPDX-License-Identifier: LGPL-3.0-or-later
"""Charge modules, cells and an independent NumPy reciprocal sum."""

import numpy as np

from deepmd.dpmodel.fitting.latent_charge import (
    LatentChargeFitting,
)
from deepmd.dpmodel.long_range import (
    COULOMB_CONSTANT,
    LatentChargeLongRange,
    LESKernel,
)

from ....cases.models.long_range import (
    KERNELS,
)


def _long_range(*, numb_fparam: int = 0, **options: object) -> LatentChargeLongRange:
    charge_net = LatentChargeFitting(
        "latent_charge", 2, 4, 2, neuron=[4], numb_fparam=numb_fparam, seed=1
    )
    return LatentChargeLongRange(charge_net, LESKernel(alpha=0.3), **options)


def _cells() -> np.ndarray:
    """Two cells of different sizes, the second the larger one."""
    return np.array(
        [
            [[8.0, 0.6, 0.0], [0.0, 7.5, 0.4], [0.0, 0.0, 9.0]],
            [[12.0, 0.5, 0.0], [0.2, 11.0, 0.3], [0.1, 0.4, 10.5]],
        ]
    )


def _kspace_reference(
    coord: np.ndarray,
    charge: np.ndarray,
    box: np.ndarray,
    kernel: str,
    tolerance: float = 1e-8,
    bounds: np.ndarray | None = None,
    *,
    alpha: float = KERNELS["les"]["alpha"],
) -> float:
    """Independent k-space evaluation of the periodic long-range energy, in eV.

    E = k_e [ 1/(2V) sum_{k != 0} K_hat(k) |rho(k)|^2 - K(0)/2 sum_i |q_i|^2 ],
    truncated where the weight of the slowest-decaying mode falls below
    ``tolerance`` or at the integer bounds of a fixed grid.
    """
    rec = 2.0 * np.pi * np.linalg.inv(box)  # columns g_d: k(n) = rec @ n
    if kernel == "les":
        k_max = 2.0 * alpha * np.sqrt(np.log(1.0 / tolerance))
    else:
        width = np.asarray(KERNELS["sog"]["width"])
        k_max = np.sqrt(2.0 * np.log(1.0 / tolerance)) / width.min()
    if bounds is None:
        bounds = np.ceil(k_max * np.linalg.norm(box, axis=1) / (2 * np.pi)).astype(int)
    grids = np.meshgrid(
        *[np.arange(-n, n + 1, dtype=float) for n in bounds], indexing="ij"
    )
    n_all = np.stack(grids, axis=-1).reshape(-1, 3)
    k = n_all @ rec.T
    k2 = np.sum(k * k, axis=-1)
    keep = (k2 > 0) & (k2 <= k_max * k_max)
    k, k2 = k[keep], k2[keep]
    phase = k @ coord.T  # (nk, N)
    rho = np.exp(1j * phase) @ charge  # (nk, C)
    s_sq = (np.abs(rho) ** 2).sum(axis=-1)
    if kernel == "les":
        k_hat = 4.0 * np.pi * np.exp(-k2 / (4.0 * alpha**2)) / k2
        k0 = 2.0 * alpha / np.sqrt(np.pi)
    else:
        amplitude = np.asarray(KERNELS["sog"]["amplitude"])
        k_hat = np.sum(
            amplitude[None, :]
            * (2.0 * np.pi) ** 1.5
            * width[None, :] ** 3
            * np.exp(-0.5 * k2[:, None] * width[None, :] ** 2),
            axis=-1,
        )
        k0 = amplitude.sum()
    volume = abs(np.linalg.det(box))
    return float(
        COULOMB_CONSTANT
        * ((k_hat * s_sq).sum() / (2 * volume) - 0.5 * k0 * (charge * charge).sum())
    )
