# SPDX-License-Identifier: LGPL-3.0-or-later
"""Independent reciprocal sums and periodic water references."""

import numpy as np

# Coulomb energy at 1 Å for two elementary charges, in eV.
COULOMB_CONSTANT = 14.3996454784255


def _kspace_reference(
    coord: np.ndarray,
    charge: np.ndarray,
    box: np.ndarray,
    parameters: dict,
    tolerance: float = 1e-8,
    bounds: np.ndarray | None = None,
) -> np.ndarray:
    """Independent k-space evaluation of the periodic energy per atom, in eV.

    Each channel contributes half the charge times its self-corrected potential,
    truncated where the weight of the slowest-decaying mode falls below
    ``tolerance`` or at the integer bounds of a fixed grid.
    """
    kernel = parameters["type"]
    rec = 2.0 * np.pi * np.linalg.inv(box)  # columns g_d: k(n) = rec @ n
    if kernel == "les":
        alpha = parameters["alpha"]
        k_max = 2.0 * alpha * np.sqrt(np.log(1.0 / tolerance))
    else:
        width = np.asarray(parameters["width"])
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
    phase = np.exp(1j * (k @ coord.T))  # (nk, N)
    rho = phase @ charge  # (nk, C)
    if kernel == "les":
        k_hat = 4.0 * np.pi * np.exp(-k2 / (4.0 * alpha**2)) / k2
        k0 = 2.0 * alpha / np.sqrt(np.pi)
    else:
        amplitude = np.asarray(parameters["amplitude"])
        k_hat = np.sum(
            amplitude[None, :]
            * (2.0 * np.pi) ** 1.5
            * width[None, :] ** 3
            * np.exp(-0.5 * k2[:, None] * width[None, :] ** 2),
            axis=-1,
        )
        k0 = amplitude.sum()
    volume = abs(np.linalg.det(box))
    potential = (phase.conj().T @ (k_hat[:, None] * rho)).real / volume
    return 0.5 * COULOMB_CONSTANT * np.sum(charge * (potential - k0 * charge), axis=1)


def water_response() -> tuple[float, np.ndarray, np.ndarray]:
    """Convert the 5 x 5 x 5 Ewald reference to the LES convention."""
    scale = COULOMB_CONSTANT / 14.39964535475697
    # With alpha = 2 Å⁻¹ and sum(q²) = 12 e², only the energy needs
    # the position- and strain-independent LES self correction.
    energy = 4.721580834039223 * scale - 24 * COULOMB_CONSTANT / np.sqrt(np.pi)
    expected_force = np.array(
        [
            [-5.493702571587445, 5.665981700630842, 0.3805942602830131],
            [2.521096279191594, -2.6383552457553545, -0.48998411247787405],
            [2.7390037416771147, -3.2890571945143514, 0.3805762025845032],
            [6.756183284357835, -1.370728768111192, 2.7733203842981604],
            [-3.3297964389679557, 1.040496723812084, -1.8035649784287722],
            [-3.1927842946711418, 0.5916627839379712, -1.2409417562590299],
        ]
    )
    expected_virial = np.array(
        [
            [0.650880811574189, 1.9076542856278367, -0.9801007702695539],
            [1.9076542856278367, 1.3101841366497322, 0.19794445391572657],
            [-0.9801007702695539, 0.19794445391572657, 1.9232614011636004],
        ]
    )
    return energy, expected_force * scale, expected_virial * scale
