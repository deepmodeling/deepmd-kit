# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fixed DPA4C output transforms measured on isolated calibration frames."""

from collections.abc import (
    Iterable,
)

import numpy as np


def output_calibration(
    frames: Iterable[np.ndarray],
    spin: slice,
    type_table: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit scales for invariant features and centered neighborhood divisors.

    The invariant prefix ends at the end of the spin block, which can be
    empty. Geometry uses every sampled atom. Each spin coordinate uses only
    atoms on which it is active. The center embedding sets the target RMS
    and retains its original scale.
    """
    mass = slice(spin.stop, spin.stop + 2)
    width = mass.stop + type_table.shape[1]
    square_sum = np.zeros(spin.stop, dtype=np.float64)
    active = np.zeros(spin.stop - spin.start, dtype=np.int64)
    mass_mean = np.zeros(2, dtype=np.float64)
    mass_m2 = np.zeros(2, dtype=np.float64)
    count = 0
    for frame in frames:
        square_sum += np.square(frame[:, : spin.stop], dtype=np.float64).sum(axis=0)
        active += np.count_nonzero(frame[:, spin], axis=0)

        # Small variations in the two positive divisors can be far below
        # their absolute offsets. Merge centered sums of squares per frame.
        divisors = frame[:, mass].astype(np.float64, copy=False)
        n = len(divisors)
        center = divisors.mean(axis=0)
        delta = center - mass_mean
        mass_mean += delta * (n / (count + n))
        mass_m2 += np.square(divisors - center).sum(axis=0)
        mass_m2 += np.square(delta) * (count * n / (count + n))
        count += n
    if count == 0:
        return None

    observations = np.full(spin.stop, count, dtype=np.int64)
    observations[spin] = np.maximum(active, 1)
    rms = np.sqrt(square_sum / observations)
    invalid = ~np.isfinite(rms)
    invalid[: spin.start] |= rms[: spin.start] <= 0.0
    if invalid.any():
        raise ValueError(
            "DPA4C output calibration requires finite measured feature "
            "RMS values and strictly positive geometric RMS values, got "
            "invalid output indices "
            f"{np.array2string(np.flatnonzero(invalid), threshold=16)}"
        )
    target = float(np.sqrt(np.mean(np.square(type_table, dtype=np.float64))))
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError(
            f"DPA4C type embedding has a degenerate calibration RMS {target}"
        )
    mass_stddev = np.sqrt(mass_m2 / count)
    if np.any(mass_stddev <= eps):
        raise ValueError(
            "DPA4C neighborhood masses are constant over the calibration "
            f"sample, got standard deviations {mass_stddev.tolist()}"
        )

    # Geometric polynomials have different degrees and no common absolute
    # RMS threshold. Only weak or inactive spin features retain unit scale,
    # including those suppressed by a closed gate.
    mean = np.zeros(width, dtype=np.float64)
    stddev = np.ones(width, dtype=np.float64)
    stddev[: spin.start] = rms[: spin.start] / target
    stddev[spin] = np.where(rms[spin] > eps, rms[spin] / target, 1.0)
    mean[mass] = mass_mean
    stddev[mass] = mass_stddev / target
    return mean, stddev
