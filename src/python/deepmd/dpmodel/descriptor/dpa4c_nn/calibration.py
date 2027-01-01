# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fixed DPA4C output transforms measured on isolated calibration frames."""

from collections.abc import (
    Callable,
    Iterable,
    Iterator,
)

import ml_dtypes
import numpy as np


def precision_eps(dtype: np.dtype) -> float:
    """Return the machine epsilon of a floating-point NumPy or bfloat16 dtype."""
    resolved = np.dtype(dtype)
    if resolved == ml_dtypes.bfloat16:
        return float(ml_dtypes.finfo(resolved).eps)
    return float(np.finfo(resolved).eps)


def _min_normal_scale(dtype: np.dtype) -> float:
    """Return the smallest positive normal value of a floating-point dtype.

    For IEEE floating-point formats and bfloat16, clamping positive calibration
    scales below to ``tiny`` avoids subnormal precision loss and keeps
    ``probe_scale / stddev`` finite in half-precision backward passes
    (``1 / tiny < max / 3``).
    """
    resolved = np.dtype(dtype)
    if resolved == ml_dtypes.bfloat16:
        return float(ml_dtypes.finfo(resolved).tiny)
    return float(np.finfo(resolved).tiny)


def _resolve_scales(
    measured: np.ndarray,
    degenerate: np.ndarray,
    fallback: np.ndarray,
    *,
    storage_dtype: np.dtype | None,
) -> np.ndarray:
    """Select active or fallback scales and enforce only the normal lower bound.

    Active overflow above ``storage_dtype`` is preserved so storage validation
    rejects invalid scales instead of masking them.
    """
    active = (~degenerate) & (measured > 0.0)
    chosen = np.where(active, measured, np.where(fallback > 0.0, fallback, 1.0))
    if storage_dtype is not None:
        chosen = np.maximum(chosen, _min_normal_scale(storage_dtype))
    return chosen


def sampled_rows(atype: np.ndarray) -> Iterator[tuple[slice, slice | np.ndarray]]:
    """Select real atoms in up to 64 evenly spaced nonempty frames per system."""
    real = atype >= 0
    frames = np.flatnonzero(real.any(axis=1))
    indices = np.linspace(0, frames.size - 1, num=min(frames.size, 64), dtype=np.int64)
    for index in frames[indices]:
        keep = slice(None) if real[index].all() else real[index]
        yield slice(index, index + 1), keep


def spin_moments(
    ntypes: int, frames: Iterable[tuple[np.ndarray, np.ndarray, float]]
) -> np.ndarray:
    """Pool weighted counts and squared magnetic moments by element."""
    moments = np.zeros((ntypes + 1, 2), dtype=np.float64)
    count, square_sum = moments.T
    for atype, spin, weight in frames:
        magnitude = np.sum(np.square(spin, dtype=np.float64), axis=-1)
        np.add.at(square_sum, atype, weight * magnitude)
        np.add.at(count, atype, weight)
    return moments


def output_calibration(
    frames: Iterable[np.ndarray],
    spin: slice,
    type_table: np.ndarray,
    eps: float,
    *,
    geometric_bounds: Callable[[], tuple[np.ndarray, np.ndarray]] | None = None,
    mass_rel_tol: float = 0.0,
    storage_dtype: np.dtype | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit scales for invariant features and centered neighborhood divisors.

    The invariant prefix ends at the end of the spin block, which can be
    empty. Geometry uses every sampled atom. Each spin coordinate uses only
    atoms on which it is active. The center embedding sets the target RMS
    and retains its original scale.

    Symmetry-cancelled geometric coordinates (such as odd or cubic-forbidden
    moments in high-symmetry crystals) and constant neighborhood divisors fall
    back to their incoherent physical scales (or unit scale when no neighbors
    are present) instead of dividing by floating-point cancellation noise.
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
    if invalid.any():
        raise ValueError(
            "DPA4C output calibration requires finite measured feature "
            "RMS values, got invalid output indices "
            f"{np.array2string(np.flatnonzero(invalid), threshold=16)}"
        )
    target = float(np.sqrt(np.mean(np.square(type_table, dtype=np.float64))))
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError(
            f"DPA4C type embedding has a degenerate calibration RMS {target}"
        )
    mass_stddev = np.sqrt(mass_m2 / count)
    if not (np.isfinite(mass_mean).all() and np.isfinite(mass_stddev).all()):
        raise ValueError(
            "DPA4C neighborhood masses produced non-finite calibration "
            f"statistics: mean={mass_mean.tolist()}, stddev={mass_stddev.tolist()}"
        )

    if geometric_bounds is None:
        geo_floor = np.full(spin.start, eps, dtype=np.float64)
        geo_fallback = np.full(spin.start, target, dtype=np.float64)
    else:
        geo_floor, geo_fallback = geometric_bounds()
        geo_floor = np.asarray(geo_floor, dtype=np.float64)
        geo_fallback = np.asarray(geo_fallback, dtype=np.float64)

    geo_rms = rms[: spin.start]
    mass_floor = np.maximum(eps, float(mass_rel_tol) * np.abs(mass_mean))

    # Symmetry-cancelled moments leave floating-point cancellation residuals
    # below the per-coordinate floor; replace those scales with the physical
    # incoherent scale (or unit scale for empty neighborhoods). Weak or
    # inactive spin features retain unit scale.
    mean = np.zeros(width, dtype=np.float64)
    stddev = np.ones(width, dtype=np.float64)
    stddev[: spin.start] = _resolve_scales(
        geo_rms / target,
        geo_rms <= geo_floor,
        geo_fallback / target,
        storage_dtype=storage_dtype,
    )
    stddev[spin] = _resolve_scales(
        rms[spin] / target,
        rms[spin] <= eps,
        np.ones(spin.stop - spin.start, dtype=np.float64),
        storage_dtype=storage_dtype,
    )
    mean[mass] = mass_mean
    stddev[mass] = _resolve_scales(
        mass_stddev / target,
        mass_stddev <= mass_floor,
        mass_mean / target,
        storage_dtype=storage_dtype,
    )
    return mean, stddev
