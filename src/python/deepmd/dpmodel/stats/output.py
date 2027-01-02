# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame reductions and per-type calibration of atomic outputs."""

from collections.abc import (
    Callable,
)

import numpy as np

from deepmd.dpmodel.definition.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)
from deepmd.dpmodel.stats.samples import (
    StatBatch,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)


def check_finite_observations(
    sample: dict, key: str, values: np.ndarray, valid: np.ndarray
) -> None:
    """Reject nonfinite frame or site labels selected for a calibration fit."""
    finite = np.isfinite(values)
    if finite.all():
        return
    invalid = valid & ~finite.reshape(*valid.shape, -1).all(axis=-1)
    rows = np.nonzero(invalid)[0]
    if rows.size:
        row = int(rows[0])
        location = (
            sample.describe_frame(row)
            if isinstance(sample, StatBatch)
            else f"sample frame {row}"
        )
        raise ValueError(f"Non-finite {key} in {location}.")


def output_scale(std: np.ndarray) -> np.ndarray:
    """Keep a trainable unit scale for constant or exactly fitted components."""
    if not np.all(np.isfinite(std)) or np.any(std < 0):
        raise ValueError("Output standard deviations must be finite and nonnegative.")
    return np.where(std == 0, np.ones_like(std), std)


def _sample_std(values: np.ndarray) -> np.ndarray:
    """An exactly constant column has zero deviation even if its mean rounds."""
    return np.where(np.ptp(values, axis=0) == 0, 0.0, values.std(axis=0))


def resolve_stat_exclusions(
    merged: Callable[[], list[dict]] | list[dict],
    excluded: list[int] | None,
) -> tuple[list[dict] | Callable[[], list[dict]], list[int] | None]:
    """Resolve the same type exclusions for cache lookup and fitting."""
    if excluded is not None:
        return merged, excluded
    sampled = merged() if callable(merged) else merged
    return sampled, sampled[0].get("atom_exclude_types") if sampled else None


def retained_type_mask(ntypes: int, excluded: list[int] | None) -> np.ndarray:
    """Return one flag per atom type, independent of exclusion order."""
    mask = np.ones(ntypes, dtype=bool)
    if excluded:
        mask[excluded] = False
    return mask


def _reduce_prediction(
    prediction: np.ndarray,
    mask: np.ndarray,
    intensive: bool,
    retained_counts: np.ndarray,
) -> np.ndarray:
    """Reduce atomic predictions, rejecting undefined intensive means."""
    reduced = np.sum(prediction, axis=1)
    if intensive:
        atom_count = np.sum(mask, axis=1)
        # Sampled fitting discards rows with no retained atoms.
        atom_count = np.where(retained_counts == 0, 1, atom_count)
        empty_frames = np.flatnonzero(atom_count == 0)
        if empty_frames.size:
            raise ValueError(
                "Cannot reduce intensive model predictions for frames with no "
                f"unmasked atoms: {empty_frames.tolist()}."
            )
        atom_count = atom_count.reshape(
            (atom_count.shape[0],) + (1,) * (reduced.ndim - 1)
        )
        reduced = reduced / atom_count
    return reduced


def _weighted_energy(
    sample: dict,
    retained: np.ndarray,
    prediction: dict[str, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply each signed coefficient to the type bias and the site prediction."""
    types = to_numpy_array(sample["atype"])
    valid = (types >= 0) & retained[types]
    if prediction is not None:
        valid &= prediction["mask"].reshape(types.shape) != 0
    rows, sites = np.nonzero(valid)
    weights = to_numpy_array(sample["atom_ener_coeff"]).reshape(types.shape)
    check_finite_observations(sample, "atom_ener_coeff", weights, valid)
    weights = weights[rows, sites].astype(np.float64, copy=False)
    design = np.zeros((len(types), len(retained)), dtype=np.float64)
    np.add.at(design, (rows, types[rows, sites]), weights)
    if prediction is None:
        return design, None
    values = prediction["energy"].reshape(types.shape)[rows, sites]
    return design, np.bincount(rows, weights=weights * values, minlength=len(types))


def sampled_frame_equations(
    sampled: list[dict],
    key: str,
    indices: list[int],
    retained: np.ndarray,
    predictions: list[dict[str, np.ndarray]] | None,
    *,
    weighted: bool = False,
    intensive: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align per-type bias coefficients, frame targets and physical site counts.

    A signed sum can vanish even on a populated frame. Only the number of
    retained sites determines frame eligibility and per-atom diagnostics.
    """
    designs, labels, sizes = [], [], []
    all_types = retained.all()
    for index in indices:
        sample = sampled[index]
        field = "real_natoms_vec" if "real_natoms_vec" in sample else "natoms"
        counts = to_numpy_array(sample[field])[:, 2:]
        if not all_types:
            counts = counts * retained
        size = counts.sum(axis=1)
        target = to_numpy_array(sample[key])
        check_finite_observations(sample, key, target, size > 0)
        prediction = None if predictions is None else predictions[index]
        design, reduced = counts, None
        if weighted:
            design, reduced = _weighted_energy(sample, retained, prediction)
        elif prediction is not None:
            reduced = _reduce_prediction(
                prediction[key], prediction["mask"], intensive, size
            )
        if reduced is not None:
            target = target - reduced.reshape(target.shape)
        designs.append(design)
        labels.append(target)
        sizes.append(size)
    design = np.concatenate(designs)
    values = np.concatenate(labels)
    atoms = np.concatenate(sizes)
    keep = atoms > 0
    if not keep.all():
        return design[keep], values[keep], atoms[keep]
    return design, values, atoms


def sampled_fit_rmse(
    design: np.ndarray,
    labels: np.ndarray,
    sizes: np.ndarray,
    bias: np.ndarray,
    intensive: bool,
) -> float:
    """Compute per-atom error on the populated frames in a fit."""
    fit = design @ bias.reshape(design.shape[1], -1)
    target = labels.reshape(len(design), -1)
    size = sizes[:, None]
    error = fit / size - target if intensive else (fit - target) / size
    return float(np.sqrt(np.mean(np.square(error))))


def compute_stats_from_redu(
    output_redu: np.ndarray,
    coefficients: np.ndarray,
    assigned_bias: np.ndarray | None = None,
    rcond: float | None = None,
    intensive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-type biases to frame labels by least squares.

    Parameters
    ----------
    output_redu
        Frame labels with shape (nframes, *output_shape).
    coefficients
        Atom counts or sums of signed coefficients per frame and type,
        with shape (nframes, ntypes).
    assigned_bias
        Fixed biases with shape (ntypes, *output_shape). A row of NaNs
        leaves the coefficient for that type free.
    rcond
        Relative cutoff for small singular values in the least-squares fit.
    intensive
        Use type fractions for a frame mean and counts for a frame sum.

    Returns
    -------
    np.ndarray
        Per-type biases with shape (ntypes, *output_shape).
    np.ndarray
        Standard deviation of the frame residuals with shape (*output_shape,).
    """
    matrix = np.asarray(coefficients)
    nframes, ntypes = matrix.shape
    labels = np.asarray(output_redu)
    output_shape = labels.shape[1:]
    labels = labels.reshape(nframes, -1)
    if intensive:
        matrix = matrix / matrix.sum(axis=1, keepdims=True)

    design, target = matrix, labels
    if assigned_bias is not None:
        # Subtract the fixed contributions before fitting the free coefficients.
        assigned = np.asarray(assigned_bias).reshape(ntypes, labels.shape[1])
        fixed = ~np.isnan(assigned).any(axis=1)
        fixed_bias = assigned[fixed]
        labels = labels - matrix[:, fixed] @ fixed_bias
        matrix = matrix.copy()
        matrix[:, fixed] = 0

    bias, _, rank, _ = np.linalg.lstsq(matrix, labels, rcond=rcond)
    if assigned_bias is not None:
        bias[fixed] = fixed_bias
    residual = target - design @ bias
    # The least-squares solve couples all frames. Bound roundoff for each
    # output over the complete system, including cancellation between terms
    # of opposite signs. The rank counts independent fitted contributions.
    magnitude = np.linalg.norm(target, axis=0) + np.linalg.norm(
        np.abs(design) @ np.abs(bias), axis=0
    )
    tolerance = 8 * max(1, rank) * np.finfo(bias.dtype).eps * magnitude
    exact = np.linalg.norm(residual, axis=0) <= tolerance
    scale = np.where(exact, 0.0, residual.std(axis=0)).reshape(output_shape)
    return bias.reshape(ntypes, *output_shape), scale


def compute_stats_from_atomic(
    output: np.ndarray,
    atype: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-type means and standard deviations from atomic labels.

    Parameters
    ----------
    output
        Atomic observations with shape (nframes, nloc, ndim).
    atype
        Atom types with shape (nframes, nloc). Negative types denote padding.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Means and standard deviations with shape (ntypes, ndim), indexed
        through the largest observed type. Missing types have NaN rows.
    """
    output = np.asarray(output)
    atype = np.asarray(atype)
    assert output.ndim == 3
    assert output.shape[:2] == atype.shape

    shape = (atype.max() + 1, output.shape[-1])
    bias = np.full(shape, np.nan, dtype=GLOBAL_NP_FLOAT_PRECISION)
    std = np.full_like(bias, np.nan)
    for type_i in range(shape[0]):
        values = output[atype == type_i]
        if values.size:
            bias[type_i] = values.mean(axis=0)
            std[type_i] = _sample_std(values)
    return bias, std


def broadcast_output_scale(scale: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Give each type a writable scale row for subsequent atomic observations."""
    return np.broadcast_to(scale, bias.shape).copy()


def compute_stats_do_not_distinguish_types(
    output_redu: np.ndarray,
    natoms: np.ndarray,
    intensive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a common offset and scale for all atom types.

    Parameters
    ----------
    output_redu
        Frame labels with shape (nframes, *output_shape).
    natoms
        Atom counts per frame and type, with shape (nframes, ntypes).
    intensive
        Use frame means directly. Divide extensive labels by the total
        number of atoms in each frame before averaging over frames.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Means and standard deviations with shape (ntypes, *output_shape).
        All types receive the same statistics.
    """
    counts = np.asarray(natoms)
    nframes, ntypes = counts.shape
    labels = np.asarray(output_redu)
    output_shape = labels.shape[1:]
    values = labels.reshape(nframes, -1)
    if not intensive:
        values = values / counts.sum(axis=1, keepdims=True)
    mean = values.mean(axis=0).reshape(output_shape)
    bias = np.repeat(mean[None], ntypes, axis=0)
    scale = _sample_std(values).reshape(output_shape)
    return bias, broadcast_output_scale(scale, bias)
