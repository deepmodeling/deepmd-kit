# SPDX-License-Identifier: LGPL-3.0-or-later
"""Frame reductions and per-type calibration of atomic outputs."""

from collections.abc import (
    Callable,
    Sequence,
)

import numpy as np

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)


def output_scale(std: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Keep a trainable unit scale for constant or exactly fitted components.

    A least-squares fit can leave a few rounding units of residual even
    for an exactly representable target. Only the calibrated model needs
    a positive multiplier. The measured deviations remain in the cache.
    """
    if not np.all(np.isfinite(std)) or np.any(std < 0):
        raise ValueError("Output standard deviations must be finite and nonnegative.")
    # A frame residual has one scale per component, including the rows
    # of elements absent from the fit. Atomic scales refer to their own row.
    offsets = np.abs(bias)
    shared = np.all(std == std[:1], axis=0)
    reference = np.where(shared, offsets.max(axis=0, initial=0), offsets)
    tolerance = 8 * np.spacing(reference)
    return np.where(std <= tolerance, np.ones_like(std), std)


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


def retained_stat_frames(
    natoms: np.ndarray, type_mask: np.ndarray | None
) -> tuple[np.ndarray, slice | np.ndarray]:
    """Return retained atom counts and the corresponding nonempty label rows."""
    counts = natoms if type_mask is None else natoms * type_mask
    keep = counts.sum(axis=1) > 0
    if keep.all():
        return counts, slice(None)
    return counts[keep], keep


def _sample_counts(system: dict) -> np.ndarray:
    """Return per-type counts for one source, excluding padded slots."""
    field = "real_natoms_vec" if "real_natoms_vec" in system else "natoms"
    return to_numpy_array(system[field])[:, 2:]


def sampled_redu_stats(
    sampled: list[dict],
    keys: Sequence[str],
    indices: dict[str, list[int]],
    intensive: bool,
    type_mask: np.ndarray | None,
    predictions: dict[str, np.ndarray] | None,
    *,
    distinguish_types: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Align sampled counts and residual labels after atom exclusions."""
    counts, labels = {}, {}
    for key in keys:
        systems = indices.get(key, [])
        if not systems:
            continue
        atoms = np.concatenate([_sample_counts(sampled[i]) for i in systems])
        values = np.concatenate([to_numpy_array(sampled[i][key]) for i in systems])
        if predictions is not None:
            values = values - predictions[key].reshape(values.shape)
        if intensive or not distinguish_types:
            atoms, rows = retained_stat_frames(atoms, type_mask)
            values = values[rows]
        elif type_mask is not None:
            atoms *= type_mask
        counts[key], labels[key] = atoms, values
    return counts, labels


def sampled_fit_rmse(
    counts: np.ndarray, labels: np.ndarray, bias: np.ndarray, intensive: bool
) -> float | None:
    """Compute per-atom error on frames with retained atoms."""
    atoms = counts.sum(axis=1, keepdims=True)
    keep = atoms[:, 0] > 0
    if not keep.any():
        return None
    fit = counts[keep] @ bias.reshape(counts.shape[1], -1)
    target = labels.reshape(len(counts), -1)[keep]
    error = fit / atoms[keep] - target if intensive else (fit - target) / atoms[keep]
    return float(np.sqrt(np.mean(np.square(error))))


def compute_stats_from_redu(
    output_redu: np.ndarray,
    natoms: np.ndarray,
    assigned_bias: np.ndarray | None = None,
    rcond: float | None = None,
    intensive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-type biases to frame labels by least squares.

    Parameters
    ----------
    output_redu
        Frame labels with shape (nframes, *output_shape).
    natoms
        Atom counts per frame and type, with shape (nframes, ntypes).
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
    counts = np.array(natoms)
    nframes, ntypes = counts.shape
    labels = np.array(output_redu)
    output_shape = labels.shape[1:]
    labels = labels.reshape(nframes, -1)
    if intensive:
        counts = counts / counts.sum(axis=1, keepdims=True)

    if assigned_bias is not None:
        # Subtract the fixed contributions before fitting the free coefficients.
        assigned = np.asarray(assigned_bias).reshape(ntypes, labels.shape[1])
        fixed = ~np.isnan(assigned).any(axis=1)
        fixed_bias = assigned[fixed]
        labels -= np.einsum("ij,jk->ik", counts[:, fixed], fixed_bias)
        counts[:, fixed] = 0

    bias, _, _, _ = np.linalg.lstsq(counts, labels, rcond=rcond)
    residual = labels - np.einsum("ij,jk->ik", counts, bias)
    if assigned_bias is not None:
        bias[fixed] = fixed_bias
    scale = residual.std(axis=0).reshape(output_shape)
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
            std[type_i] = values.std(axis=0)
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
    scale = values.std(axis=0).reshape(output_shape)
    return bias, broadcast_output_scale(scale, bias)


def reduce_model_predictions(
    predictions: dict[str, list[np.ndarray]],
    masks: list[np.ndarray],
    indices: dict[str, list[int]],
    sampled: list[dict],
    retained: np.ndarray,
    intensive: bool,
) -> dict[str, np.ndarray]:
    """Reduce labeled systems with the same retained counts for every output."""
    counts = {}
    if intensive and not retained.all():
        # A row with only atomic labels needs no frame counts.
        systems = {idx for rows in indices.values() for idx in rows}
        counts = {idx: _sample_counts(sampled[idx]) @ retained for idx in systems}
    return {
        key: np.concatenate(
            [
                reduce_model_prediction(
                    predictions[key][idx], masks[idx], intensive, counts.get(idx)
                )
                for idx in rows
            ]
        )
        for key, rows in indices.items()
    }


def reduce_model_prediction(
    prediction: np.ndarray,
    mask: np.ndarray,
    intensive: bool,
    retained_counts: np.ndarray | None = None,
) -> np.ndarray:
    """Reduce atomic predictions, rejecting undefined intensive means."""
    reduced = np.sum(prediction, axis=1)
    if intensive:
        atom_count = np.sum(mask, axis=1)
        if retained_counts is not None:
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
