# SPDX-License-Identifier: LGPL-3.0-or-later
"""Output statistics."""

from collections.abc import (
    Callable,
    Sequence,
)

import numpy as np

from deepmd.dpmodel.precision import (
    GLOBAL_NP_FLOAT_PRECISION,
)


def resolve_stat_exclusions(
    merged: Callable[[], list[dict]] | list[dict],
    excluded: list[int] | None,
) -> tuple[list[dict] | Callable[[], list[dict]], list[int] | None]:
    """Resolve the same type exclusions for cache lookup and fitting."""
    if excluded is not None:
        return merged, excluded
    sampled = merged() if callable(merged) else merged
    return sampled, sampled[0].get("atom_exclude_types") if sampled else None


def output_stat_mask(
    retained: np.ndarray | None,
    samples: list[dict],
    ntypes: int,
) -> np.ndarray | None:
    """Use sample exclusions only when the caller supplied no mask."""
    if retained is not None:
        return None if retained.all() else retained
    excluded = samples[0].get("atom_exclude_types") if samples else None
    return retained_type_mask(ntypes, excluded) if excluded else None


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


def _sample_counts(system: dict, to_numpy: Callable) -> np.ndarray:
    """Return per-type counts for one source, excluding padded slots."""
    field = "real_natoms_vec" if "real_natoms_vec" in system else "natoms"
    return to_numpy(system[field])[:, 2:]


def sampled_redu_stats(
    sampled: list[dict],
    keys: Sequence[str],
    indices: dict,
    to_numpy: Callable,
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
        atoms = np.concatenate([_sample_counts(sampled[i], to_numpy) for i in systems])
        values = np.concatenate([to_numpy(sampled[i][key]) for i in systems])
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
    """Compute the output statistics.

    Given the reduced output value and the number of atoms for each atom,
    compute the least-squares solution as the atomic output bias and std.

    Parameters
    ----------
    output_redu
        The reduced output value, shape is [nframes, *(odim0, odim1, ...)].
    natoms
        The number of atoms for each atom, shape is [nframes, ntypes].
    assigned_bias
        The assigned output bias, shape is [ntypes, *(odim0, odim1, ...)].
        Set to a tensor of shape (odim0, odim1, ...) filled with nan if the bias
        of the type is not assigned.
    rcond
        Cut-off ratio for small singular values of a.
    intensive
        Whether the output is intensive or extensive.

    Returns
    -------
    np.ndarray
        The computed output bias, shape is [ntypes, *(odim0, odim1, ...)].
    np.ndarray
        The computed output std, shape is [*(odim0, odim1, ...)].
    """
    natoms = np.array(natoms)
    nf, _ = natoms.shape
    output_redu = np.array(output_redu)
    var_shape = list(output_redu.shape[1:])
    output_redu = output_redu.reshape(nf, -1)
    if intensive:
        natoms = natoms / np.sum(natoms, axis=1, keepdims=True)
    # check shape
    assert output_redu.ndim == 2
    assert natoms.ndim == 2
    assert output_redu.shape[0] == natoms.shape[0]  # nframes
    if assigned_bias is not None:
        assigned_bias = np.array(assigned_bias).reshape(
            natoms.shape[1], output_redu.shape[1]
        )
    # compute output bias
    if assigned_bias is not None:
        # Atomic energies stats are incorrect if atomic energies are assigned.
        # In this situation, we directly use these assigned energies instead of computing stats.
        # This will make the loss decrease quickly
        assigned_bias_atom_mask = ~np.isnan(assigned_bias).any(axis=1)
        # assigned_bias_masked: nmask, ndim
        assigned_bias_masked = assigned_bias[assigned_bias_atom_mask]
        # assigned_bias_natoms: nframes, nmask
        assigned_bias_natoms = natoms[:, assigned_bias_atom_mask]
        # output_redu: nframes, ndim
        output_redu -= np.einsum(
            "ij,jk->ik", assigned_bias_natoms, assigned_bias_masked
        )
        # remove assigned atom
        natoms[:, assigned_bias_atom_mask] = 0

    # computed_output_bias: ntypes, ndim
    computed_output_bias, _, _, _ = np.linalg.lstsq(natoms, output_redu, rcond=rcond)
    if assigned_bias is not None:
        # add back assigned atom; this might not be required
        computed_output_bias[assigned_bias_atom_mask] = assigned_bias_masked
    # rest_redu: nframes, ndim
    rest_redu = output_redu - np.einsum("ij,jk->ik", natoms, computed_output_bias)
    output_std = rest_redu.std(axis=0)
    computed_output_bias = computed_output_bias.reshape([natoms.shape[1]] + var_shape)  # noqa: RUF005
    output_std = output_std.reshape(var_shape)
    return computed_output_bias, output_std


def compute_stats_from_atomic(
    output: np.ndarray,
    atype: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the output statistics.

    Given the output value and the type of atoms,
    compute the atomic output bias and std.

    Parameters
    ----------
    output
        The output value, shape is [nframes, nloc, ndim].
    atype
        The type of atoms, shape is [nframes, nloc].

    Returns
    -------
    np.ndarray
        The computed output bias, shape is [ntypes, ndim].
    np.ndarray
        The computed output std, shape is [ntypes, ndim].
    """
    output = np.array(output)
    atype = np.array(atype)
    # check shape
    assert output.ndim == 3
    assert atype.ndim == 2
    assert output.shape[:2] == atype.shape

    # compute output bias
    nframes, nloc, ndim = output.shape
    ntypes = atype.max() + 1
    output_bias = np.zeros((ntypes, ndim), dtype=GLOBAL_NP_FLOAT_PRECISION)
    output_std = np.zeros((ntypes, ndim), dtype=GLOBAL_NP_FLOAT_PRECISION)
    for type_i in range(ntypes):
        mask = atype == type_i
        output_bias[type_i] = (
            output[mask].mean(axis=0) if output[mask].size > 0 else np.nan
        )
        output_std[type_i] = (
            output[mask].std(axis=0) if output[mask].size > 0 else np.nan
        )
    return output_bias, output_std


def compute_stats_do_not_distinguish_types(
    output_redu: np.ndarray,
    natoms: np.ndarray,
    intensive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute element-independent statistics for property fitting.

    Computes mean and standard deviation of the output, treating all elements equally.
    For extensive properties, the output is normalized by the total number of atoms
    before computing statistics. The statistics do not resolve atom types, so a
    per-type preset bias cannot be assigned here.

    Parameters
    ----------
    output_redu
        The reduced output value, shape is [nframes, *(odim0, odim1, ...)].
    natoms
        The number of atoms for each atom, shape is [nframes, ntypes].
        Used for normalization of extensive properties and generating uniform bias.
    intensive
        Whether the output is intensive or extensive.
        If False, the output will be normalized by the total number of atoms before computing statistics.

    Returns
    -------
    np.ndarray
        The computed output mean(fake bias), shape is [ntypes, *(odim0, odim1, ...)].
        The same bias is used for all atom types.
    np.ndarray
        The computed output standard deviation, shape is [ntypes, *(odim0, odim1, ...)].
        The same standard deviation is used for all atom types.
    """
    natoms = np.array(natoms)  # [nf, ntypes]
    nf, ntypes = natoms.shape
    output_redu = np.array(output_redu)
    var_shape = list(output_redu.shape[1:])
    output_redu = output_redu.reshape(nf, -1)
    if not intensive:
        total_atoms = natoms.sum(axis=1)
        output_redu = output_redu / total_atoms[:, np.newaxis]
    # check shape
    assert output_redu.ndim == 2
    assert natoms.ndim == 2
    assert output_redu.shape[0] == natoms.shape[0]  # [nf,1]

    computed_output_bias = np.repeat(
        np.mean(output_redu, axis=0)[np.newaxis, :], ntypes, axis=0
    )
    output_std = np.std(output_redu, axis=0)

    computed_output_bias = computed_output_bias.reshape([natoms.shape[1]] + var_shape)  # noqa: RUF005
    output_std = output_std.reshape(var_shape)
    output_std = np.tile(output_std, (computed_output_bias.shape[0], 1))

    return computed_output_bias, output_std


def reduce_model_predictions(
    predictions: dict[str, list[np.ndarray]],
    masks: list[np.ndarray],
    indices: dict[str, list[int]],
    sampled: list[dict],
    retained: np.ndarray,
    intensive: bool,
    to_numpy: Callable,
) -> dict[str, list[np.ndarray]]:
    """Reduce labeled systems with the same retained counts for every output."""
    counts = {}
    if intensive and not retained.all():
        for idx, system in enumerate(sampled):
            counts[idx] = _sample_counts(system, to_numpy) @ retained
    return {
        key: [
            reduce_model_prediction(values[idx], masks[idx], intensive, counts.get(idx))
            for idx in indices[key]
        ]
        for key, values in predictions.items()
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
