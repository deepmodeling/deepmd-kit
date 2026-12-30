# SPDX-License-Identifier: LGPL-3.0-or-later
"""Output statistics computation for dpmodel backend."""

import logging
from collections import (
    defaultdict,
)
from collections.abc import (
    Callable,
    Iterable,
)

import numpy as np

from deepmd.config.output_bias import (
    make_preset_out_bias,
    override_assigned_bias,
)
from deepmd.data.stat_file import (
    load_output_stats,
    load_required_items,
    output_stat_mask,
    resolve_stat_exclusions,
    retained_type_mask,
    save_output_stats,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.stats.output import (
    compute_stats_do_not_distinguish_types,
    compute_stats_from_atomic,
    compute_stats_from_redu,
    reduce_model_predictions,
    sampled_fit_rmse,
    sampled_redu_stats,
)
from deepmd.utils.path import (
    DPPath,
)

log = logging.getLogger(__name__)


def collect_observed_types(sampled: list[dict], type_map: list[str]) -> list[str]:
    """Collect observed element types from sampled training data.

    Parameters
    ----------
    sampled : list[dict]
        Systems with ``atype`` of shape (nframes, nsites). When query points
        follow the physical atoms, ``n_sources`` gives the atom column count.
    type_map : list[str]
        Mapping from type index to element symbol.

    Returns
    -------
    list[str]
        Sorted list of observed element symbols. Negative virtual atom types
        and indices outside ``type_map`` are ignored.
    """
    from deepmd.dpmodel.elements.configuration import (
        sort_element_type,
    )

    observed_indices: set[int] = set()
    for system in sampled:
        atype = system["atype"]
        if (n_sources := system.get("n_sources")) is not None:
            atype = atype[..., :n_sources]
        observed_indices.update(np.unique(to_numpy_array(atype)).tolist())
    observed_types = [
        type_map[i] for i in sorted(observed_indices) if 0 <= i < len(type_map)
    ]
    return sort_element_type(observed_types)


def observed_types_from_counts(
    natoms_total: np.ndarray, type_map: list[str]
) -> list[str]:
    """Collect observed element types from per-type atom counts.

    Parameters
    ----------
    natoms_total : np.ndarray
        Total occurrences of each type, shape ``[ntypes]``.
    type_map : list[str]
        Mapping from type index to element symbol.

    Returns
    -------
    list[str]
        Sorted list of observed element symbols.
    """
    from deepmd.dpmodel.elements.configuration import (
        sort_element_type,
    )

    return sort_element_type(
        [type_map[i] for i in np.flatnonzero(np.asarray(natoms_total) > 0)]
    )


def _restore_observed_type_from_file(
    stat_file_path: DPPath | None,
) -> list[str] | None:
    """Try to load observed_type from stat file."""
    items = load_required_items(stat_file_path, ["observed_type"])
    if items is None:
        return None
    arr = items["observed_type"]
    # HDF5 string datasets may return bytes instead of str.
    return [x.decode() if isinstance(x, bytes) else x for x in arr.tolist()]


def _save_observed_type_to_file(
    stat_file_path: DPPath | None, observed_type: list[str]
) -> None:
    """Save observed_type to stat file."""
    if stat_file_path is None:
        return
    stat_file_path.mkdir(exist_ok=True, parents=True)
    fp = stat_file_path / "observed_type"
    # Use bytes dtype for h5py compatibility (h5py cannot store Unicode strings)
    fp.save_numpy(np.array(observed_type, dtype="S"))


def _post_process_stat(
    out_bias: dict,
    out_std: dict,
) -> tuple[dict, dict]:
    """Post process the statistics.

    For global statistics, we do not have the std for each type of atoms,
    thus broadcast the global std to all the types.
    If the shape of out_std is already the same as out_bias,
    we do not need to do anything.
    """
    new_std = {}
    for kk, vv in out_bias.items():
        if vv.shape == out_std[kk].shape:
            new_std[kk] = out_std[kk]
        else:
            ntypes = vv.shape[0]
            reps = [ntypes] + [1] * (vv.ndim - 1)
            new_std[kk] = np.tile(out_std[kk], reps)
    return out_bias, new_std


def _fill_stat_with_global(
    atomic_stat: np.ndarray | None,
    global_stat: np.ndarray,
) -> np.ndarray | None:
    """This function is used to fill atomic stat with global stat.

    Parameters
    ----------
    atomic_stat : Union[np.ndarray, None]
        The atomic stat.
    global_stat : np.ndarray
        The global stat.
    if the atomic stat is None, use global stat.
    if the atomic stat is not None, but has nan values (missing atypes), fill with global stat.
    """
    if atomic_stat is None:
        return global_stat
    else:
        atomic_stat = atomic_stat.reshape(*global_stat.shape)
        return np.nan_to_num(
            np.where(
                np.isnan(atomic_stat) & ~np.isnan(global_stat), global_stat, atomic_stat
            )
        )


def _compute_model_predict(
    sampled: list[dict],
    keys: list[str],
    model_forward: Callable,
) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray]]:
    """Collect atomic predictions and their model masks."""
    model_mask = []
    model_predict = {kk: [] for kk in keys}
    for system in sampled:
        # Convert inputs to numpy to avoid gradient issues
        coord = to_numpy_array(system["coord"])
        atype = to_numpy_array(system["atype"])
        box = to_numpy_array(system.get("box"))
        fparam = to_numpy_array(system.get("fparam", None))
        aparam = to_numpy_array(system.get("aparam", None))
        charge_spin = to_numpy_array(system.get("charge_spin", None))
        # A moment conditions the descriptor or displaces a virtual site.
        # In both cases it belongs to the physical atom carrying the label.
        spin = to_numpy_array(system.get("spin", None))

        sample_predict = model_forward(
            coord,
            atype,
            box,
            fparam=fparam,
            aparam=aparam,
            charge_spin=charge_spin,
            spin=spin,
        )
        model_mask.append(to_numpy_array(sample_predict.get("mask", atype >= 0)))
        for kk in keys:
            model_predict[kk].append(
                sample_predict[kk]  # already numpy from model_forward
            )
    return model_predict, model_mask


def _output_samples(
    samples: list[dict], keys: list[str]
) -> tuple[list[dict], dict[str, list[int]], dict[str, list[int]]]:
    """Index labeled rows once, preserving the sample of every covered output."""
    from deepmd.dpmodel.stats.samples import (
        StatSample,
    )

    rows = []
    atomic = defaultdict(list)
    reduced = defaultdict(list)

    def add(row: dict, fields: Iterable[str]) -> None:
        index = len(rows)
        labeled = False
        for key in fields:
            if row.get("find_atom_" + key):
                atomic[key].append(index)
                labeled = True
            if row.get("find_" + key):
                reduced[key].append(index)
                labeled = True
        if labeled:
            rows.append(row)

    for row in samples:
        add(row, keys)
    missing = frozenset(keys).difference(atomic, reduced)
    if missing and isinstance(samples, StatSample):
        for row, fields in samples.supplement(missing):
            add(row, fields)
    for key in keys:
        if key not in atomic and key not in reduced:
            raise RuntimeError(
                f"No available labels for output {key!r} in the statistics sample"
            )
    return rows, atomic, reduced


def compute_output_stats(
    merged: Callable[[], list[dict]] | list[dict],
    ntypes: int,
    keys: str | list[str],
    stat_file_path: DPPath | None = None,
    rcond: float | None = None,
    preset_bias: dict[str, list[np.ndarray | None]] | None = None,
    model_forward: Callable | None = None,
    stats_distinguish_types: bool = True,
    intensive: bool = False,
    atom_exclude_types: list[int] | None = None,
) -> tuple[dict, dict]:
    """
    Compute the output statistics (e.g. energy bias) for the fitting net from packed data.

    Parameters
    ----------
    merged : Union[Callable[[], list[dict]], list[dict]]
        - list[dict]: A list of data samples from various data systems.
            Each element, `merged[i]`, is a data dictionary containing `keys`: `np.ndarray`
            originating from the `i`-th data system.
        - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
            only when needed. Since the sampling process can be slow and memory-intensive,
            the lazy function helps by only sampling once.
    ntypes : int
        The number of atom types.
    keys : Union[str, list[str]]
        The keys of the output properties to compute statistics for.
    stat_file_path : DPPath, optional
        The path to the stat file.
    rcond : float, optional
        The condition number for the regression of atomic energy.
    preset_bias : dict[str, list[Optional[np.ndarray]]], optional
        Assigned values of the returned bias, given by key:value pairs.
        The value is a list with one element per type: None leaves the type to the
        statistics, an np.ndarray of output shape assigns the type.
        For example: [None, [2.]] means type 0 is not set, type 1 is set to [2.]
        The values live in the frame of the returned bias: absolute biases without
        `model_forward`, shifts of the model's stored bias with `model_forward`.
        The `set_davg_zero` key in the descriptor should be set.
    model_forward : Callable, optional
        The wrapped forward function of atomic model.
        If not None, the model will be utilized to generate the original energy prediction,
        which will be subtracted from the energy label of the data.
        The difference will then be used to calculate the delta complement energy bias for each type.
    stats_distinguish_types : bool, optional
        Whether to distinguish different element types in the statistics.
    intensive : bool, optional
        Whether the fitting target is intensive.
    atom_exclude_types : list[int], optional
        Atom types omitted from the output statistics.
    """
    # normalize keys to list
    keys = [keys] if isinstance(keys, str) else keys
    assert isinstance(keys, list)
    requested_keys = list(keys)

    # Per-type constraints participate in both cache validation and regression.
    assigned_bias = {
        kk: make_preset_out_bias(ntypes, preset_bias[kk])
        if preset_bias is not None and kk in preset_bias
        else None
        for kk in keys
    }

    # Model residuals depend on parameters not recorded in the statistics cache.
    # Neither reuse nor persist them as absolute output statistics.
    if model_forward is not None:
        stat_file_path = None

    # try to restore the bias from stat file
    merged, excluded = resolve_stat_exclusions(merged, atom_exclude_types)
    retained = retained_type_mask(ntypes, excluded)
    bias_atom_e, std_atom_e = load_output_stats(
        stat_file_path,
        keys,
        assigned_bias,
        type_mask=retained,
        stats_distinguish_types=stats_distinguish_types,
        intensive=intensive,
    )

    # failed to restore the bias from stat file. compute
    if bias_atom_e is None:
        # only get data once, sampled is a list of dict[str, np.ndarray]
        sampled = merged() if callable(merged) else merged

        # Sources need not expose the same output columns. A missing
        # column in one source imposes no restriction on the others.
        keys = [
            key
            for key in keys
            if any(key in system or "atom_" + key in system for system in sampled)
        ]

        sampled, atomic_sampled_idx, global_sampled_idx = _output_samples(sampled, keys)

        # compute model predictions if model_forward is provided
        if model_forward is not None:
            model_pred, model_mask = _compute_model_predict(
                sampled, keys, model_forward
            )
        else:
            model_pred = None

        # use index to gather model predictions for the corresponding systems.
        model_pred_g = (
            reduce_model_predictions(
                model_pred,
                model_mask,
                global_sampled_idx,
                sampled,
                retained,
                intensive,
                to_numpy_array,
            )
            if model_pred
            else None
        )
        model_pred_a = (
            {
                kk: [vv[idx] for idx in atomic_sampled_idx[kk]]
                for kk, vv in model_pred.items()
            }
            if model_pred
            else None
        )

        # concat all frames within those systems
        model_pred_g = (
            {
                kk: np.concatenate(model_pred_g[kk])
                for kk in model_pred_g.keys()
                if len(model_pred_g[kk]) > 0
            }
            if model_pred
            else None
        )
        model_pred_a = (
            {
                kk: np.concatenate(model_pred_a[kk])
                for kk in model_pred_a.keys()
                if len(model_pred_a[kk]) > 0
            }
            if model_pred
            else None
        )

        # compute stat
        bias_atom_g, std_atom_g = _compute_output_stats_global(
            sampled,
            ntypes,
            keys,
            rcond,
            assigned_bias,
            global_sampled_idx,
            stats_distinguish_types,
            intensive,
            model_pred_g,
            retained,
        )
        bias_atom_a, std_atom_a = _compute_output_stats_atomic(
            sampled,
            ntypes,
            keys,
            atomic_sampled_idx,
            model_pred_a,
            assigned_bias,
            retained,
        )

        # merge global/atomic bias
        bias_atom_e, std_atom_e = {}, {}
        for kk in keys:
            # use atomic bias whenever available
            if kk in bias_atom_a:
                bias_atom_e[kk] = bias_atom_a[kk]
                std_atom_e[kk] = std_atom_a[kk]
            else:
                bias_atom_e[kk] = None
                std_atom_e[kk] = None
            # use global bias to fill missing atomic bias
            if kk in bias_atom_g:
                bias_atom_e[kk] = _fill_stat_with_global(
                    bias_atom_e[kk], bias_atom_g[kk]
                )
                std_atom_e[kk] = _fill_stat_with_global(std_atom_e[kk], std_atom_g[kk])

        if stat_file_path is not None:
            save_output_stats(
                stat_file_path,
                requested_keys,
                bias_atom_e,
                std_atom_e,
                assigned_bias,
                type_mask=retained,
                stats_distinguish_types=stats_distinguish_types,
                intensive=intensive,
            )

    return bias_atom_e, std_atom_e


def _compute_output_stats_global(
    sampled: list[dict],
    ntypes: int,
    keys: list[str],
    rcond: float | None = None,
    assigned_bias: dict[str, np.ndarray | None] | None = None,
    global_sampled_idx: dict | None = None,
    stats_distinguish_types: bool = True,
    intensive: bool = False,
    model_pred: dict[str, np.ndarray] | None = None,
    type_mask: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """This function only handle stat computation from reduced global labels."""
    # return directly if no global samples
    if global_sampled_idx is None or all(
        len(v) == 0 for v in global_sampled_idx.values()
    ):
        return {}, {}

    merged_natoms, stats_input = sampled_redu_stats(
        sampled,
        keys,
        global_sampled_idx,
        to_numpy_array,
        intensive,
        output_stat_mask(type_mask, sampled, ntypes),
        model_pred,
        distinguish_types=stats_distinguish_types,
    )
    nf = {key: len(rows) for key, rows in merged_natoms.items()}
    if assigned_bias is None:
        assigned_bias = dict.fromkeys(keys)

    bias_atom_e = {}
    std_atom_e = {}
    for kk in keys:
        if kk in stats_input:
            if not nf[kk]:
                raise RuntimeError(f"Fail to compute stat for {kk}: no retained frames")
            if not stats_distinguish_types:
                bias_atom_e[kk], std_atom_e[kk] = (
                    compute_stats_do_not_distinguish_types(
                        stats_input[kk],
                        merged_natoms[kk],
                        intensive=intensive,
                    )
                )
            else:
                bias_atom_e[kk], std_atom_e[kk] = compute_stats_from_redu(
                    stats_input[kk],
                    merged_natoms[kk],
                    assigned_bias=assigned_bias[kk],
                    rcond=rcond,
                    intensive=intensive,
                )
        else:
            # this key does not have global labels, skip it.
            continue
    bias_atom_e, std_atom_e = _post_process_stat(bias_atom_e, std_atom_e)

    for kk in bias_atom_e:
        rmse_ae = sampled_fit_rmse(
            merged_natoms[kk], stats_input[kk], bias_atom_e[kk], intensive
        )
        if rmse_ae is None:
            continue
        stat_type = "per atom " if not intensive else ""
        log.info(
            f"RMSE of {kk} {stat_type}after linear regression is: {rmse_ae} in the unit of {kk}."
        )
    return bias_atom_e, std_atom_e


def _compute_output_stats_atomic(
    sampled: list[dict],
    ntypes: int,
    keys: list[str],
    atomic_sampled_idx: dict | None = None,
    model_pred: dict[str, np.ndarray] | None = None,
    assigned_bias: dict[str, np.ndarray | None] | None = None,
    retained: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute output statistics from atomic labels."""
    # return directly if no atomic samples
    if atomic_sampled_idx is None or all(
        len(v) == 0 for v in atomic_sampled_idx.values()
    ):
        return {}, {}
    if assigned_bias is None:
        assigned_bias = dict.fromkeys(keys)

    # get label dict from sample; for each key, only picking the system with atomic labels.
    outputs = {
        kk: [
            to_numpy_array(sampled[idx]["atom_" + kk])
            for idx in atomic_sampled_idx.get(kk, [])
        ]
        for kk in keys
    }
    natoms = {
        kk: [
            to_numpy_array(sampled[idx]["atype"])
            for idx in atomic_sampled_idx.get(kk, [])
        ]
        for kk in keys
    }

    # reshape outputs [nframes, nloc * ndim] --> reshape to [nframes * nloc, 1, ndim] for concatenation
    # reshape natoms [nframes, nloc] --> reshape to [nframes * nolc, 1] for concatenation
    natoms = {k: [sys_v.reshape(-1, 1) for sys_v in v] for k, v in natoms.items()}
    outputs = {
        k: [
            sys.reshape(natoms[k][sys_idx].shape[0], 1, -1)
            for sys_idx, sys in enumerate(v)
        ]
        for k, v in outputs.items()
    }

    merged_output = {
        kk: np.concatenate(outputs[kk]) for kk in keys if len(outputs[kk]) > 0
    }
    merged_natoms = {
        kk: np.concatenate(natoms[kk]) for kk in keys if len(natoms[kk]) > 0
    }
    # reshape merged data to [nf, nloc, ndim]
    merged_output = {
        kk: merged_output[kk].reshape((*merged_natoms[kk].shape, -1))
        for kk in merged_output
    }

    if model_pred is None:
        stats_input = merged_output
    else:
        # subtract the model bias and output the delta bias
        stats_input = {
            kk: merged_output[kk] - model_pred[kk].reshape(*merged_output[kk].shape)
            for kk in keys
            if kk in merged_output
        }

    bias_atom_e = {}
    std_atom_e = {}

    for kk in keys:
        if kk in stats_input:
            bias_atom_e[kk], std_atom_e[kk] = compute_stats_from_atomic(
                stats_input[kk],
                merged_natoms[kk],
            )
            # correction for missing types
            missing_types = ntypes - merged_natoms[kk].max() - 1
            if missing_types > 0:
                assert bias_atom_e[kk].dtype is std_atom_e[kk].dtype, (
                    "bias and std should be of the same dtypes"
                )
                nan_padding = np.empty(
                    (missing_types, bias_atom_e[kk].shape[1]),
                    dtype=bias_atom_e[kk].dtype,
                )
                nan_padding.fill(np.nan)
                bias_atom_e[kk] = np.concatenate([bias_atom_e[kk], nan_padding], axis=0)
                std_atom_e[kk] = np.concatenate([std_atom_e[kk], nan_padding], axis=0)
            if retained is not None and not retained.all():
                # Explicit atomic labels take precedence over exclusions.
                # An excluded type absent from the label axis, such as a
                # virtual site, can receive no bias from frame labels either.
                inactive = ~retained
                types = merged_natoms[kk]
                inactive[types[types >= 0]] = False
                bias_atom_e[kk][inactive] = 0.0
                std_atom_e[kk][inactive] = 0.0
            # the per-type means are independent, so an assigned type is
            # overridden exactly
            bias_atom_e[kk] = override_assigned_bias(bias_atom_e[kk], assigned_bias[kk])
        else:
            # this key does not have atomic labels, skip it.
            continue
    return bias_atom_e, std_atom_e
