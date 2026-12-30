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
    save_output_stats,
)
from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.stats.output import (
    compute_stats_do_not_distinguish_types,
    compute_stats_from_atomic,
    compute_stats_from_redu,
    output_stat_mask,
    reduce_model_predictions,
    resolve_stat_exclusions,
    retained_type_mask,
    sampled_fit_rmse,
    sampled_redu_stats,
)
from deepmd.dpmodel.stats.samples import (
    StatSample,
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
    # A force-only task, for instance, needs no energy entry even when
    # reusing its descriptor statistics from a read-only cache.
    labels = getattr(merged, "label_keys", None)
    declared = isinstance(labels, frozenset)
    if declared:
        keys = [key for key in keys if key in labels or "atom_" + key in labels]
        if not keys:
            return {}, {}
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

        # Direct samples infer their columns from the union of sources.
        # A declared output must instead find an observation or report it missing.
        if not declared:
            keys = [
                key
                for key in keys
                if any(key in system or "atom_" + key in system for system in sampled)
            ]

        sampled, atomic_sampled_idx, global_sampled_idx = _output_samples(sampled, keys)

        model_pred = None
        reduced_pred = None
        if model_forward is not None:
            model_pred, model_mask = _compute_model_predict(
                sampled, keys, model_forward
            )
            reduced = reduce_model_predictions(
                model_pred,
                model_mask,
                global_sampled_idx,
                sampled,
                retained,
                intensive,
                to_numpy_array,
            )
            reduced_pred = {
                key: np.concatenate(rows) for key, rows in reduced.items() if rows
            }

        bias_atom_e, std_atom_e = _compute_output_stats_global(
            sampled,
            ntypes,
            keys,
            rcond,
            assigned_bias,
            global_sampled_idx,
            stats_distinguish_types,
            intensive,
            reduced_pred,
            retained,
        )
        _apply_atomic_stats(
            sampled,
            atomic_sampled_idx,
            model_pred,
            assigned_bias,
            retained,
            bias_atom_e,
            std_atom_e,
        )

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


def _apply_atomic_stats(
    sampled: list[dict],
    indices: dict[str, list[int]],
    model_pred: dict[str, list[np.ndarray]] | None,
    assigned_bias: dict[str, np.ndarray | None],
    retained: np.ndarray,
    bias: dict[str, np.ndarray],
    std: dict[str, np.ndarray],
) -> None:
    """Replace global fits only for types with atomic observations.

    A type absent from the atomic sample keeps its global fit or, without a
    frame label, the model's neutral zero offset and unit scale. In a residual
    fit a zero offset leaves the stored bias unchanged.
    """
    ntypes = len(retained)
    for key, rows in indices.items():
        # Atom counts can differ between systems. Align predictions with
        # labels on each system's own atom axis before joining observations.
        types = []
        values = []
        for idx in rows:
            atype = to_numpy_array(sampled[idx]["atype"]).reshape(-1, 1)
            target = to_numpy_array(sampled[idx]["atom_" + key]).reshape(
                len(atype), 1, -1
            )
            if model_pred is not None:
                target = target - model_pred[key][idx].reshape(target.shape)
            types.append(atype)
            values.append(target)

        atoms = np.concatenate(types)
        means, scales = compute_stats_from_atomic(np.concatenate(values), atoms)
        if key not in bias:
            shape = (ntypes, means.shape[1])
            bias[key] = np.zeros(shape, dtype=means.dtype)
            std[key] = np.ones(shape, dtype=scales.dtype)

        # Excluded types have no frame contribution. An explicit atomic
        # observation still determines their per-type statistics.
        bias[key][~retained] = 0.0
        std[key][~retained] = 0.0
        observed = np.unique(atoms[atoms >= 0])
        bias[key].reshape(ntypes, -1)[observed] = means[observed]
        std[key].reshape(ntypes, -1)[observed] = scales[observed]
        bias[key] = override_assigned_bias(bias[key], assigned_bias[key])
