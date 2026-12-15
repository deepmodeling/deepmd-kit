# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from collections import (
    defaultdict,
)
from collections.abc import (
    Callable,
    Sequence,
)
from typing import (
    Any,
)

import numpy as np
import torch
from torch.utils.data import (
    DataLoader,
)

from deepmd.pt.utils import (
    AtomExcludeMask,
)
from deepmd.pt.utils.auto_batch_size import (
    AutoBatchSize,
)
from deepmd.pt.utils.utils import (
    dict_to_device,
    to_numpy_array,
    to_torch_tensor,
)
from deepmd.utils.model_stat import (
    batch_has_output_label,
    label_availability,
    resolve_stat_label_keys,
    select_missing_type_batches,
)
from deepmd.utils.out_stat import (
    ReduScanResult,
    ReduStatAccumulator,
    ReduStatScanner,
    compute_stats_do_not_distinguish_types,
    compute_stats_from_atomic,
    compute_stats_from_redu,
    get_redu_stat_scanner,
)
from deepmd.utils.path import (
    DPPath,
)
from deepmd.utils.preset_out_bias import (
    make_preset_out_bias,
    override_assigned_bias,
)
from deepmd.utils.stat_file import (
    load_output_stat_full_scan,
    load_output_stats,
    save_output_stat_full_scan,
    save_output_stats,
)

log = logging.getLogger(__name__)

# Re-export from dpmodel (backend-agnostic implementations)
from deepmd.dpmodel.utils.stat import (
    _restore_observed_type_from_file,
    _save_observed_type_to_file,
    collect_observed_types,
    observed_types_from_counts,
)

__all__ = [
    "_restore_observed_type_from_file",
    "_save_observed_type_to_file",
    "collect_observed_types",
    "observed_types_from_counts",
    "pair_margin_frame_mask",
    "scan_redu_stats",
    "select_batch_frames",
]


def pair_margin_frame_mask(
    batch: dict[str, Any],
    enabled: bool,
) -> torch.Tensor | None:
    """
    Return the valid-frame mask of the pair-clearance filter.

    The derived field holds each frame's minimum pair distance relative to the
    registered filter distance, so a frame is kept when that margin reaches one.
    The filter distance is already spent on that margin and takes no part in
    this comparison.

    Parameters
    ----------
    batch
        Data batch containing frame-aligned tensors.
    enabled
        Whether the pair-clearance filter is configured for this data.

    Returns
    -------
    torch.Tensor or None
        Boolean mask with shape (nframes), or ``None`` when filtering is
        disabled.

    Raises
    ------
    RuntimeError
        If the batch carries a placeholder instead of a derived margin, which
        would otherwise accept every frame silently.
    """
    if not enabled:
        return None
    if not batch.get("find_pair_margin", False):
        raise RuntimeError(
            "The pair-clearance filter is enabled, but the data source did not "
            "derive the pair margin of the batch."
        )
    return batch["pair_margin"].reshape(-1) >= 1.0


def select_batch_frames(
    batch: dict[str, Any],
    frame_mask: torch.Tensor,
) -> dict[str, Any]:
    """
    Select frame-aligned tensors from one data batch.

    Parameters
    ----------
    batch
        Data batch containing tensors and scalar metadata.
    frame_mask
        Boolean selection mask with shape (nframes).

    Returns
    -------
    dict[str, Any]
        Batch with every frame-aligned tensor sliced by ``frame_mask``.
    """
    nframes = frame_mask.shape[0]
    selected: dict[str, Any] = {}
    frame_keep = frame_mask.detach().cpu().tolist()
    for key, value in batch.items():
        if (
            isinstance(value, torch.Tensor)
            and value.ndim > 0
            and value.shape[0] == nframes
        ):
            selected[key] = value[frame_mask]
        elif isinstance(value, list) and len(value) == nframes:
            selected[key] = [
                item for item, keep in zip(value, frame_keep, strict=True) if keep
            ]
        else:
            selected[key] = value
    return selected


def make_stat_input(
    datasets: list[Any],
    dataloaders: list[Any],
    nbatches: int,
    min_pair_dist: float = 0.0,
    *,
    filter_enabled_by_system: Sequence[bool] | None = None,
    stat_keys: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Pack data for statistics.

    Parameters
    ----------
    datasets
        Data systems to analyze.
    dataloaders
        One data loader for each system.
    nbatches
        Maximum number of valid batches collected from each system.
    min_pair_dist
        Radius the training-frame filter was registered with. When
        positive, frames holding a pair inside its window are dropped before
        the statistics are accumulated, so they see the frames the optimizer
        sees.
    filter_enabled_by_system
        Optional source-specific filter policies for grouped datasets. The
        registered requirements retain each source's filter radius.
    stat_keys
        Optional output label keys whose bias statistics are being constrained.
        When ``None``, candidate output-bias keys are inferred from the sampled
        batches' ``find_*`` flags, excluding inputs, filters, weights, and
        derivative labels.

    Returns
    -------
    list[dict[str, Any]]
        Packed statistics, one dictionary for each system that contributes at
        least one valid frame.
    """
    lst = []
    log.info("Packing data for statistics from %d systems", len(datasets))
    for system_index in range(len(datasets)):
        filter_enabled = (
            min_pair_dist > 0.0
            if filter_enabled_by_system is None
            else filter_enabled_by_system[system_index]
        )
        sys_stats: list[dict[str, Any]] = []
        with torch.device("cpu"):
            dataloader = dataloaders[system_index]
            dataloader_size = len(dataloader)
            target_batches = min(nbatches, dataloader_size)
            scan_limit = dataloader_size if filter_enabled else target_batches
            iterator = iter(dataloader)
            accepted_batches = 0
            scanned_batches = 0
            while accepted_batches < target_batches and scanned_batches < scan_limit:
                try:
                    stat_data = next(iterator)
                except StopIteration:
                    iterator = iter(dataloader)
                    try:
                        stat_data = next(iterator)
                    except StopIteration:
                        break
                scanned_batches += 1
                frame_mask = pair_margin_frame_mask(stat_data, filter_enabled)
                if frame_mask is not None and not torch.any(frame_mask):
                    continue
                if frame_mask is not None:
                    stat_data = select_batch_frames(stat_data, frame_mask)
                accepted_batches += 1
                normalized_batch = _normalize_pt_stat_batch(stat_data)
                # Keep batches with differing layouts or find_* masks in separate
                # accumulators so a later batch never overwrites an earlier
                # batch's scalar find_* flag.
                target_stat = next(
                    (
                        bucket
                        for bucket in sys_stats
                        if _is_compatible_pt_batch(
                            bucket,
                            normalized_batch,
                            require_real_natoms=False,
                            exact_keys=True,
                        )
                    ),
                    None,
                )
                if target_stat is None:
                    target_stat = {}
                    sys_stats.append(target_stat)
                _append_stat_data(target_stat, normalized_batch)
            extra_batches = _append_missing_type_frames_for_entries(
                sys_stats,
                datasets[system_index],
                filter_enabled=filter_enabled,
                dataloader=dataloader,
                stat_keys=stat_keys,
            )

        if not sys_stats:
            if min_pair_dist > 0.0:
                log.info(
                    "Skipping data system %d in statistics because no frame "
                    "keeps every atom pair beyond the filter radius.",
                    system_index,
                )
            else:
                log.info(
                    "Skipping data system %d in statistics because its data "
                    "loader produced no batch.",
                    system_index,
                )
            continue
        for sys_stat in sys_stats:
            _finalize_stat_system(sys_stat)
            dict_to_device(sys_stat)
            lst.append(sys_stat)
        for extra_batch in extra_batches:
            extra_sys: dict[str, Any] = {}
            _append_stat_data(extra_sys, extra_batch)
            _finalize_stat_system(extra_sys)
            dict_to_device(extra_sys)
            lst.append(extra_sys)
    return lst


def _finalize_stat_system(sys_stat: dict[str, Any]) -> None:
    """Concatenate per-batch tensor lists in one accumulated system dict."""
    for key in sys_stat:
        if isinstance(sys_stat[key], np.float32):
            pass
        elif sys_stat[key] is None or sys_stat[key][0] is None:
            sys_stat[key] = None
        elif isinstance(sys_stat[key], list):
            sys_stat[key] = torch.cat(sys_stat[key], dim=0)


def _normalize_pt_stat_batch(stat_data: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy containing only fields kept in PT stat accumulators."""
    normalized: dict[str, Any] = {}
    skip_fparam = (
        "find_fparam" in stat_data
        and "fparam" in stat_data
        and stat_data["find_fparam"] == 0.0
    )
    for key, value in stat_data.items():
        if skip_fparam and key in {"fparam", "find_fparam"}:
            continue
        if value is None or isinstance(value, (torch.Tensor, np.float32)):
            normalized[key] = value
    return normalized


def _append_stat_data(sys_stat: dict[str, Any], stat_data: dict[str, Any]) -> None:
    """Append one statistics batch to the per-system accumulator."""
    for dd, value in _normalize_pt_stat_batch(stat_data).items():
        if value is None:
            sys_stat[dd] = None
        elif isinstance(value, torch.Tensor):
            if dd not in sys_stat:
                sys_stat[dd] = []
            sys_stat[dd].append(value)
        elif isinstance(value, np.float32):
            sys_stat[dd] = value


def _is_compatible_pt_batch(
    sys_stat: dict[str, Any],
    extra_batch: dict[str, Any],
    *,
    require_real_natoms: bool = True,
    exact_keys: bool = False,
) -> bool:
    """Check whether ``extra_batch`` matches ``sys_stat`` in layout and labels."""
    if require_real_natoms and (
        "real_natoms_vec" not in extra_batch or extra_batch["real_natoms_vec"] is None
    ):
        return False
    if label_availability(sys_stat) != label_availability(extra_batch):
        return False
    if exact_keys and set(sys_stat.keys()) != set(extra_batch.keys()):
        return False
    for key, ref_entry in sys_stat.items():
        if key not in extra_batch:
            return False
        value = extra_batch[key]
        if ref_entry is None:
            if value is not None:
                return False
            continue
        if isinstance(ref_entry, np.float32):
            if not isinstance(value, np.float32):
                return False
            continue
        if not isinstance(ref_entry, list) or not ref_entry:
            return False
        reference = ref_entry[0]
        if reference is None:
            if value is not None:
                return False
            continue
        if not isinstance(reference, torch.Tensor) or not isinstance(
            value, torch.Tensor
        ):
            return False
        if reference.ndim != value.ndim:
            return False
        if reference.ndim >= 2 and reference.shape[1:] != value.shape[1:]:
            return False
    return True


def _append_missing_type_frames_for_entries(
    sys_stats: Sequence[dict[str, Any]],
    dataset: Any,
    filter_enabled: bool = False,
    *,
    dataloader: Any = None,
    stat_keys: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Add representative mixed-type frames across one system's stat buckets.

    Global output statistics solve a per-type linear regression from the sampled
    frame compositions. In mixed-type datasets a random small sample can miss a
    type or a bias label that exists elsewhere in the dataset, making that
    type's bias unconstrained. Coverage is accumulated per bucket using each
    bucket's own ``real_natoms_vec`` and ``find_*`` flags, and the dataset is
    scanned at most once for the system. Compatible candidates are appended
    directly to a matching bucket; valid candidates whose label availability
    (``find_*``) or tensor layout differs from every bucket are returned as
    separate single-frame batches so system-wide ``find_*`` flags are never
    overwritten.
    """
    mixed_entries = [
        sys_stat
        for sys_stat in sys_stats
        if "real_natoms_vec" in sys_stat
        and sys_stat["real_natoms_vec"] is not None
        and len(sys_stat["real_natoms_vec"]) > 0
    ]
    if not mixed_entries:
        return []
    target_keys = resolve_stat_label_keys(mixed_entries, stat_keys)
    ntypes = max(
        int(batch.shape[-1]) - 2
        for sys_stat in mixed_entries
        for batch in sys_stat["real_natoms_vec"]
    )
    sampled_counts = np.zeros(ntypes, dtype=np.int64)
    sampled_label_counts = {
        key: np.zeros(ntypes, dtype=np.int64) for key in target_keys
    }
    for sys_stat in mixed_entries:
        entry_counts = (
            torch.cat(sys_stat["real_natoms_vec"], dim=0)[:, 2:]
            .sum(dim=0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.int64, copy=False)
        )
        sampled_counts[: len(entry_counts)] += entry_counts
        for key in target_keys:
            if batch_has_output_label(sys_stat, key):
                sampled_label_counts[key][: len(entry_counts)] += entry_counts
    has_label_hook = getattr(dataset, "has_stat_label", None)
    active_stat_keys: list[str] = []
    for key in target_keys:
        if (
            sampled_label_counts[key].sum() > 0
            or has_label_hook is None
            or has_label_hook(key, dataloader)
        ):
            active_stat_keys.append(key)

    get_possible = getattr(dataset, "get_stat_possible_types", None)
    if get_possible is not None:
        possible = get_possible(dataloader)
        if possible is not None and len(possible) > 0:
            obs_covered = bool(np.all(sampled_counts[possible] > 0))
            labels_covered = all(
                bool(np.all(sampled_label_counts[key][possible] > 0))
                for key in active_stat_keys
            )
            if obs_covered and labels_covered:
                return []
    else:
        obs_covered = bool(np.all(sampled_counts > 0))
        labels_covered = all(
            bool(np.all(sampled_label_counts[key] > 0)) for key in active_stat_keys
        )
        if obs_covered and labels_covered:
            return []

    get_coverage = getattr(dataset, "get_stat_type_coverage", None)
    get_frame_batch = getattr(dataset, "get_stat_frame_batch", None)
    if get_coverage is None or get_frame_batch is None:
        if np.any(sampled_counts == 0):
            log.warning(
                "Skipping mixed-type statistics coverage augmentation for %s "
                "because it does not expose coverage hooks.",
                type(dataset).__name__,
            )
        return []

    dataset_counts, candidate_frames = get_coverage(dataloader)
    if dataset_counts is None or candidate_frames is None:
        return []

    def _load_candidate(
        token: Any,
    ) -> tuple[dict[str, Any] | None, np.ndarray | None]:
        with torch.device("cpu"):
            candidate_batch = get_frame_batch(token, dataloader)
            frame_mask = pair_margin_frame_mask(candidate_batch, filter_enabled)
            if frame_mask is not None and not torch.any(frame_mask):
                return None, None
            if frame_mask is not None:
                candidate_batch = select_batch_frames(candidate_batch, frame_mask)
            normalized_batch = _normalize_pt_stat_batch(candidate_batch)
            if (
                "real_natoms_vec" not in normalized_batch
                or normalized_batch["real_natoms_vec"] is None
            ):
                return None, None
            frame_counts = (
                normalized_batch["real_natoms_vec"][:, 2:]
                .sum(dim=0)
                .detach()
                .cpu()
                .numpy()
                .astype(np.int64, copy=False)
            )
            return normalized_batch, frame_counts

    def _find_compatible_entry(
        candidate_batch: dict[str, Any],
    ) -> dict[str, Any] | None:
        for sys_stat in mixed_entries:
            if _is_compatible_pt_batch(sys_stat, candidate_batch):
                return sys_stat
        return None

    def _append_to_base(candidate_batch: dict[str, Any]) -> None:
        target = _find_compatible_entry(candidate_batch)
        assert target is not None
        for key in target:
            value = candidate_batch[key]
            if isinstance(target[key], list):
                target[key].append(value)

    return select_missing_type_batches(
        sampled_counts,
        dataset_counts,
        candidate_frames,
        load_candidate=_load_candidate,
        is_compatible=lambda batch: _find_compatible_entry(batch) is not None,
        append_to_base=_append_to_base,
        stat_keys=active_stat_keys,
        sampled_label_counts=sampled_label_counts,
        logger=log,
        warning_context=f"filter_enabled={filter_enabled}",
    )


def _append_missing_type_frames(
    sys_stat: dict[str, Any],
    dataset: Any,
    filter_enabled: bool = False,
    *,
    dataloader: Any = None,
    stat_keys: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Add representative mixed-type frames for atom types missed by sampling."""
    return _append_missing_type_frames_for_entries(
        [sys_stat],
        dataset,
        filter_enabled=filter_enabled,
        dataloader=dataloader,
        stat_keys=stat_keys,
    )


def _full_pass_loader(dataloader: Any) -> Any:
    """Return a loader that covers the dataset once, whatever sampler it uses.

    Training loaders may carry a distributed or weighted sampler, which would
    hide part of the data from a scan that is meant to be exhaustive.
    """
    if dataloader.batch_size is None:
        # a custom batch sampler owns the batching; leave it alone
        return dataloader
    with torch.device("cpu"):
        return DataLoader(
            dataloader.dataset,
            batch_size=dataloader.batch_size,
            shuffle=False,
            num_workers=0,
            drop_last=False,
            collate_fn=dataloader.collate_fn,
        )


def scan_redu_stats(
    dataloaders: list[Any],
    ntypes: int,
    keys: Sequence[str],
    intensive: bool = False,
    min_pair_dist: float = 0.0,
    *,
    filter_enabled_by_system: Sequence[bool] | None = None,
) -> ReduScanResult:
    """Accumulate exact reduced-label statistics over every training frame.

    Where :func:`make_stat_input` keeps a few batches per system, this scans the
    whole training set but retains only per-type atom counts and reduced labels,
    compressed into one :class:`ReduStatAccumulator` per key. Elements that are
    too rare to survive batch sampling therefore still enter the regression, at
    a memory cost that does not grow with the number of frames.

    Parameters
    ----------
    dataloaders
        One data loader for each system.
    ntypes
        The number of atom types.
    keys
        Output labels whose statistics are accumulated.
    intensive
        Whether the fitting target is intensive.
    min_pair_dist
        Radius the training-frame filter was registered with. When
        positive, frames holding a pair inside its window are excluded.
    filter_enabled_by_system
        Optional source-specific filter policies for grouped datasets. The
        registered requirements retain each source's filter radius.

    Returns
    -------
    ReduScanResult
        The accumulators, the per-type atom counts and the frame count.

    Notes
    -----
    Statistics initialization runs on the chief process only, so one scan of
    the training set is performed per run, not per rank.
    """
    stats: dict[str, ReduStatAccumulator] = {}
    natoms_total = np.zeros(ntypes, dtype=np.int64)
    nframes = 0
    log.info(
        "Scanning all frames of %d systems for output statistics", len(dataloaders)
    )
    with torch.device("cpu"):
        for system_index, dataloader in enumerate(dataloaders):
            filter_enabled = (
                min_pair_dist > 0.0
                if filter_enabled_by_system is None
                else filter_enabled_by_system[system_index]
            )
            for batch in _full_pass_loader(dataloader):
                frame_mask = pair_margin_frame_mask(batch, filter_enabled)
                if frame_mask is not None:
                    if not torch.any(frame_mask):
                        continue
                    batch = select_batch_frames(batch, frame_mask)
                natoms_key = (
                    "real_natoms_vec" if "real_natoms_vec" in batch else "natoms"
                )
                # natoms is [nframes, 2 + ntypes]; the first two are nall/nloc
                natoms = to_numpy_array(batch[natoms_key])[:, 2:]
                natoms_total += natoms.sum(axis=0).astype(np.int64)
                nframes += natoms.shape[0]
                for key in keys:
                    if key not in batch or float(batch.get(f"find_{key}", 0.0)) <= 0.0:
                        continue
                    label = to_numpy_array(batch[key])
                    if key not in stats:
                        var_shape = list(label.shape[1:])
                        stats[key] = ReduStatAccumulator(
                            ntypes,
                            int(np.prod(var_shape)) if var_shape else 1,
                            var_shape,
                            intensive=intensive,
                        )
                    stats[key].add(label, natoms)
    log.info(
        "Scanned %d frames; %d of %d types observed",
        nframes,
        int(np.count_nonzero(natoms_total)),
        ntypes,
    )
    return ReduScanResult(stats=stats, natoms_total=natoms_total, nframes=nframes)


def _post_process_stat(
    out_bias: torch.Tensor,
    out_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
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
    sampled: Callable[[], list[dict]] | list[dict],
    keys: list[str],
    model_forward: Callable[..., dict[str, torch.Tensor]],
) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray]]:
    auto_batch_size = AutoBatchSize()
    model_predict = {kk: [] for kk in keys}
    model_mask = []
    for system in sampled:
        model_coord = system.get("model_coord", system["coord"])
        model_atype = system.get("model_atype", system["atype"])
        nframes = model_coord.shape[0]
        coord, atype, box = (
            model_coord,
            model_atype,
            system.get("box"),
        )
        fparam = system.get("fparam", None)
        aparam = system.get("model_aparam", system.get("aparam", None))
        charge_spin = system.get("charge_spin", None)
        spin = system.get("model_spin", system.get("spin", None))

        size_proxy = system["atype"].shape[-1]
        if "grid" in system:
            # the directional neighbor list is dense in ngrid x nall, so the
            # batching size proxy must account for the grid extent. Note: no
            # density model reaches this out-stat path today (out-stat is a
            # documented no-op for grid models, see issue #6029), so this is
            # for a future out-stat design
            grid = system["grid"]
            ngrid = grid.shape[-2] if grid.ndim >= 3 else grid.shape[-1] // 3
            size_proxy = max(size_proxy, ngrid)

        def model_forward_auto_batch_size(*args: Any, **kwargs: Any) -> Any:
            return auto_batch_size.execute_all(
                model_forward,
                nframes,
                size_proxy,
                *args,
                **kwargs,
            )

        model_kwargs = {
            "fparam": fparam,
            "aparam": aparam,
            "charge_spin": charge_spin,
        }
        if "grid" in system:
            model_kwargs["grid"] = system["grid"]
        if spin is not None:
            model_kwargs["spin"] = spin
        sample_predict = model_forward_auto_batch_size(
            coord,
            atype,
            box,
            **model_kwargs,
        )
        sample_mask = sample_predict.get("mask", atype >= 0)
        model_mask.append(to_numpy_array(sample_mask))
        for kk in keys:
            model_predict[kk].append(
                to_numpy_array(
                    sample_predict[kk]  # nf x nloc x odims
                )
            )
    return model_predict, model_mask


def _reduce_model_prediction(
    prediction: np.ndarray,
    mask: np.ndarray,
    intensive: bool,
) -> np.ndarray:
    """Reduce atomic predictions, rejecting undefined intensive means."""
    reduced = np.sum(prediction, axis=1)
    if intensive:
        atom_count = np.sum(mask, axis=1)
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


def compute_output_stats(
    merged: Callable[[], list[dict]] | list[dict],
    ntypes: int,
    keys: str | list[str] = ["energy"],
    stat_file_path: DPPath | None = None,
    rcond: float | None = None,
    preset_bias: dict[str, list[np.ndarray | None]] | None = None,
    model_forward: Callable[..., dict[str, torch.Tensor]] | None = None,
    stats_distinguish_types: bool = True,
    intensive: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Compute the output statistics (e.g. energy bias) for the fitting net from packed data.

    Parameters
    ----------
    merged : Union[Callable[[], list[dict]], list[dict]]
        - list[dict]: A list of data samples from various data systems.
            Each element, `merged[i]`, is a data dictionary containing `keys`: `torch.Tensor`
            originating from the `i`-th data system.
        - Callable[[], list[dict]]: A lazy function that returns data samples in the above format
            only when needed. Since the sampling process can be slow and memory-intensive,
            the lazy function helps by only sampling once.
    ntypes : int
        The number of atom types.
    keys : str or list[str], optional
        Output labels whose per-type bias and standard deviation are computed.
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
    model_forward : Callable[..., dict[str, torch.Tensor]], optional
        The wrapped forward function of atomic model.
        If not None, the model will be utilized to generate the original energy prediction,
        which will be subtracted from the energy label of the data.
        The difference will then be used to calculate the delta complement energy bias for each type.
    stats_distinguish_types : bool, optional
        Whether to distinguish different element types in the statistics.
    intensive : bool, optional
        Whether the fitting target is intensive.

    Returns
    -------
    tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]
        Per-output bias and standard-deviation tensors.

    Raises
    ------
    ValueError
        If output statistics must be computed but no sampled system contains a
        valid frame.
    RuntimeError
        If the requested statistics cannot be computed from the available
        labels.
    """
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

    # a full scan cannot replace the sampled path for delta bias or type-blind
    # statistics, so resolve it before the cache is consulted
    redu_scanner = get_redu_stat_scanner(merged)
    if redu_scanner is not None and (
        model_forward is not None or not stats_distinguish_types
    ):
        log.warning(
            "Falling back to sampled output statistics: a full scan supports "
            "neither delta bias nor stats_distinguish_types=False."
        )
        redu_scanner = None

    # Model residuals depend on parameters not recorded in the statistics cache.
    # Neither reuse nor persist them as absolute output statistics.
    if model_forward is not None:
        stat_file_path = None

    # try to restore the bias from stat file
    bias_atom_e, std_atom_e = load_output_stats(stat_file_path, keys, assigned_bias)
    if (
        bias_atom_e is not None
        and redu_scanner is not None
        and not load_output_stat_full_scan(stat_file_path)
    ):
        # the cache holds sampled values, which is what data_stat_full replaces
        if getattr(stat_file_path, "mode", None) == "r":
            log.warning(
                "`data_stat_full` is set, but the read-only statistics cache "
                "holds output statistics estimated from sampled batches; they "
                "are used as they are."
            )
        else:
            log.info(
                "Recomputing output statistics: the cache holds values "
                "estimated from sampled batches, which `data_stat_full` "
                "replaces."
            )
            bias_atom_e, std_atom_e = None, None

    # failed to restore the bias from stat file. compute
    if bias_atom_e is None:
        # only get data once, sampled is a list of dict[str, torch.Tensor]
        sampled = merged() if callable(merged) else merged
        if not sampled:
            raise ValueError(
                "Output statistics require at least one sampled system with a "
                "valid frame."
            )
        if model_forward is not None:
            model_pred, model_mask = _compute_model_predict(
                sampled,
                keys,
                model_forward,
            )
        else:
            model_pred = None
            model_mask = []

        # remove the keys that are not in the sample
        new_keys = [
            ii
            for ii in keys
            if (ii in sampled[0].keys()) or ("atom_" + ii in sampled[0].keys())
        ]
        keys = new_keys
        # split system based on label
        atomic_sampled_idx = defaultdict(list)
        global_sampled_idx = defaultdict(list)

        for kk in keys:
            for idx, system in enumerate(sampled):
                if (("find_atom_" + kk) in system) and (
                    system["find_atom_" + kk] > 0.0
                ):
                    atomic_sampled_idx[kk].append(idx)
                if (("find_" + kk) in system) and (system["find_" + kk] > 0.0):
                    global_sampled_idx[kk].append(idx)

        # use index to gather model predictions for the corresponding systems.

        model_pred_g = (
            {
                kk: [
                    _reduce_model_prediction(
                        vv[idx],
                        model_mask[idx],
                        intensive,
                    )
                    for idx in global_sampled_idx[kk]
                ]
                for kk, vv in model_pred.items()
            }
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
            redu_scanner,
        )
        bias_atom_a, std_atom_a = _compute_output_stats_atomic(
            sampled,
            ntypes,
            keys,
            atomic_sampled_idx,
            model_pred_a,
            assigned_bias,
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
            if (bias_atom_e[kk] is None) or (std_atom_e[kk] is None):
                raise RuntimeError("Fail to compute stat.")

        if stat_file_path is not None:
            # withdraw any standing claim before the values it describes are
            # replaced, so an interruption leaves the cache looking sampled
            save_output_stat_full_scan(stat_file_path, False)
            save_output_stats(
                stat_file_path,
                requested_keys,
                bias_atom_e,
                std_atom_e,
                assigned_bias,
            )
            save_output_stat_full_scan(stat_file_path, redu_scanner is not None)

    bias_atom_e = {kk: to_torch_tensor(vv) for kk, vv in bias_atom_e.items()}
    std_atom_e = {kk: to_torch_tensor(vv) for kk, vv in std_atom_e.items()}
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
    redu_scanner: ReduStatScanner | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """This function only handle stat computation from reduced global labels.

    When *redu_scanner* is given, the bias and std come from a scan of every
    training frame instead of the sampled batches, which keeps rare elements
    from being under-represented in the regression. The caller decides whether
    a scan is admissible; it is ignored for delta bias and type-blind statistics.
    """
    # return directly if no global samples
    if global_sampled_idx is None or all(
        len(v) == 0 for v in global_sampled_idx.values()
    ):
        return {}, {}

    # get label dict from sample; for each key, only picking the system with global labels.
    outputs = {
        kk: [to_numpy_array(sampled[idx][kk]) for idx in global_sampled_idx.get(kk, [])]
        for kk in keys
    }

    data_mixed_type = "real_natoms_vec" in sampled[0]
    natoms_key = "natoms" if not data_mixed_type else "real_natoms_vec"
    input_natoms = {}
    for kk in keys:
        kk_natoms = []
        for idx in global_sampled_idx.get(kk, []):
            nn = to_numpy_array(sampled[idx][natoms_key])
            if "atom_exclude_types" in sampled[idx]:
                nn = nn.copy()
                type_mask = AtomExcludeMask(
                    ntypes, sampled[idx]["atom_exclude_types"]
                ).get_type_mask()
                nn[:, 2:] *= to_numpy_array(type_mask).reshape(1, -1)
            kk_natoms.append(nn)
        input_natoms[kk] = kk_natoms
    # shape: (nframes, ndim)
    merged_output = {
        kk: np.concatenate(outputs[kk]) for kk in keys if len(outputs[kk]) > 0
    }
    # shape: (nframes, ntypes)
    merged_natoms = {
        kk: np.concatenate(input_natoms[kk])[:, 2:]
        for kk in keys
        if len(input_natoms[kk]) > 0
    }
    nf = {kk: merged_natoms[kk].shape[0] for kk in keys if kk in merged_natoms}
    if assigned_bias is None:
        assigned_bias = dict.fromkeys(keys)

    if model_pred is None:
        stats_input = merged_output
    else:
        # subtract the model bias and output the delta bias

        stats_input = {
            kk: merged_output[kk] - model_pred[kk].reshape(merged_output[kk].shape)
            for kk in keys
            if kk in merged_output
        }

    scan = (
        redu_scanner.scan(ntypes, keys, intensive)
        if redu_scanner is not None and model_pred is None and stats_distinguish_types
        else None
    )
    # one model-level source writes atom_exclude_types onto every sample, so
    # the first one carries the mask the whole scan needs
    type_mask = (
        to_numpy_array(
            AtomExcludeMask(ntypes, sampled[0]["atom_exclude_types"]).get_type_mask()
        )
        if scan is not None and "atom_exclude_types" in sampled[0]
        else None
    )

    bias_atom_e = {}
    std_atom_e = {}
    scanned_keys = set()
    for kk in keys:
        if scan is not None and kk in scan.stats:
            bias_atom_e[kk], std_atom_e[kk] = scan.stats[kk].solve(
                assigned_bias=assigned_bias[kk],
                rcond=rcond,
                type_mask=type_mask,
            )
            scanned_keys.add(kk)
        elif kk in stats_input:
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

    # unbias_e is only used for print rmse

    unbias_e = {}
    for kk in bias_atom_e.keys():
        if kk in scanned_keys or kk not in merged_natoms:
            continue
        coeffs = merged_natoms[kk]
        if intensive:
            total_atoms = coeffs.sum(axis=1, keepdims=True)
            coeffs = coeffs / total_atoms
        recon = coeffs @ bias_atom_e[kk].reshape(ntypes, -1)
        if model_pred is not None:
            recon += model_pred[kk].reshape(nf[kk], -1)
        unbias_e[kk] = recon

    def rmse(x: np.ndarray) -> float:
        return np.sqrt(np.mean(np.square(x)))

    for kk in scanned_keys:
        log.info(
            f"Std of {kk} residual after linear regression over "
            f"{scan.stats[kk].nframes} frames is: {std_atom_e[kk].reshape(-1)[0]} "
            f"in the unit of {kk}."
        )
    for kk in unbias_e.keys():
        diff = unbias_e[kk].reshape(nf[kk], -1) - merged_output[kk].reshape(nf[kk], -1)
        if not intensive:
            diff /= merged_natoms[kk].sum(axis=-1, keepdims=True)
        rmse_ae = rmse(diff)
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
            # the per-type means are independent, so an assigned type is
            # overridden exactly
            bias_atom_e[kk] = override_assigned_bias(bias_atom_e[kk], assigned_bias[kk])
        else:
            # this key does not have atomic labels, skip it.
            continue
    return bias_atom_e, std_atom_e
