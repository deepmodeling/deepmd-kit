# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from collections import (
    defaultdict,
)
from collections.abc import (
    Callable,
    Hashable,
    Mapping,
    Sequence,
)
from typing import (
    Any,
    TypeVar,
)

import numpy as np

from deepmd.dpmodel.utils.batch import (
    normalize_batch,
)
from deepmd.dpmodel.utils.dist_check import (
    pair_margin_frame_mask,
    select_frames,
)

log = logging.getLogger(__name__)


def _get_stat_nsystems(data: Any) -> int:
    """Return the number of shape-compatible systems used for statistics."""
    get_stat_nsystems = getattr(data, "get_stat_nsystems", None)
    if get_stat_nsystems is not None:
        return int(get_stat_nsystems())
    return int(data.get_nsystems())


def _get_stat_numb_batches(data: Any, sys_idx: int, nbatches: int) -> int:
    """Limit sampling to the available batches of one statistical system."""
    get_stat_numb_batches = getattr(data, "get_stat_numb_batches", None)
    if get_stat_numb_batches is None:
        return nbatches
    return min(nbatches, int(get_stat_numb_batches(sys_idx)))


def _get_stat_batch(data: Any, sys_idx: int) -> dict[str, Any]:
    """Return one batch from a shape-compatible statistical system."""
    get_stat_batch = getattr(data, "get_stat_batch", None)
    if get_stat_batch is not None:
        return get_stat_batch(sys_idx)
    return data.get_batch(sys_idx=sys_idx)


def _get_stat_pass_length(data: Any, sys_idx: int) -> int:
    """Return the batch count of one pass over a statistical system."""
    get_stat_numb_batches = getattr(data, "get_stat_numb_batches", None)
    if get_stat_numb_batches is not None:
        return int(get_stat_numb_batches(sys_idx))
    return int(data.get_nbatches()[sys_idx])


def _collect_stat_batches(
    data: Any,
    sys_idx: int,
    nbatches: int,
    min_pair_dist: float,
) -> list[dict[str, Any]]:
    """Draw the normalized batches of one statistical system.

    Without a pair-clearance filter these are the next ``nbatches`` batches
    of the system. With one, the frames that hold a pair inside its window are
    dropped and a batch left empty is replaced by the next one, until ``nbatches``
    batches are kept or the scan ends. The scan covers at least one pass over
    the system, and the system contributes whenever that pass draws a valid
    frame. A pass serves every frame of an LMDB system; the NPY reader serves
    whole batches and reshuffles a set before serving it again, so its pass
    leaves out the frames of a set that do not fill a last batch.

    Parameters
    ----------
    data
        The data source, see :func:`make_stat_input`.
    sys_idx : int
        Index of the statistical system.
    nbatches : int
        Number of batches to keep.
    min_pair_dist : float
        Filter radius the requirement was registered with. A non-positive
        value disables the filter.

    Returns
    -------
    list[dict[str, Any]]
        Normalized batches, each with at least one frame; empty when the
        system holds no batch or no valid frame.
    """
    target = _get_stat_numb_batches(data, sys_idx, nbatches)
    scan_limit = target
    if min_pair_dist > 0.0:
        scan_limit = max(target, _get_stat_pass_length(data, sys_idx))
    batches: list[dict[str, Any]] = []
    for _ in range(scan_limit):
        if len(batches) == target:
            break
        stat_data = _get_stat_batch(data, sys_idx)
        if "natoms_vec" in stat_data:
            stat_data["natoms_vec"] = stat_data["natoms_vec"].astype(np.int32)
        batch = normalize_batch(stat_data)
        filter_enabled = getattr(stat_data, "pair_filter_enabled", min_pair_dist > 0.0)
        frame_mask = pair_margin_frame_mask(batch, filter_enabled)
        if frame_mask is not None and not frame_mask.all():
            if not frame_mask.any():
                continue
            batch = select_frames(batch, frame_mask)
        batches.append(batch)
    return batches


def _make_all_stat_ref(data: Any, nbatches: int) -> dict[str, list[Any]]:
    all_stat = defaultdict(list)
    for ii in range(_get_stat_nsystems(data)):
        for jj in range(_get_stat_numb_batches(data, ii, nbatches)):
            stat_data = _get_stat_batch(data, ii)
            for dd in stat_data:
                if dd == "natoms_vec":
                    stat_data[dd] = stat_data[dd].astype(np.int32)
                all_stat[dd].append(stat_data[dd])
    return all_stat


def collect_batches(
    data: Any, nbatches: int, merge_sys: bool = True
) -> dict[str, list[Any]]:
    """Collect batches from a DeepmdDataSystem into a dict of lists.

    This is a low-level helper used by the TF backend.

    Parameters
    ----------
    data
        The data source. It must support ``get_nsystems()`` and
        ``get_batch(sys_idx=)``. Optional ``get_stat_nsystems()``,
        ``get_stat_numb_batches(sys_idx)``, and ``get_stat_batch(sys_idx)``
        hooks may expose shape-compatible logical systems and their available
        batches specifically for statistics.
    nbatches : int
        The number of batches per system
    merge_sys : bool (True)
        Merge system data

    Returns
    -------
    all_stat:
        A dictionary of list of list storing data for stat.
        if merge_sys == False data can be accessed by
            all_stat[key][sys_idx][batch_idx][frame_idx]
        else merge_sys == True can be accessed by
            all_stat[key][batch_idx][frame_idx]
    """
    all_stat = defaultdict(list)
    for ii in range(_get_stat_nsystems(data)):
        sys_stat = defaultdict(list)
        for jj in range(_get_stat_numb_batches(data, ii, nbatches)):
            stat_data = _get_stat_batch(data, ii)
            for dd in stat_data:
                if dd == "natoms_vec":
                    stat_data[dd] = stat_data[dd].astype(np.int32)
                sys_stat[dd].append(stat_data[dd])
        extra_batches = _append_missing_type_frames(data, ii, sys_stat)
        for dd in sys_stat:
            if merge_sys:
                for bb in sys_stat[dd]:
                    all_stat[dd].append(bb)
            else:
                all_stat[dd].append(sys_stat[dd])
        for extra_batch in extra_batches:
            if not set(sys_stat.keys()).issubset(extra_batch.keys()):
                continue
            for dd in sys_stat:
                if merge_sys:
                    all_stat[dd].append(extra_batch[dd])
                else:
                    all_stat[dd].append([extra_batch[dd]])
    return all_stat


_TokenT = TypeVar("_TokenT", bound=Hashable)


def label_availability(batch: Mapping[str, Any]) -> dict[str, bool]:
    """Return boolean availability for every non-filter ``find_*`` flag."""
    return {
        key: bool(float(value) > 0.5)
        for key, value in batch.items()
        if key.startswith("find_") and key != "find_pair_margin"
    }


def _label_availability_score(batch: Mapping[str, Any]) -> int:
    """Count available training labels so fallbacks prefer labeled frames."""
    return sum(1 for available in label_availability(batch).values() if available)


def select_missing_type_batches(
    sampled_counts: np.ndarray,
    dataset_counts: np.ndarray,
    candidate_frames: Sequence[Sequence[_TokenT]],
    *,
    load_candidate: Callable[
        [_TokenT], tuple[dict[str, Any] | None, np.ndarray | None]
    ],
    is_compatible: Callable[[dict[str, Any]], bool],
    append_to_base: Callable[[dict[str, Any]], None],
    logger: logging.Logger = log,
    warning_context: str = "",
) -> list[dict[str, Any]]:
    """Supplement sampled batches so every observed atom type is represented.

    Shared missing-type selection policy used by both the common NumPy path and
    the PyTorch path:

    1. Prefer valid (pair-filter passing) candidates whose array layout and
       ``find_*`` label availability match the base sample, appending them
       directly into the base accumulator.
    2. For valid candidates that differ in layout or label availability, retain
       at most one highest-scoring decoded fallback per currently-missing type
       rather than merging them into the base sample (which would corrupt label
       flags or raise shape errors) or buffering every incompatible frame in
       memory.
    3. For any types still uncovered after the compatible pass, emit minimal
       separate single-frame batches from the bounded per-type fallbacks,
       preferring frames with available labels.
    4. If any observed type still has no valid candidate, log a warning and
       leave coverage incomplete.
    """
    counts = np.asarray(sampled_counts, dtype=np.int64).copy()
    ds_counts = np.asarray(dataset_counts, dtype=np.int64)
    missing_types = np.flatnonzero((ds_counts > 0) & (counts == 0))
    if len(missing_types) == 0:
        return []

    used_tokens: set[_TokenT] = set()
    # Keep at most one best decoded fallback per currently-missing type so
    # all-incompatible scans (e.g. mixed:N sampling a small system while rare
    # types only exist in a larger system) hold O(|missing_types|) decoded
    # batches in memory instead of O(N_frames).
    best_fallback_by_type: dict[int, tuple[int, dict[str, Any], np.ndarray]] = {}
    missing_set = {int(t) for t in missing_types}
    while len(missing_types) > 0:
        appended = False
        for type_i in missing_types:
            for token in candidate_frames[int(type_i)]:
                if token in used_tokens:
                    continue
                used_tokens.add(token)
                candidate_batch, frame_counts = load_candidate(token)
                if candidate_batch is None or frame_counts is None:
                    continue
                if is_compatible(candidate_batch):
                    append_to_base(candidate_batch)
                    counts += frame_counts
                    appended = True
                    break
                score = _label_availability_score(candidate_batch)
                for missing_type in missing_set:
                    if frame_counts[missing_type] <= 0:
                        continue
                    if (
                        missing_type not in best_fallback_by_type
                        or score > best_fallback_by_type[missing_type][0]
                    ):
                        best_fallback_by_type[missing_type] = (
                            score,
                            candidate_batch,
                            frame_counts,
                        )
                # Drop loop-local references immediately so non-winning
                # incompatible batches can be reclaimed before the next decode.
                candidate_batch = None
                frame_counts = None
            if appended:
                break
        if not appended:
            break
        missing_types = np.flatnonzero((ds_counts > 0) & (counts == 0))
        missing_set = {int(t) for t in missing_types}
        for covered_type in list(best_fallback_by_type):
            if covered_type not in missing_set:
                del best_fallback_by_type[covered_type]

    extra_batches: list[dict[str, Any]] = []
    if len(missing_types) > 0 and best_fallback_by_type:
        # Emit higher-scoring fallbacks first so an unlabeled multi-type
        # fallback does not shadow a labeled fallback for one of those types.
        ordered_missing = sorted(
            (int(t) for t in missing_types if int(t) in best_fallback_by_type),
            key=lambda t: (-best_fallback_by_type[t][0], t),
        )
        for type_i in ordered_missing:
            if counts[type_i] > 0:
                continue
            _, chosen_batch, chosen_counts = best_fallback_by_type[type_i]
            extra_batches.append(chosen_batch)
            counts += chosen_counts
        best_fallback_by_type.clear()

    remaining = np.flatnonzero((ds_counts > 0) & (counts == 0))
    if len(remaining) > 0:
        suffix = f" ({warning_context})" if warning_context else ""
        logger.warning(
            "No valid representative frame covers atom types %s%s; "
            "statistics will not cover these types.",
            remaining.tolist(),
            suffix,
        )
    return extra_batches


def _is_compatible_common_batch(
    sys_stat: dict[str, list[Any]], extra_batch: dict[str, Any]
) -> bool:
    """Check whether ``extra_batch`` matches ``sys_stat`` in layout and labels."""
    if "real_natoms_vec" not in extra_batch:
        return False
    base_ref = {key: values[0] for key, values in sys_stat.items()}
    if label_availability(base_ref) != label_availability(extra_batch):
        return False
    for key, reference in base_ref.items():
        if key not in extra_batch:
            return False
        value = extra_batch[key]
        if (reference is None) != (value is None):
            return False
        if isinstance(reference, np.ndarray) != isinstance(value, np.ndarray):
            return False
        if isinstance(reference, np.ndarray) and isinstance(value, np.ndarray):
            if reference.ndim != value.ndim:
                return False
            reference_shape = (
                reference.shape[1:] if reference.ndim >= 2 else reference.shape
            )
            value_shape = value.shape[1:] if value.ndim >= 2 else value.shape
            if reference_shape != value_shape:
                return False
    return True


def _append_missing_type_frames(
    data: Any,
    sys_idx: int,
    sys_stat: dict[str, list[Any]],
    *,
    normalized: bool = False,
    filter_enabled: bool = False,
) -> list[dict[str, Any]]:
    """Append representative mixed-type frames for types missed by sampling.

    Energy/output bias statistics regress one bias per atom type from the sampled
    frame compositions. Mixed-type systems can contain types that do not appear
    in the small random statistics sample. When that happens, ask the data
    source for candidate frames through its own validated type-remapping and
    batching hooks. Frames matching both layout and label availability are
    appended directly to ``sys_stat``; valid frames with different layout or
    label availability are returned separately so callers keep their ``find_*``
    flags and array shapes isolated.
    """
    if "real_natoms_vec" not in sys_stat or len(sys_stat["real_natoms_vec"]) == 0:
        return []
    sampled_counts = np.concatenate(sys_stat["real_natoms_vec"], axis=0)[:, 2:].sum(
        axis=0
    )

    get_possible = getattr(data, "get_stat_possible_types", None)
    if get_possible is not None:
        possible = get_possible(sys_idx)
        if possible is not None and len(possible) > 0:
            if np.all(sampled_counts[possible] > 0):
                return []
    elif np.all(sampled_counts > 0):
        return []

    get_coverage = getattr(data, "get_stat_type_coverage", None)
    get_frame_batch = getattr(data, "get_stat_frame_batch", None)
    if get_coverage is None or get_frame_batch is None:
        if np.any(sampled_counts == 0):
            log.warning(
                "Skipping mixed-type statistics coverage augmentation for %s "
                "because it does not expose coverage hooks.",
                type(data).__name__,
            )
        return []

    dataset_counts, candidate_frames = get_coverage(sys_idx)
    if dataset_counts is None or candidate_frames is None:
        return []

    def _load_candidate(
        token: Any,
    ) -> tuple[dict[str, Any] | None, np.ndarray | None]:
        raw_batch = get_frame_batch(sys_idx, token)
        # Preserve source-specific pair-filter policy attached by GroupedDataSystem
        # before normalize_batch strips DataBatch metadata.
        candidate_filter_enabled = getattr(
            raw_batch, "pair_filter_enabled", filter_enabled
        )
        if "natoms_vec" in raw_batch:
            raw_batch["natoms_vec"] = raw_batch["natoms_vec"].astype(np.int32)
        candidate_batch = normalize_batch(raw_batch) if normalized else raw_batch
        frame_mask = pair_margin_frame_mask(candidate_batch, candidate_filter_enabled)
        if frame_mask is not None and not frame_mask.all():
            return None, None
        if "real_natoms_vec" not in candidate_batch:
            return None, None
        frame_counts = (
            candidate_batch["real_natoms_vec"]
            .reshape(-1, candidate_batch["real_natoms_vec"].shape[-1])[:, 2:]
            .sum(axis=0)
            .astype(np.int64, copy=False)
        )
        return candidate_batch, frame_counts

    def _append_to_base(candidate_batch: dict[str, Any]) -> None:
        for key in sys_stat:
            sys_stat[key].append(candidate_batch[key])

    return select_missing_type_batches(
        sampled_counts,
        dataset_counts,
        candidate_frames,
        load_candidate=_load_candidate,
        is_compatible=lambda batch: _is_compatible_common_batch(sys_stat, batch),
        append_to_base=_append_to_base,
        logger=log,
        warning_context=f"sys_idx={sys_idx}",
    )


def make_stat_input(
    data: Any,
    nbatches: int,
    min_pair_dist: float = 0.0,
    *,
    one_pass: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Pack data for statistics using DeepmdDataSystem.

    Collects up to *nbatches* batches from each shape-compatible statistical
    system and concatenates them into one dictionary per system. Data sources
    with variable atom counts may expose dedicated statistical-system methods
    so incompatible ``nloc`` groups remain separate. The returned format
    (``list[dict[str, np.ndarray]]``) is backend-agnostic and can be
    consumed by ``compute_or_load_stat`` in dpmodel, pt_expt, and jax.

    Parameters
    ----------
    data
        The multi-system data manager. It must support ``get_nsystems()`` and
        ``get_batch(sys_idx=)``. Optional ``get_stat_nsystems()``,
        ``get_stat_numb_batches(sys_idx)``, and ``get_stat_batch(sys_idx)``
        hooks may expose shape-compatible logical systems and their available
        batches specifically for statistics.
    nbatches : int
        Number of batches to collect per system.
    min_pair_dist : float
        Radius the training-frame filter was registered with. When
        positive, frames holding a pair inside its window are dropped while
        the batches are drawn, a batch left empty is replaced by the next one
        of its system, and a system without any valid frame is skipped, so the
        statistics see the frames the optimizer sees.
    one_pass : bool, default=False
        Cap the requested batches separately at the pass length of each
        system, so that no system wraps around and overweights its frames
        while a longer system keeps contributing all of its frames. Off for
        training statistics, which sample a fixed number of batches per
        system.

    Returns
    -------
    list[dict[str, np.ndarray]]
        Per-system dicts with concatenated numpy arrays.
    """
    nsystems = _get_stat_nsystems(data)
    log.info(f"Packing data for statistics from {nsystems} systems")

    lst: list[dict[str, np.ndarray]] = []
    for ii in range(nsystems):
        system_batches = (
            min(nbatches, _get_stat_pass_length(data, ii)) if one_pass else nbatches
        )
        batches = _collect_stat_batches(data, ii, system_batches, min_pair_dist)
        if not batches:
            reason = (
                "no frame keeps every atom pair beyond the filter radius"
                if min_pair_dist > 0.0
                else "it holds no batch"
            )
            log.info(f"Skipping statistical system {ii}: {reason}.")
            continue
        sys_stat = {key: [batch[key] for batch in batches] for key in batches[0]}
        extra_batches = _append_missing_type_frames(
            data,
            ii,
            sys_stat,
            normalized=True,
            filter_enabled=min_pair_dist > 0.0,
        )
        # Arrays of two or more dimensions lead with the frame axis; every
        # other entry (find_* flags, an absent box) is constant per system.
        lst.append(
            {
                key: np.concatenate(sys_stat[key], axis=0)
                if isinstance(value, np.ndarray) and value.ndim >= 2
                else value
                for key, value in batches[0].items()
            }
        )
        for extra_batch in extra_batches:
            lst.append(extra_batch)
    if min_pair_dist > 0.0 and not lst:
        raise RuntimeError(
            "No sampled frame keeps every atom pair beyond the filter radius; "
            "lower that radius or clean the dataset."
        )
    return lst


def merge_sys_stat(all_stat: dict[str, list[Any]]) -> dict[str, list[Any]]:
    first_key = next(iter(all_stat.keys()))
    nsys = len(all_stat[first_key])
    ret = defaultdict(list)
    for ii in range(nsys):
        for dd in all_stat:
            for bb in all_stat[dd][ii]:
                ret[dd].append(bb)
    return ret
