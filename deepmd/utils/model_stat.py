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


def _get_stat_coverage_pool(data: Any, sys_idx: int) -> Hashable:
    """Return the sampling-pool identifier for statistical system ``sys_idx``."""
    get_pool = getattr(data, "get_stat_coverage_pool", None)
    if get_pool is not None:
        return get_pool(sys_idx)
    return sys_idx


def collect_batches(
    data: Any,
    nbatches: int,
    merge_sys: bool = True,
    *,
    stat_keys: Sequence[str] | None = None,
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
    stat_keys : Sequence[str] | None, optional
        Output label keys whose bias statistics are being constrained. When
        ``None``, candidate output-bias keys are inferred from the sampled
        batches' ``find_*`` flags, excluding model inputs, filters, weights,
        and derivative labels.

    Returns
    -------
    all_stat:
        A dictionary of list of list storing data for stat.
        if merge_sys == False data can be accessed by
            all_stat[key][sys_idx][batch_idx][frame_idx]
        else merge_sys == True can be accessed by
            all_stat[key][batch_idx][frame_idx]
    """
    collected: list[tuple[int, dict[str, list[Any]]]] = []
    pools: dict[Hashable, list[int]] = defaultdict(list)
    for ii in range(_get_stat_nsystems(data)):
        raw_batches: list[dict[str, Any]] = []
        for jj in range(_get_stat_numb_batches(data, ii, nbatches)):
            stat_data = _get_stat_batch(data, ii)
            if "natoms_vec" in stat_data:
                stat_data["natoms_vec"] = stat_data["natoms_vec"].astype(np.int32)
            raw_batches.append(stat_data)
        pool_id = _get_stat_coverage_pool(data, ii)
        # Keep batches with different layouts or find_* label masks in separate
        # entries so downstream packers never apply batch 0's scalar find_* mask
        # to unlabeled placeholder arrays or drop later labeled batches.
        for sys_stat, _first_batch in _group_compatible_batches(raw_batches):
            pools[pool_id].append(len(collected))
            collected.append((ii, sys_stat))

    pool_extras: dict[int, list[dict[str, Any]]] = {}
    for entry_indices in pools.values():
        pool_entries = [collected[idx] for idx in entry_indices]
        extra_batches = _append_missing_type_frames_for_pool(
            data,
            pool_entries,
            stat_keys=stat_keys,
        )
        if extra_batches:
            pool_extras[entry_indices[-1]] = extra_batches

    all_stat: dict[str, list[Any]] = defaultdict(list)
    for entry_idx, (_sys_idx, sys_stat) in enumerate(collected):
        for dd in sys_stat:
            if merge_sys:
                for bb in sys_stat[dd]:
                    all_stat[dd].append(bb)
            else:
                all_stat[dd].append(sys_stat[dd])
        for extra_batch in pool_extras.get(entry_idx, ()):
            if not set(sys_stat.keys()).issubset(extra_batch.keys()):
                continue
            for dd in sys_stat:
                if merge_sys:
                    all_stat[dd].append(extra_batch[dd])
                else:
                    all_stat[dd].append([extra_batch[dd]])
    return all_stat


_TokenT = TypeVar("_TokenT", bound=Hashable)

# Non-bias find_* flags: inputs, geometry/filter metadata, per-atom weights,
# and derivative labels that never constrain output biases in
# compute_output_stats.
_NON_BIAS_FIND_KEYS = frozenset(
    {
        "find_coord",
        "find_box",
        "find_type",
        "find_pair_margin",
        "find_fparam",
        "find_aparam",
        "find_spin",
        "find_charge_spin",
        "find_force",
        "find_force_mag",
        "find_virial",
        "find_atom_ener",
        "find_atom_ener_coeff",
        "find_atom_pref",
        "find_atom_weight",
        "find_hessian",
        "find_drdq",
        "find_numb_copy",
        "find_efield",
    }
)


def _find_flag_is_available(value: Any) -> bool:
    """Return whether one scalar ``find_*`` flag indicates label availability."""
    return bool(float(value) > 0.5)


def label_availability(batch: Mapping[str, Any]) -> dict[str, bool]:
    """Return boolean availability for every non-filter ``find_*`` flag."""
    return {
        key: _find_flag_is_available(value)
        for key, value in batch.items()
        if key.startswith("find_") and key != "find_pair_margin"
    }


def batch_has_output_label(batch: Mapping[str, Any], key: str) -> bool:
    """Return whether ``batch`` supplies a global or atomic equation for ``key``."""
    for flag in (f"find_{key}", f"find_atom_{key}"):
        if flag in batch and _find_flag_is_available(batch[flag]):
            return True
    return False


def resolve_stat_label_keys(
    batches: Sequence[Mapping[str, Any]],
    stat_keys: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Resolve output label keys that constrain bias statistics.

    When ``stat_keys`` is explicitly provided, normalize and deduplicate it.
    Otherwise infer candidate output-bias keys from the ``find_*`` keys present
    in ``batches``, excluding inputs, filters, weights, and derivative labels
    such as forces and virials.
    """
    if stat_keys is not None:
        return tuple(dict.fromkeys(str(key) for key in stat_keys))
    inferred: list[str] = []
    seen: set[str] = set()
    for batch in batches:
        for flag in batch:
            if not flag.startswith("find_") or flag in _NON_BIAS_FIND_KEYS:
                continue
            name = flag[5:]
            if name.startswith("atom_"):
                name = name[5:]
            if name and name not in seen:
                seen.add(name)
                inferred.append(name)
    return tuple(inferred)


def _label_availability_score(batch: Mapping[str, Any]) -> int:
    """Count available non-filter ``find_*`` flags as a tiebreaker."""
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
    stat_keys: Sequence[str] = (),
    sampled_label_counts: Mapping[str, np.ndarray] | None = None,
    logger: logging.Logger = log,
    warning_context: str = "",
) -> list[dict[str, Any]]:
    """Supplement sampled batches so observed types and bias equations are covered.

    Shared missing-type selection policy used by both the common NumPy path and
    the PyTorch path:

    1. Separate observed-type coverage from availability of the requested
       output labels (``stat_keys``). A frame without a requested output label
       (for example a forces-only frame) never preempts or shadows a frame that
       supplies the missing bias equation, even if it is layout-compatible with
       the base sample.
    2. Accept a valid candidate immediately into the base accumulator only when
       it is layout- and label-compatible AND supplies every still-missing
       requested output label for at least one type it contains (or covers a
       missing observed type when no output labels are missing).
    3. Otherwise retain at most one highest-ranked decoded representative per
       missing ``(label_key, type)`` slot plus at most one observed-only
       fallback per missing observed type that does not yet have a label-bearing
       representative, keeping memory O(max(1, |stat_keys|) * |needed_types|).
    4. Emit the selected label-bearing representatives first, then any
       remaining observed-only fallbacks for types still uncovered, using
       ``is_compatible`` to decide whether to pack each winner into the base
       sample or emit it as a separate single-frame batch.
    5. If any observed type still has no valid candidate, log a warning and
       leave coverage incomplete.
    """
    obs_counts = np.asarray(sampled_counts, dtype=np.int64).copy()
    ds_counts = np.asarray(dataset_counts, dtype=np.int64)
    target_keys = tuple(dict.fromkeys(str(key) for key in stat_keys))

    label_counts: dict[str, np.ndarray] = {}
    for key in target_keys:
        if sampled_label_counts is not None and key in sampled_label_counts:
            label_counts[key] = np.asarray(
                sampled_label_counts[key], dtype=np.int64
            ).copy()
        else:
            label_counts[key] = np.zeros_like(obs_counts)

    def _compute_missing() -> tuple[set[int], dict[str, set[int]]]:
        m_obs = {int(t) for t in np.flatnonzero((ds_counts > 0) & (obs_counts == 0))}
        m_lbl: dict[str, set[int]] = {}
        for key in target_keys:
            missing_for_key = {
                int(t)
                for t in np.flatnonzero((ds_counts > 0) & (label_counts[key] == 0))
            }
            if missing_for_key:
                m_lbl[key] = missing_for_key
        return m_obs, m_lbl

    missing_obs, missing_lbl = _compute_missing()
    if not missing_obs and not missing_lbl:
        return []

    used_tokens: set[_TokenT] = set()
    best_for_label: dict[
        tuple[str, int], tuple[tuple[int, int, int], dict[str, Any], np.ndarray]
    ] = {}
    best_for_obs: dict[
        int, tuple[tuple[int, int, int], dict[str, Any], np.ndarray]
    ] = {}

    def _type_has_label_fallback(type_i: int) -> bool:
        return any(t == type_i for _, t in best_for_label)

    def _prune_fallbacks() -> None:
        for slot in list(best_for_label):
            key, type_i = slot
            if key not in missing_lbl or type_i not in missing_lbl[key]:
                del best_for_label[slot]
        for type_i in list(best_for_obs):
            if type_i not in missing_obs or _type_has_label_fallback(type_i):
                del best_for_obs[type_i]

    def _can_accept_immediately(
        frame_counts: np.ndarray,
        matched_keys: tuple[str, ...],
        compat: bool,
    ) -> bool:
        if not compat:
            return False
        if not missing_lbl:
            return any(frame_counts[t] > 0 for t in missing_obs)
        matched_set = set(matched_keys)
        if not matched_set:
            return False
        needed_by_type: dict[int, set[str]] = defaultdict(set)
        for key, types in missing_lbl.items():
            for t in types:
                if frame_counts[t] > 0:
                    needed_by_type[t].add(key)
        return any(
            needed_keys.issubset(matched_set) for needed_keys in needed_by_type.values()
        )

    while missing_obs or missing_lbl:
        needed_types = sorted(
            missing_obs.union(*missing_lbl.values()) if missing_lbl else missing_obs,
            key=lambda t: (t not in missing_obs, t),
        )
        appended = False
        for type_i in needed_types:
            for token in candidate_frames[type_i]:
                if token in used_tokens:
                    continue
                used_tokens.add(token)
                candidate_batch, frame_counts = load_candidate(token)
                if candidate_batch is None or frame_counts is None:
                    continue
                matched_keys = tuple(
                    key
                    for key in missing_lbl
                    if batch_has_output_label(candidate_batch, key)
                )
                compat = is_compatible(candidate_batch)
                if _can_accept_immediately(frame_counts, matched_keys, compat):
                    append_to_base(candidate_batch)
                    obs_counts += frame_counts
                    for key in target_keys:
                        if batch_has_output_label(candidate_batch, key):
                            label_counts[key] += frame_counts
                    appended = True
                    candidate_batch = None
                    frame_counts = None
                    break

                rank = (
                    len(matched_keys),
                    int(compat),
                    _label_availability_score(candidate_batch),
                )
                for key in matched_keys:
                    for missing_type in missing_lbl[key]:
                        if frame_counts[missing_type] <= 0:
                            continue
                        slot = (key, missing_type)
                        if slot not in best_for_label or rank > best_for_label[slot][0]:
                            best_for_label[slot] = (
                                rank,
                                candidate_batch,
                                frame_counts,
                            )
                        # A label-bearing representative also covers observed
                        # presence, so drop any observed-only fallback for it.
                        best_for_obs.pop(missing_type, None)

                for missing_type in missing_obs:
                    if frame_counts[missing_type] <= 0:
                        continue
                    if _type_has_label_fallback(missing_type):
                        continue
                    if (
                        missing_type not in best_for_obs
                        or rank > best_for_obs[missing_type][0]
                    ):
                        best_for_obs[missing_type] = (
                            rank,
                            candidate_batch,
                            frame_counts,
                        )
                # Drop loop-local references immediately so non-winning
                # candidates can be reclaimed before the next decode.
                candidate_batch = None
                frame_counts = None
            if appended:
                break
        if not appended:
            break
        missing_obs, missing_lbl = _compute_missing()
        _prune_fallbacks()

    extra_batches: list[dict[str, Any]] = []

    def _pack_and_record(
        chosen_batch: dict[str, Any], chosen_counts: np.ndarray
    ) -> None:
        if is_compatible(chosen_batch):
            append_to_base(chosen_batch)
        else:
            extra_batches.append(chosen_batch)
        obs_counts[:] += chosen_counts
        for key in target_keys:
            if batch_has_output_label(chosen_batch, key):
                label_counts[key][:] += chosen_counts

    if best_for_label:
        ordered_label_slots = sorted(
            (slot for slot in best_for_label if label_counts[slot[0]][slot[1]] == 0),
            key=lambda slot: (
                -best_for_label[slot][0][0],
                -best_for_label[slot][0][1],
                -best_for_label[slot][0][2],
                slot[0],
                slot[1],
            ),
        )
        for key, type_i in ordered_label_slots:
            if label_counts[key][type_i] > 0:
                continue
            _, chosen_batch, chosen_counts = best_for_label[(key, type_i)]
            _pack_and_record(chosen_batch, chosen_counts)
        best_for_label.clear()

    if best_for_obs:
        ordered_obs_types = sorted(
            (type_i for type_i in best_for_obs if obs_counts[type_i] == 0),
            key=lambda type_i: (
                -best_for_obs[type_i][0][0],
                -best_for_obs[type_i][0][1],
                -best_for_obs[type_i][0][2],
                type_i,
            ),
        )
        for type_i in ordered_obs_types:
            if obs_counts[type_i] > 0:
                continue
            _, chosen_batch, chosen_counts = best_for_obs[type_i]
            _pack_and_record(chosen_batch, chosen_counts)
        best_for_obs.clear()

    remaining = np.flatnonzero((ds_counts > 0) & (obs_counts == 0))
    if len(remaining) > 0:
        suffix = f" ({warning_context})" if warning_context else ""
        logger.warning(
            "No valid representative frame covers atom types %s%s; "
            "statistics will not cover these types.",
            remaining.tolist(),
            suffix,
        )
    return extra_batches


def _batches_have_compatible_layout(
    reference_batch: Mapping[str, Any],
    candidate_batch: Mapping[str, Any],
    *,
    exact_keys: bool = False,
) -> bool:
    """Check whether two single-batch dicts share concatenable array layouts."""
    if exact_keys and set(reference_batch.keys()) != set(candidate_batch.keys()):
        return False
    for key, reference in reference_batch.items():
        if key not in candidate_batch:
            return False
        value = candidate_batch[key]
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


def _iter_sys_stat_batches(
    sys_stat: Mapping[str, Sequence[Any]],
) -> list[dict[str, Any]]:
    """Build lightweight per-batch dict views from a stacked ``sys_stat`` entry."""
    if not sys_stat:
        return []
    nbatch = (
        len(sys_stat["real_natoms_vec"])
        if "real_natoms_vec" in sys_stat
        else len(next(iter(sys_stat.values())))
    )
    return [
        {
            key: values[batch_idx]
            for key, values in sys_stat.items()
            if batch_idx < len(values)
        }
        for batch_idx in range(nbatch)
    ]


def _group_compatible_batches(
    batches: Sequence[dict[str, Any]],
) -> list[tuple[dict[str, list[Any]], dict[str, Any]]]:
    """Group sampled batches that share layout and ``find_*`` label availability.

    Both :func:`make_stat_input` and TensorFlow's ``_pack_stat_batches``
    concatenate frame-leading arrays within each entry and read scalar
    ``find_*`` flags from the entry's first batch. Grouping by layout and label
    availability guarantees every entry has uniform ``find_*`` masks while
    leaving homogeneous systems as a single entry.
    """
    groups: list[tuple[dict[str, list[Any]], dict[str, Any]]] = []
    for batch in batches:
        batch_labels = label_availability(batch)
        matched_stat: dict[str, list[Any]] | None = None
        for sys_stat, first_batch in groups:
            if label_availability(
                first_batch
            ) == batch_labels and _batches_have_compatible_layout(
                first_batch, batch, exact_keys=True
            ):
                matched_stat = sys_stat
                break
        if matched_stat is None:
            groups.append(({key: [value] for key, value in batch.items()}, batch))
        else:
            for key in matched_stat:
                matched_stat[key].append(batch[key])
    return groups


def _is_compatible_common_batch(
    sys_stat: dict[str, list[Any]], extra_batch: dict[str, Any]
) -> bool:
    """Check whether ``extra_batch`` matches every batch in ``sys_stat``."""
    if not sys_stat or "real_natoms_vec" not in extra_batch:
        return False
    batch_refs = _iter_sys_stat_batches(sys_stat)
    if not batch_refs:
        return False
    extra_labels = label_availability(extra_batch)
    return all(
        label_availability(ref) == extra_labels
        and _batches_have_compatible_layout(ref, extra_batch)
        for ref in batch_refs
    )


def _append_missing_type_frames_for_pool(
    data: Any,
    pool_entries: Sequence[tuple[int, dict[str, list[Any]]]],
    *,
    normalized: bool = False,
    filter_enabled: bool = False,
    stat_keys: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Supplement one shared sampling pool for types or bias equations missed.

    Energy/output bias statistics regress one bias per atom type from the
    sampled frame compositions. Under ``batch_size="mixed:N"``, every
    statistical system draws from one shared pool, so coverage is checked once
    across all draws in the pool rather than rescanning the pool per draw.
    Label coverage is accumulated per sampled batch using each batch's own
    ``real_natoms_vec`` and ``find_*`` flags rather than assuming every batch
    in an entry shares the first batch's label mask. Frames matching both
    layout and label availability of an entry in the pool are appended directly
    to that entry; valid frames with different layout or label availability are
    returned once as deduplicated separate batches.
    """
    mixed_entries = [
        (sys_idx, sys_stat)
        for sys_idx, sys_stat in pool_entries
        if "real_natoms_vec" in sys_stat and len(sys_stat["real_natoms_vec"]) > 0
    ]
    if not mixed_entries:
        return []

    rep_sys_idx = mixed_entries[0][0]
    batch_refs = [
        batch_ref
        for _sys_idx, sys_stat in mixed_entries
        for batch_ref in _iter_sys_stat_batches(sys_stat)
    ]
    target_keys = resolve_stat_label_keys(batch_refs, stat_keys)

    ntypes = max(
        int(np.asarray(batch_ref["real_natoms_vec"]).shape[-1]) - 2
        for batch_ref in batch_refs
    )
    sampled_counts = np.zeros(ntypes, dtype=np.int64)
    sampled_label_counts = {
        key: np.zeros(ntypes, dtype=np.int64) for key in target_keys
    }
    for batch_ref in batch_refs:
        real_natoms = np.asarray(batch_ref["real_natoms_vec"], dtype=np.int64)
        batch_counts = real_natoms.reshape(-1, real_natoms.shape[-1])[:, 2:].sum(axis=0)
        sampled_counts[: len(batch_counts)] += batch_counts
        for key in target_keys:
            if batch_has_output_label(batch_ref, key):
                sampled_label_counts[key][: len(batch_counts)] += batch_counts

    has_label_hook = getattr(data, "has_stat_label", None)
    active_stat_keys: list[str] = []
    for key in target_keys:
        if (
            sampled_label_counts[key].sum() > 0
            or has_label_hook is None
            or has_label_hook(rep_sys_idx, key)
        ):
            active_stat_keys.append(key)

    get_possible = getattr(data, "get_stat_possible_types", None)
    if get_possible is not None:
        possible = get_possible(rep_sys_idx)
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

    dataset_counts, candidate_frames = get_coverage(rep_sys_idx)
    if dataset_counts is None or candidate_frames is None:
        return []

    def _load_candidate(
        token: Any,
    ) -> tuple[dict[str, Any] | None, np.ndarray | None]:
        raw_batch = get_frame_batch(rep_sys_idx, token)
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

    def _find_compatible_entry(
        candidate_batch: dict[str, Any],
    ) -> dict[str, list[Any]] | None:
        for _sys_idx, sys_stat in mixed_entries:
            if _is_compatible_common_batch(sys_stat, candidate_batch):
                return sys_stat
        return None

    def _append_to_base(candidate_batch: dict[str, Any]) -> None:
        target = _find_compatible_entry(candidate_batch)
        assert target is not None
        for key in target:
            target[key].append(candidate_batch[key])

    warning_context = (
        f"sys_idx={rep_sys_idx}"
        if len(mixed_entries) == 1
        else f"sys_idx={rep_sys_idx}, pool_size={len(mixed_entries)}"
    )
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
        warning_context=warning_context,
    )


def _append_missing_type_frames(
    data: Any,
    sys_idx: int,
    sys_stat: dict[str, list[Any]],
    *,
    normalized: bool = False,
    filter_enabled: bool = False,
    stat_keys: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Append representative mixed-type frames for one statistical system."""
    return _append_missing_type_frames_for_pool(
        data,
        [(sys_idx, sys_stat)],
        normalized=normalized,
        filter_enabled=filter_enabled,
        stat_keys=stat_keys,
    )


def make_stat_input(
    data: Any,
    nbatches: int,
    min_pair_dist: float = 0.0,
    *,
    one_pass: bool = False,
    stat_keys: Sequence[str] | None = None,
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
    stat_keys : Sequence[str] | None, optional
        Output label keys whose bias statistics are being constrained. When
        ``None``, candidate output-bias keys are inferred from the sampled
        batches' ``find_*`` flags, excluding model inputs, filters, weights,
        and derivative labels.

    Returns
    -------
    list[dict[str, np.ndarray]]
        Per-system dicts with concatenated numpy arrays.
    """
    nsystems = _get_stat_nsystems(data)
    log.info(f"Packing data for statistics from {nsystems} systems")

    collected: list[tuple[int, dict[str, list[Any]], dict[str, Any]]] = []
    pools: dict[Hashable, list[int]] = defaultdict(list)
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
        pool_id = _get_stat_coverage_pool(data, ii)
        # Split batches whose layout or find_* label mask differ so concatenating
        # along axis 0 never applies batch 0's scalar find_* flag to unlabeled
        # frames or discards labels from later batches.
        for sys_stat, first_batch in _group_compatible_batches(batches):
            pools[pool_id].append(len(collected))
            collected.append((ii, sys_stat, first_batch))

    pool_extras: dict[int, list[dict[str, Any]]] = {}
    for entry_indices in pools.values():
        pool_entries = [(collected[idx][0], collected[idx][1]) for idx in entry_indices]
        extra_batches = _append_missing_type_frames_for_pool(
            data,
            pool_entries,
            normalized=True,
            filter_enabled=min_pair_dist > 0.0,
            stat_keys=stat_keys,
        )
        if extra_batches:
            pool_extras[entry_indices[-1]] = extra_batches

    lst: list[dict[str, np.ndarray]] = []
    for entry_idx, (_sys_idx, sys_stat, first_batch) in enumerate(collected):
        # Arrays of two or more dimensions lead with the frame axis; every
        # other entry (find_* flags, an absent box) is constant per system.
        lst.append(
            {
                key: np.concatenate(sys_stat[key], axis=0)
                if isinstance(value, np.ndarray) and value.ndim >= 2
                else value
                for key, value in first_batch.items()
            }
        )
        for extra_batch in pool_extras.get(entry_idx, ()):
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
