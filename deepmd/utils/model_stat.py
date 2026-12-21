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


def _get_stat_batches(data: Any, sys_idx: int) -> list[dict[str, Any]]:
    """Return one statistical draw as availability-homogeneous batch dicts.

    Data sources that assemble multiple singleton draws into one batch (such as
    ``batch_size="mixed:N"``) may implement ``get_stat_batches(sys_idx)`` to
    keep frames with differing ``find_*`` label availability in separate
    homogeneous batches before downstream grouping and merging.
    """
    get_stat_batches = getattr(data, "get_stat_batches", None)
    if get_stat_batches is not None:
        return list(get_stat_batches(sys_idx))
    return [_get_stat_batch(data, sys_idx)]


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
    # Count accepted draws rather than output sub-batches: one mixed:N draw can
    # split into multiple availability-homogeneous sub-batches while still
    # representing a single batch draw toward the nbatches budget.
    accepted_draws = 0
    for _ in range(scan_limit):
        if accepted_draws == target:
            break
        draw_batches: list[dict[str, Any]] = []
        for stat_data in _get_stat_batches(data, sys_idx):
            if "natoms_vec" in stat_data:
                stat_data["natoms_vec"] = stat_data["natoms_vec"].astype(np.int32)
            batch = normalize_batch(stat_data)
            filter_enabled = getattr(
                stat_data, "pair_filter_enabled", min_pair_dist > 0.0
            )
            frame_mask = pair_margin_frame_mask(batch, filter_enabled)
            if frame_mask is not None and not frame_mask.all():
                if not frame_mask.any():
                    continue
                batch = select_frames(batch, frame_mask)
            draw_batches.append(batch)
        if not draw_batches:
            continue
        batches.extend(draw_batches)
        accepted_draws += 1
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
        ``get_stat_numb_batches(sys_idx)``, ``get_stat_batch(sys_idx)``, and
        ``get_stat_batches(sys_idx)`` hooks may expose shape- and
        availability-homogeneous logical systems and batches specifically for
        statistics.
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
            for stat_data in _get_stat_batches(data, ii):
                if "natoms_vec" in stat_data:
                    stat_data["natoms_vec"] = stat_data["natoms_vec"].astype(np.int32)
                raw_batches.append(stat_data)
        pool_id = _get_stat_coverage_pool(data, ii)
        # Keep batches with different layouts or find_* label masks in separate
        # entries so downstream packers never apply batch 0's scalar find_* mask
        # to unlabeled placeholder arrays or drop later labeled batches.
        for group in group_compatible_batches(raw_batches):
            pools[pool_id].append(len(collected))
            collected.append((ii, _stack_batch_group(group)))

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
    if value is None:
        return False
    return bool(float(value) > 0.5)


def label_availability(
    batch: Mapping[str, Any], *, include_filter_flags: bool = False
) -> dict[str, bool]:
    """Return boolean availability for every ``find_*`` flag.

    By default ``find_pair_margin`` is excluded so post-filter compatibility
    grouping ignores filter metadata. Pass ``include_filter_flags=True`` when
    partitioning pre-filter frames before merging scalar ``find_*`` flags.
    """
    return {
        key: _find_flag_is_available(value)
        for key, value in batch.items()
        if key.startswith("find_")
        and (include_filter_flags or key != "find_pair_margin")
    }


def frame_label_signature(
    frame: Mapping[str, Any],
) -> tuple[
    frozenset[str],
    frozenset[str],
    tuple[int, ...] | None,
    tuple[tuple[str, bool], ...],
]:
    """Return the pre-merge homogeneity signature of one frame dictionary.

    Shared by NumPy mixed-batch statistics draws and the PyTorch statistics
    collator. Frames sharing this signature have identical keys, ``None``-valued
    fields, PBC ``default_mesh`` shape (when present), and boolean availability
    for every ``find_*`` flag (including ``find_pair_margin``). Partitioning by
    this signature before merging or collating ensures scalar ``find_*`` flags
    copied from the first frame faithfully describe every frame in the batch.
    """
    default_mesh = frame.get("default_mesh")
    if default_mesh is None:
        mesh_shape: tuple[int, ...] | None = None
    elif hasattr(default_mesh, "shape"):
        mesh_shape = tuple(int(dim) for dim in default_mesh.shape)
    else:
        mesh_shape = tuple(np.asarray(default_mesh).shape)
    return (
        frozenset(frame.keys()),
        frozenset(key for key, value in frame.items() if value is None),
        mesh_shape,
        tuple(sorted(label_availability(frame, include_filter_flags=True).items())),
    )


def partition_frames_by_label_availability(
    frames: Sequence[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Partition frames by :func:`frame_label_signature`, preserving first-seen order."""
    groups: dict[
        tuple[
            frozenset[str],
            frozenset[str],
            tuple[int, ...] | None,
            tuple[tuple[str, bool], ...],
        ],
        list[dict[str, Any]],
    ] = {}
    for frame in frames:
        groups.setdefault(frame_label_signature(frame), []).append(frame)
    return list(groups.values())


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


def _is_numpy_array(value: Any) -> bool:
    """Return whether ``value`` is a NumPy ndarray."""
    return isinstance(value, np.ndarray)


def _to_int64_type_counts(
    real_natoms_vec: Any,
    *,
    to_numpy: Callable[[Any], np.ndarray] = np.asarray,
) -> np.ndarray:
    """Return 1-D int64 per-type atom counts summed over frames."""
    real_natoms = np.asarray(to_numpy(real_natoms_vec), dtype=np.int64)
    return real_natoms.reshape(-1, real_natoms.shape[-1])[:, 2:].sum(axis=0)


def _stack_batch_group(group: Sequence[dict[str, Any]]) -> dict[str, list[Any]]:
    """Stack a non-empty list of compatible batch dicts into per-key lists."""
    return {key: [batch[key] for batch in group] for key in group[0]}


def batches_are_compatible(
    reference_batch: Mapping[str, Any],
    candidate_batch: Mapping[str, Any],
    *,
    exact_keys: bool = False,
    require_real_natoms: bool = False,
    is_array: Callable[[Any], bool] | None = None,
    min_concat_ndim: int = 2,
) -> bool:
    """Return whether ``candidate_batch`` can be grouped or appended with ``reference_batch``.

    Shared compatibility decision used by both the common NumPy path and the
    PyTorch path. Two single-batch dicts are compatible only when:

    1. They have identical non-filter ``find_*`` label availability
       (:func:`label_availability`), so concatenating frames never applies one
       batch's scalar label mask to another batch's placeholder zeros.
    2. Every key in ``reference_batch`` exists in ``candidate_batch`` (and both
       key sets match exactly when ``exact_keys=True``).
    3. ``None`` vs non-``None``, array vs non-array, array ``ndim``, and the
       shape dimensions that must remain invariant under frame-axis concatenation
       match. Arrays with ``ndim >= min_concat_ndim`` lead with the frame axis
       so ``shape[1:]`` must match; lower-rank arrays (such as 1-D system-level
       ``natoms_vec`` in NumPy batches) must match their full ``shape``.
    """
    if not reference_batch:
        return False
    if require_real_natoms and (
        "real_natoms_vec" not in candidate_batch
        or candidate_batch["real_natoms_vec"] is None
    ):
        return False
    if label_availability(reference_batch) != label_availability(candidate_batch):
        return False
    if exact_keys and set(reference_batch.keys()) != set(candidate_batch.keys()):
        return False
    array_check = _is_numpy_array if is_array is None else is_array
    for key, reference in reference_batch.items():
        if key not in candidate_batch:
            return False
        value = candidate_batch[key]
        if (reference is None) != (value is None):
            return False
        if reference is None:
            continue
        ref_is_array = array_check(reference)
        val_is_array = array_check(value)
        if ref_is_array != val_is_array:
            return False
        if ref_is_array:
            if reference.ndim != value.ndim:
                return False
            reference_shape = (
                reference.shape[1:]
                if reference.ndim >= min_concat_ndim
                else reference.shape
            )
            value_shape = (
                value.shape[1:] if value.ndim >= min_concat_ndim else value.shape
            )
            if reference_shape != value_shape:
                return False
    return True


def group_compatible_batches(
    batches: Sequence[dict[str, Any]],
    *,
    is_array: Callable[[Any], bool] | None = None,
    min_concat_ndim: int = 2,
) -> list[list[dict[str, Any]]]:
    """Group sampled batches sharing exact keys, layout, and ``find_*`` masks.

    Shared bucket-selection policy used by :func:`make_stat_input`,
    :func:`collect_batches`, and PyTorch's ``make_stat_input``. Downstream
    packers concatenate frame-leading arrays within each group and retain one
    scalar ``find_*`` mask per group, so grouping by exact keys, concatenable
    layout, and :func:`label_availability` keeps every group uniform while
    leaving homogeneous systems as a single group.
    """
    groups: list[list[dict[str, Any]]] = []
    for batch in batches:
        matched_group: list[dict[str, Any]] | None = None
        for group in groups:
            if batches_are_compatible(
                group[0],
                batch,
                exact_keys=True,
                is_array=is_array,
                min_concat_ndim=min_concat_ndim,
            ):
                matched_group = group
                break
        if matched_group is None:
            groups.append([batch])
        else:
            matched_group.append(batch)
    return groups


def _iter_entry_batches(
    entry: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Expand one stacked stat entry into lightweight per-batch dict views.

    Supports both common stacked entries (every key maps to a per-batch list)
    and PyTorch accumulator entries (tensor keys map to per-batch lists while
    constant metadata such as ``None`` and ``np.float32`` scalars are stored
    once per entry).
    """
    if not entry:
        return []
    if "real_natoms_vec" in entry and isinstance(entry["real_natoms_vec"], list):
        nbatch = len(entry["real_natoms_vec"])
    else:
        nbatch = next(
            (len(values) for values in entry.values() if isinstance(values, list)),
            0,
        )
    return [
        {
            key: values[batch_idx] if isinstance(values, list) else values
            for key, values in entry.items()
            if not isinstance(values, list) or batch_idx < len(values)
        }
        for batch_idx in range(nbatch)
    ]


def accumulate_sampled_coverage(
    batches: Sequence[Mapping[str, Any]],
    *,
    stat_keys: Sequence[str] | None = None,
    to_numpy: Callable[[Any], np.ndarray] = np.asarray,
) -> tuple[tuple[str, ...], np.ndarray, dict[str, np.ndarray]]:
    """Accumulate per-type observed and output-label counts across sampled batches.

    Counts are accumulated per batch using each batch's own ``real_natoms_vec``
    and ``find_*`` flags so mixed labeled/unlabeled draws never treat unlabeled
    batches as supplying bias equations.
    """
    target_keys = resolve_stat_label_keys(batches, stat_keys)
    counts_per_batch = [
        _to_int64_type_counts(batch["real_natoms_vec"], to_numpy=to_numpy)
        for batch in batches
    ]
    ntypes = max((len(counts) for counts in counts_per_batch), default=0)
    sampled_counts = np.zeros(ntypes, dtype=np.int64)
    sampled_label_counts = {
        key: np.zeros(ntypes, dtype=np.int64) for key in target_keys
    }
    for batch, batch_counts in zip(batches, counts_per_batch, strict=True):
        sampled_counts[: len(batch_counts)] += batch_counts
        for key in target_keys:
            if batch_has_output_label(batch, key):
                sampled_label_counts[key][: len(batch_counts)] += batch_counts
    return target_keys, sampled_counts, sampled_label_counts


def supplement_missing_type_entries(
    entries: Sequence[dict[str, Any]],
    *,
    stat_keys: Sequence[str] | None = None,
    has_stat_label: Callable[[str], bool] | None = None,
    get_possible_types: Callable[[], Sequence[int] | np.ndarray | None] | None = None,
    get_type_coverage: Callable[
        [], tuple[np.ndarray | None, Sequence[Sequence[Any]] | None]
    ]
    | None = None,
    load_candidate: Callable[[Any], dict[str, Any] | None] | None = None,
    append_to_entry: Callable[[dict[str, Any], dict[str, Any]], None],
    is_array: Callable[[Any], bool] | None = None,
    min_concat_ndim: int = 2,
    to_numpy: Callable[[Any], np.ndarray] = np.asarray,
    source_name: str = "",
    logger: logging.Logger = log,
    warning_context: str = "",
) -> list[dict[str, Any]]:
    """Check per-label type coverage across ``entries`` and supplement missing types.

    Shared coverage-accounting and supplementation driver used by both the
    common NumPy path and the PyTorch path, keeping backend-specific
    normalization, tensor conversion, and dataset scan callbacks at the edges.
    """
    mixed_entries = [
        entry
        for entry in entries
        if "real_natoms_vec" in entry
        and entry["real_natoms_vec"] is not None
        and len(entry["real_natoms_vec"]) > 0
    ]
    if not mixed_entries:
        return []

    entry_batch_views = [_iter_entry_batches(entry) for entry in mixed_entries]
    batch_refs = [batch for views in entry_batch_views for batch in views]
    if not batch_refs:
        return []

    target_keys, sampled_counts, sampled_label_counts = accumulate_sampled_coverage(
        batch_refs,
        stat_keys=stat_keys,
        to_numpy=to_numpy,
    )

    active_stat_keys: list[str] = []
    for key in target_keys:
        if (
            sampled_label_counts[key].sum() > 0
            or has_stat_label is None
            or has_stat_label(key)
        ):
            active_stat_keys.append(key)

    possible = get_possible_types() if get_possible_types is not None else None
    if possible is not None and len(possible) > 0:
        obs_covered = bool(np.all(sampled_counts[possible] > 0))
        labels_covered = all(
            bool(np.all(sampled_label_counts[key][possible] > 0))
            for key in active_stat_keys
        )
    else:
        obs_covered = bool(np.all(sampled_counts > 0))
        labels_covered = all(
            bool(np.all(sampled_label_counts[key] > 0)) for key in active_stat_keys
        )
    if obs_covered and labels_covered:
        return []

    if get_type_coverage is None or load_candidate is None:
        if np.any(sampled_counts == 0):
            logger.warning(
                "Skipping mixed-type statistics coverage augmentation for %s "
                "because it does not expose coverage hooks.",
                source_name or "data source",
            )
        return []

    dataset_counts, candidate_frames = get_type_coverage()
    if dataset_counts is None or candidate_frames is None:
        return []

    def _load_candidate_with_counts(
        token: Any,
    ) -> tuple[dict[str, Any] | None, np.ndarray | None]:
        candidate_batch = load_candidate(token)
        if (
            candidate_batch is None
            or "real_natoms_vec" not in candidate_batch
            or candidate_batch["real_natoms_vec"] is None
        ):
            return None, None
        return candidate_batch, _to_int64_type_counts(
            candidate_batch["real_natoms_vec"], to_numpy=to_numpy
        )

    def _find_compatible_entry_index(candidate_batch: dict[str, Any]) -> int | None:
        for idx, views in enumerate(entry_batch_views):
            if views and all(
                batches_are_compatible(
                    ref,
                    candidate_batch,
                    require_real_natoms=True,
                    is_array=is_array,
                    min_concat_ndim=min_concat_ndim,
                )
                for ref in views
            ):
                return idx
        return None

    def _append_to_base(candidate_batch: dict[str, Any]) -> None:
        idx = _find_compatible_entry_index(candidate_batch)
        assert idx is not None
        target = mixed_entries[idx]
        append_to_entry(target, candidate_batch)
        # Track only keys stored in target so extra metadata on one appended
        # candidate does not narrow compatibility for later candidates.
        entry_batch_views[idx].append({key: candidate_batch[key] for key in target})

    return select_missing_type_batches(
        sampled_counts,
        dataset_counts,
        candidate_frames,
        load_candidate=_load_candidate_with_counts,
        is_compatible=lambda batch: _find_compatible_entry_index(batch) is not None,
        append_to_base=_append_to_base,
        stat_keys=active_stat_keys,
        sampled_label_counts=sampled_label_counts,
        logger=logger,
        warning_context=warning_context,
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
    Delegates per-batch coverage accounting, compatibility matching, and
    bounded representative selection to :func:`supplement_missing_type_entries`.
    """
    mixed_entries = [
        (sys_idx, sys_stat)
        for sys_idx, sys_stat in pool_entries
        if "real_natoms_vec" in sys_stat
        and sys_stat["real_natoms_vec"] is not None
        and len(sys_stat["real_natoms_vec"]) > 0
    ]
    if not mixed_entries:
        return []

    rep_sys_idx = mixed_entries[0][0]
    entries = [sys_stat for _sys_idx, sys_stat in mixed_entries]
    has_label_hook = getattr(data, "has_stat_label", None)
    get_possible = getattr(data, "get_stat_possible_types", None)
    get_coverage = getattr(data, "get_stat_type_coverage", None)
    get_frame_batch = getattr(data, "get_stat_frame_batch", None)

    def _load_candidate(token: Any) -> dict[str, Any] | None:
        assert get_frame_batch is not None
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
            return None
        return candidate_batch

    def _append_to_entry(
        target: dict[str, list[Any]], candidate_batch: dict[str, Any]
    ) -> None:
        for key in target:
            target[key].append(candidate_batch[key])

    warning_context = (
        f"sys_idx={rep_sys_idx}"
        if len(mixed_entries) == 1
        else f"sys_idx={rep_sys_idx}, pool_size={len(mixed_entries)}"
    )
    return supplement_missing_type_entries(
        entries,
        stat_keys=stat_keys,
        has_stat_label=(
            None
            if has_label_hook is None
            else lambda key: bool(has_label_hook(rep_sys_idx, key))
        ),
        get_possible_types=(
            None if get_possible is None else lambda: get_possible(rep_sys_idx)
        ),
        get_type_coverage=(
            None if get_coverage is None else lambda: get_coverage(rep_sys_idx)
        ),
        load_candidate=None if get_frame_batch is None else _load_candidate,
        append_to_entry=_append_to_entry,
        source_name=type(data).__name__,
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
        ``get_stat_numb_batches(sys_idx)``, ``get_stat_batch(sys_idx)``, and
        ``get_stat_batches(sys_idx)`` hooks may expose shape- and
        availability-homogeneous logical systems and batches specifically for
        statistics.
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
        for group in group_compatible_batches(batches):
            pools[pool_id].append(len(collected))
            collected.append((ii, _stack_batch_group(group), group[0]))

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
