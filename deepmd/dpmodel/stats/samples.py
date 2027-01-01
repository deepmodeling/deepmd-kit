# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
from collections import (
    defaultdict,
)
from collections.abc import (
    Callable,
    Iterator,
)
from functools import (
    cache,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.distance import (
    select_frames,
)
from deepmd.data.group import (
    _get_stat_batch,
    _get_stat_nsystems,
    _get_stat_numb_batches,
    _get_stat_pass_length,
)
from deepmd.dpmodel.batch import (
    normalize_training_batch,
)

log = logging.getLogger(__name__)


def _read_stat_batch(
    data: Any, sys_idx: int, filter_enabled: bool
) -> dict[str, Any] | None:
    """Apply the same frame selection to input and output samples."""
    stat_data = _get_stat_batch(data, sys_idx)
    if "natoms_vec" in stat_data:
        stat_data["natoms_vec"] = stat_data["natoms_vec"].astype(np.int32)
    batch = normalize_training_batch(stat_data, filter_enabled=filter_enabled)
    if batch is None:
        return None
    # Only declared columns need placeholders to trigger a search for more
    # observations. Evaluate extra labels on the frames retained by the filter.
    for key in getattr(stat_data, "optional_labels", ()):
        flag = f"find_{key}"
        if flag in batch and not np.any(batch[flag]):
            batch.pop(key, None)
            del batch[flag]
    return batch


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
        for dd in sys_stat:
            if merge_sys:
                for bb in sys_stat[dd]:
                    all_stat[dd].append(bb)
            else:
                all_stat[dd].append(sys_stat[dd])
    return all_stat


def _stat_groups(batch: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Partition a sampled batch by the labels present on each frame.

    Statistics consume rectangular arrays with one scalar flag per label.
    Only mixed batches need to gather rows. Grouping after sampling preserves
    the frame counts and copy weights of the requested statistical sample.
    """
    flags = [
        value
        for key, value in batch.items()
        if key.startswith("find_") and isinstance(value, np.ndarray)
    ]
    if not flags:
        yield batch
        return
    _, first, groups = np.unique(
        np.stack(flags, axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    for index in np.argsort(first):
        yield select_frames(batch, groups.reshape(-1) == index)


def _pack_stat_batches(
    batches: list[dict[str, Any]],
) -> Iterator[dict[str, Any]]:
    """Join frame axes only when both the layout and availability agree."""
    groups = defaultdict(list)
    for batch in batches:
        for sample in _stat_groups(batch):
            signature = frozenset(
                (key, value.shape[1:] if isinstance(value, np.ndarray) else value)
                for key, value in sample.items()
            )
            groups[signature].append(sample)
    for samples in groups.values():
        if len(samples) == 1:
            yield samples[0]
            continue
        yield {
            key: np.concatenate([sample[key] for sample in samples], axis=0)
            if isinstance(value, np.ndarray)
            else value
            for key, value in samples[0].items()
        }


# A supplemental frame contributes only to outputs missing from the original
# sample. Its other labels already have established sampling weights.
_OutputRows = list[tuple[dict, frozenset[str]]]


class StatSample(list[dict]):
    """A fixed input sample with independent access to rare output labels."""

    def __init__(
        self,
        rows: list[dict],
        supplement: Callable[[frozenset[str]], _OutputRows],
    ) -> None:
        super().__init__(rows)
        self.supplement = supplement


def map_stat_sampler(
    sampler: Callable[[], list[dict]], transform: Callable[[dict], dict]
) -> Callable[[], list[dict]]:
    """Apply a model or backend transform to ordinary and supplemental rows."""

    @cache
    def sample() -> list[dict]:
        source = sampler()
        rows = [transform(row) for row in source]
        if not isinstance(source, StatSample):
            return rows

        read = source.supplement

        def supplement(keys: frozenset[str]) -> _OutputRows:
            return [(transform(row), fields) for row, fields in read(keys)]

        return StatSample(rows, supplement)

    return sample


def make_stat_sampler(
    data: Any,
    nbatches: int,
    filter_enabled: bool = False,
    *,
    asarray: Callable[[np.ndarray], Any] | None = None,
) -> Callable[[], list[dict]]:
    """Sample once per training task without consuming its cursor or RNG."""
    from deepmd.data.progress import (
        preserve_training_data_progress,
    )

    def sample() -> list[dict]:
        with preserve_training_data_progress({"statistics": data}):
            return make_stat_input(data, nbatches, filter_enabled)

    if asarray is None:
        return cache(sample)

    def convert(row: dict) -> dict:
        return {
            key: asarray(value) if isinstance(value, np.ndarray) else value
            for key, value in row.items()
        }

    return map_stat_sampler(sample, convert)


def _labeled_outputs(batch: dict, keys: set[str] | frozenset[str]) -> frozenset[str]:
    """Identify outputs with at least one global or atomic observation."""
    return frozenset(
        key
        for key in keys
        if np.any(batch.get("find_" + key, False))
        or np.any(batch.get("find_atom_" + key, False))
    )


def _supplemental_rows(
    data: Any,
    consumed: dict[int, int],
    filter_enabled: bool,
    pending: set[str],
) -> Callable[[frozenset[str]], _OutputRows]:
    """Continue one pass on demand, retaining each field's first labeled batch.

    A later fit can request a different subset of outputs. Retaining labels
    encountered on the way avoids restarting the scan and keeps the same
    observations for each output regardless of request order.
    """
    from deepmd.data.progress import (
        collect_training_data_progress,
        preserve_training_data_progress,
        restore_training_data_progress,
    )

    sources = {"statistics": data}
    progress = collect_training_data_progress(sources)
    # A native pass length can depend on the on-disk copy weights. Only
    # inspect those columns if a fit actually needs more observations.
    draws = (
        ii
        for ii, used in consumed.items()
        for _ in range(used, _get_stat_pass_length(data, ii))
    )
    rows: _OutputRows = []

    def scan(keys: frozenset[str]) -> None:
        for system in draws:
            batch = _read_stat_batch(data, system, filter_enabled)
            if batch is None:
                continue
            found = _labeled_outputs(batch, pending)
            if not found:
                continue
            for row in _stat_groups(batch):
                if fields := _labeled_outputs(row, found):
                    rows.append((row, fields))
            pending.difference_update(found)
            if keys.isdisjoint(pending):
                return
        pending.clear()

    def supplement(keys: frozenset[str]) -> _OutputRows:
        nonlocal progress
        if not keys.isdisjoint(pending):
            # NPY readers share the training cursor. Continue from the
            # statistical cursor even for a bias fit after training.
            with preserve_training_data_progress(sources):
                restore_training_data_progress(sources, progress)
                scan(keys)
                if pending:
                    progress = collect_training_data_progress(sources)
        return [(row, fields & keys) for row, fields in rows if fields & keys]

    return supplement


def make_stat_input(
    data: Any,
    nbatches: int,
    min_pair_dist: float = 0.0,
    *,
    one_pass: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Pack data for statistics using DeepmdDataSystem.

    Collects up to *nbatches* batches from each shape-compatible statistical
    system and concatenates frames of equal shape and label availability.
    Data sources with variable atom counts may expose dedicated statistical
    systems so incompatible ``nloc`` groups remain separate. The returned format
    (``list[dict[str, np.ndarray]]``) is backend-agnostic and can be
    consumed by ``compute_or_load_stat`` in dpmodel, pt_expt, and jax.

    Training statistics keep the original sample for descriptor and fitting
    inputs. If a fitted output has no labels in that sample, its statistics
    may draw from the unread part of the pass. Each missing output uses
    the first additional batch carrying valid labels for it.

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
        Limit each system to one pass and restrict output fitting to the
        sampled batches. With this option, ``nbatches=0`` requests a complete
        pass over each system, including all copies drawn by its reader.

    Returns
    -------
    list[dict[str, np.ndarray]]
        Dicts of concatenated NumPy arrays with uniform label availability.
    """
    nsystems = _get_stat_nsystems(data)
    log.info(f"Packing data for statistics from {nsystems} systems")

    lst: list[dict[str, np.ndarray]] = []
    consumed = {}
    filter_enabled = min_pair_dist > 0.0
    capped = one_pass or hasattr(data, "get_stat_numb_batches")
    for ii in range(nsystems):
        pass_length = (
            _get_stat_pass_length(data, ii) if capped or filter_enabled else nbatches
        )
        target = nbatches
        if one_pass and nbatches == 0:
            target = pass_length
        elif capped:
            target = min(nbatches, pass_length)
        # Ordinary NPY statistics may wrap a shorter system to meet the
        # requested sample size. Only unread draws can supply extra labels.
        scan_limit = max(target, pass_length)
        batches = []
        draws = 0
        while draws < scan_limit and len(batches) < target:
            batch = _read_stat_batch(data, ii, filter_enabled)
            draws += 1
            if batch is not None:
                batches.append(batch)
        if not capped or draws < pass_length:
            consumed[ii] = draws
        if not batches:
            reason = (
                "no frame keeps every atom pair beyond the filter radius"
                if filter_enabled
                else "it holds no batch"
            )
            log.info(f"Skipping statistical system {ii}: {reason}.")
            continue
        lst.extend(_pack_stat_batches(batches))
    if filter_enabled and not lst:
        raise RuntimeError(
            "No sampled frame keeps every atom pair beyond the filter radius; "
            "lower that radius or clean the dataset."
        )
    if one_pass or not consumed:
        return lst
    fields = {
        key.removeprefix("find_")
        for row in lst
        for key, value in row.items()
        if key.startswith("find_") and not value
    }
    # A global and an atomic label are alternative observations of one output.
    pending = fields | {field.removeprefix("atom_") for field in fields}
    for row in lst:
        if not pending:
            break
        pending.difference_update(_labeled_outputs(row, pending))
    if not pending:
        return lst
    return StatSample(lst, _supplemental_rows(data, consumed, filter_enabled, pending))


def merge_sys_stat(all_stat: dict[str, list[Any]]) -> dict[str, list[Any]]:
    first_key = next(iter(all_stat.keys()))
    nsys = len(all_stat[first_key])
    ret = defaultdict(list)
    for ii in range(nsys):
        for dd in all_stat:
            for bb in all_stat[dd][ii]:
                ret[dd].append(bb)
    return ret
