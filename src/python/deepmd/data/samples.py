# SPDX-License-Identifier: LGPL-3.0-or-later
"""Finite statistical samples and independent coverage of sparse labels."""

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
from itertools import (
    chain,
    islice,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.batch import (
    normalize_training_batch,
)
from deepmd.data.distance import (
    select_frames,
)
from deepmd.data.fields import (
    DataRequirementItem,
    canonical_data_key,
)
from deepmd.dpmodel.stats.samples import (
    OutputRows,
    StatSample,
)

log = logging.getLogger(__name__)

# Atomic energy observations use the dataset name atom_ener and the model
# output name atom_energy. Other atomic labels already follow atom_<output>.
_ATOMIC_LABELS = {"atom_ener": "atom_energy"}


def _stat_batches(
    data: Any, sys_idx: int, filter_enabled: bool, include_undeclared: bool
) -> Iterator[dict]:
    """Apply the training filter before inspecting label availability."""
    for raw in data.iter_stat_batches(sys_idx):
        batch = normalize_training_batch(raw, filter_enabled=filter_enabled)
        if batch is None:
            continue
        # A task fits only its declared labels. A direct dataset query may
        # also use extra columns with observations on retained frames.
        for key in getattr(raw, "optional_labels", ()):
            flag = f"find_{key}"
            if not include_undeclared or (flag in batch and not np.any(batch[flag])):
                batch.pop(key, None)
                batch.pop(flag, None)
        yield batch


def _stat_labels(row: dict) -> dict:
    """Expose atomic energies under the model output name after packing.

    The energy loss reads atom_ener. Keep the source name for tasks that
    fit a frame property of that name and share the packed observation.
    """
    for source, target in _ATOMIC_LABELS.items():
        if source in row and target not in row:
            row[target] = row[source]
            row[f"find_{target}"] = row[f"find_{source}"]
    return row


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


def make_stat_sampler(
    data: Any,
    nbatches: int,
    filter_enabled: bool = False,
    *,
    labels: list[DataRequirementItem],
) -> Callable[[], list[dict]]:
    """Bind the task's output columns before sampling or reading its cache."""
    keys = set()
    for field in labels:
        key = canonical_data_key(field.key, atomic=field.atomic)
        keys.add(_ATOMIC_LABELS.get(key, key) if field.atomic else key)

    @cache
    def sample() -> list[dict]:
        return make_stat_input(data, nbatches, filter_enabled, include_undeclared=False)

    sample.label_keys = frozenset(keys)
    return sample


def _labeled_outputs(batch: dict, keys: set[str] | frozenset[str]) -> frozenset[str]:
    """Identify outputs with at least one global or atomic observation."""
    return frozenset(
        key
        for key in keys
        if np.any(batch.get("find_" + key, False))
        or np.any(batch.get("find_atom_" + key, False))
    )


def _supplemental_rows(
    draws: Iterator[dict],
    pending: set[str],
) -> Callable[[frozenset[str]], OutputRows]:
    """Retain the first available batch of each missing output on demand.

    A fit can request a subset of the missing outputs. Retain every other
    missing label encountered on the way so request order does not affect
    which observations are used. The input sample remains unchanged.
    """
    rows: OutputRows = []

    def supplement(keys: frozenset[str]) -> OutputRows:
        if not keys.isdisjoint(pending):
            for batch in map(_stat_labels, draws):
                found = _labeled_outputs(batch, pending)
                if not found:
                    continue
                for row in _stat_groups(batch):
                    if fields := _labeled_outputs(row, found):
                        rows.append((row, fields))
                pending.difference_update(found)
                if keys.isdisjoint(pending):
                    break
            else:
                pending.clear()
        return [(row, fields & keys) for row, fields in rows if fields & keys]

    return supplement


def make_stat_input(
    data: Any,
    nbatches: int,
    min_pair_dist: float = 0.0,
    *,
    one_pass: bool = False,
    include_undeclared: bool = True,
) -> list[dict]:
    """Collect a bounded sample of each system in stored frame order.

    The source supplies one finite stream per system and atom count,
    including any explicit frame copies and the final partial batch.
    Training probabilities, shuffle and prefetch state do not participate.
    Each selected frame has unit weight. Label availability determines how
    frames are packed after selection and never increases a system's quota.

    Parameters
    ----------
    data
        Reader providing independent streams via ``iter_stat_batches``.
    nbatches
        Maximum number of nonempty batches selected per stream.
    min_pair_dist
        Positive values enable the registered per-source pair filter.
        A batch with no retained frames does not count toward the limit.
    one_pass
        Restrict bias calibration to the selected batches. A limit of zero
        then includes all batches. Otherwise, a declared output missing
        from the sample can use its first labeled batch in the unread tail
        without changing the weights of any other input or output.
    include_undeclared
        Include observed labels beyond the registered requirements for
        direct dataset queries. Training tasks use only registered labels.
    """
    rows = []
    tails = []
    limit = None if one_pass and nbatches == 0 else nbatches
    for index in range(data.get_stat_nsystems()):
        stream = _stat_batches(data, index, min_pair_dist > 0, include_undeclared)
        batches = list(islice(stream, limit))
        if not batches:
            log.info("Skipping statistical system %d with no selected frames.", index)
            continue
        rows.extend(map(_stat_labels, _pack_stat_batches(batches)))
        if not one_pass and len(batches) == limit:
            tails.append(stream)

    if min_pair_dist > 0 and not rows:
        raise RuntimeError(
            "No sampled frame keeps every atom pair beyond the filter radius; "
            "lower that radius or clean the dataset."
        )
    if not tails:
        return rows

    fields = {
        key.removeprefix("find_")
        for row in rows
        for key, value in row.items()
        if key.startswith("find_") and not value
    }
    # A global and an atomic label are alternative observations of one output.
    pending = fields | {field.removeprefix("atom_") for field in fields}
    for row in rows:
        if not pending:
            break
        pending.difference_update(_labeled_outputs(row, pending))
    if not pending:
        return rows
    return StatSample(rows, _supplemental_rows(chain.from_iterable(tails), pending))
