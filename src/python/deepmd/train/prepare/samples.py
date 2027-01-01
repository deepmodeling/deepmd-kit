# SPDX-License-Identifier: LGPL-3.0-or-later
"""Finite statistical samples and independent coverage of sparse labels."""

import logging
from collections import (
    defaultdict,
)
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
)
from functools import (
    partial,
)
from itertools import (
    chain,
    islice,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.reading.batch import (
    DataBatch,
    FrameSelection,
)
from deepmd.data.reading.columns import (
    canonical_data_key,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.dpmodel.stats.samples import (
    OutputRows,
    StatBatch,
    StatSample,
    StatSampler,
)
from deepmd.train.sampling.delivery.batch import (
    normalize_training_batch,
    select_frames,
)
from deepmd.train.sampling.delivery.fields import (
    restore_frame_labels,
)

log = logging.getLogger(__name__)

# Atomic energy observations use the dataset name atom_ener and the model
# output name atom_energy. Other atomic labels already follow atom_<output>.
_ATOMIC_LABELS = {"atom_ener": "atom_energy"}


def atomic_stat_label(key: str) -> str:
    """Return the dataset's atomic observation name for a model output."""
    target = f"atom_{key}"
    return next((src for src, dst in _ATOMIC_LABELS.items() if dst == target), target)


def _stat_batches(data: Any, sys_idx: int, filter_enabled: bool) -> Iterator[DataBatch]:
    """Apply the training filter before inspecting label availability."""
    for raw in data.iter_stat_batches(sys_idx):
        batch = normalize_training_batch(raw, filter_enabled=filter_enabled)
        if batch is None:
            continue
        mask = batch.pop("frame_mask", None)
        if mask is not None and not mask.all():
            if not mask.any():
                continue
            batch = select_frames(batch, mask)
        yield batch


def _stat_labels(row: DataBatch) -> DataBatch:
    """Expose atomic energies under the model output name after packing.

    The energy loss reads atom_ener. Keep the source name for tasks that
    fit a frame property of that name and share the packed observation.
    """
    restore_frame_labels(row)
    for source, target in _ATOMIC_LABELS.items():
        if source in row and target not in row:
            row[target] = row[source]
            row[f"find_{target}"] = row[f"find_{source}"]
    return row


def _stat_groups(batch: DataBatch) -> Iterator[DataBatch]:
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


def _pack_stat_batches(batches: list[DataBatch]) -> Iterator[DataBatch]:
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
        columns = {
            key: np.concatenate([sample[key] for sample in samples], axis=0)
            if isinstance(value, np.ndarray)
            else value
            for key, value in samples[0].items()
        }
        # Each statistics stream belongs to one native source occurrence.
        selection = samples[0].selection
        if selection is not None:
            selection = FrameSelection(
                selection.source_index,
                np.concatenate([row.selection.frame_indices for row in samples]),
            )
        yield DataBatch(columns, selection=selection)


def _calibration_batch(
    row: DataBatch, describe_frame: Callable[[FrameSelection, int], str]
) -> dict:
    """Keep the original row lookup independent of the model's input columns."""
    if row.selection is None:
        return row
    return StatBatch(row, partial(describe_frame, row.selection))


def make_stat_sampler(
    data: Any,
    nbatches: int,
    *,
    filter_enabled: bool = False,
    labels: list[DataRequirementItem],
    describe_frame: Callable[[FrameSelection, int], str] | None = None,
) -> StatSampler:
    """Bind the task's output columns before sampling or reading its cache."""
    keys = set()
    outputs = set()
    for field in labels:
        key = canonical_data_key(field.source or field.key, atomic=field.atomic)
        if field.atomic:
            key = _ATOMIC_LABELS.get(key, key)
        keys.add(key)
        outputs.add(key.removeprefix("atom_") if field.atomic else key)

    def sample() -> list[dict]:
        return make_stat_input(
            data,
            nbatches,
            filter_enabled=filter_enabled,
            outputs=outputs,
            describe_frame=describe_frame,
        )

    return StatSampler(sample, label_keys=frozenset(keys))


def _labeled_outputs(batch: dict, keys: set[str] | frozenset[str]) -> frozenset[str]:
    """Identify outputs with at least one global or atomic observation."""
    return frozenset(
        key
        for key in keys
        if np.any(batch.get("find_" + key, False))
        or np.any(batch.get("find_atom_" + key, False))
    )


def _supplemental_rows(
    draws: Iterator[DataBatch],
    pending: set[str],
    describe_frame: Callable[[FrameSelection, int], str],
) -> Callable[[frozenset[str], Callable[[dict], bool]], OutputRows]:
    """Retain the first available batch of each missing output on demand.

    A fit can request a subset of the missing outputs. Retain every other
    missing label encountered on the way so request order does not affect
    which observations are used. The input sample remains unchanged.
    """
    rows: OutputRows = []

    def supplement(
        keys: frozenset[str], eligible: Callable[[dict], bool]
    ) -> OutputRows:
        if not keys.isdisjoint(pending):
            for batch in map(_stat_labels, draws):
                found = _labeled_outputs(batch, pending)
                if not found:
                    continue
                # All availability groups in the same logical batch carry
                # the same sampling weight, even when a label occurs twice.
                for row in _stat_groups(batch):
                    fields = _labeled_outputs(row, found)
                    if fields and eligible(row):
                        rows.append((_calibration_batch(row, describe_frame), fields))
                        pending.difference_update(fields)
                if keys.isdisjoint(pending):
                    break
            else:
                pending.clear()
        return [(row, fields & keys) for row, fields in rows if fields & keys]

    return supplement


def make_stat_input(
    data: Any,
    nbatches: int | None,
    *,
    filter_enabled: bool = False,
    outputs: Iterable[str] = (),
    describe_frame: Callable[[FrameSelection, int], str] | None = None,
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
        Maximum number of nonempty batches per stream, or None for a full pass.
    filter_enabled
        Apply the registered per-source pair filter.
        A batch with no retained frames does not count toward the limit.
    outputs
        Each declared output missing from the sample can use its first
        labeled batch in the unread tail without changing any other weight.
        Without a declaration, only the selected batches contribute.
    describe_frame
        Locate a failed sample row in its original task and source.
    """
    if describe_frame is None:
        dataset = getattr(data, "owned_dataset", None)
        paths = dataset.paths if dataset is not None else ()
        describe_frame = partial(FrameSelection.describe, paths=paths)
    rows = []
    tails = []
    pending = set(outputs)
    for index in range(data.get_stat_nsystems()):
        stream = _stat_batches(data, index, filter_enabled)
        batches = list(islice(stream, nbatches))
        if not batches:
            log.info("Skipping statistical system %d with no selected frames.", index)
            continue
        for row in map(_stat_labels, _pack_stat_batches(batches)):
            rows.append(_calibration_batch(row, describe_frame))
        if pending and len(batches) == nbatches:
            tails.append(stream)

    if filter_enabled and not rows:
        raise RuntimeError("No sampled frames passed the minimum pair distance filter.")
    if not tails:
        return rows

    return StatSample(
        rows, _supplemental_rows(chain.from_iterable(tails), pending, describe_frame)
    )
