# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small, backend-independent checkpoints of the next training batches.

Data sources own their cursors and deterministic sampler state. This module
adds task names and the shared data-source RNG, not decoded data or permutations.
"""

from collections.abc import (
    Iterator,
    Mapping,
)
from contextlib import (
    contextmanager,
)
from typing import (
    Any,
)

from deepmd.utils import random as dp_random

DATA_PROGRESS_CHECKPOINT_KEY = "data_progress"
DATA_PROGRESS_VERSION = 1


def _stateful_sources(training_data_by_task: Mapping[str, Any]) -> dict[str, Any]:
    """Include only sources that support both saving and restoring a cursor."""
    return {
        key: data
        for key, data in training_data_by_task.items()
        if callable(getattr(data, "state_dict", None))
        and callable(getattr(data, "load_state_dict", None))
    }


def collect_training_data_progress(
    training_data_by_task: Mapping[str, Any],
) -> dict[str, Any]:
    """Collect supported data-source cursors and the shared data-source RNG."""
    return {
        "version": DATA_PROGRESS_VERSION,
        "tasks": {
            key: data.state_dict()
            for key, data in _stateful_sources(training_data_by_task).items()
        },
        "rng": dp_random.get_state(),
    }


def _saved_sources(
    training_data_by_task: Mapping[str, Any],
    progress: Mapping[str, Any],
) -> Iterator[tuple[Any, Any]]:
    """Match saved entries to the same set of stateful training sources."""
    if progress.get("version") != DATA_PROGRESS_VERSION:
        raise ValueError("Unsupported data-progress checkpoint version.")
    tasks = progress.get("tasks")
    if not isinstance(tasks, Mapping):
        raise ValueError("data-progress 'tasks' must be a mapping.")
    supported = _stateful_sources(training_data_by_task)
    if set(tasks) != set(supported):
        raise ValueError("data-progress tasks do not match the training data sources.")
    if "rng" not in progress:
        raise ValueError("data-progress checkpoint is missing the selection RNG.")
    for key, data in supported.items():
        yield data, tasks[key]


def prepare_training_data_schedule(
    training_data_by_task: Mapping[str, Any],
    progress: Mapping[str, Any],
) -> None:
    """Reconstruct the first pass used to determine steps and task weights.

    A pass can change length with the shuffle. The original sampling rules
    apply to epoch zero, irrespective of the checkpoint's consumed position.
    Sources with a fixed workload need no preparation.
    """
    for data, state in _saved_sources(training_data_by_task, progress):
        prepare = getattr(data, "prepare_initial_epoch", None)
        if prepare is not None:
            prepare(state)


def restore_training_data_progress(
    training_data_by_task: Mapping[str, Any],
    progress: Mapping[str, Any] | None,
) -> None:
    """Restore cursors lazily; missing progress preserves legacy restarts.

    The source implementations validate their sampling configuration and must
    not read or decode data here. Restoring the shared RNG last also isolates
    it from any source-specific reconstruction.
    """
    if progress is None:
        return
    for data, state in _saved_sources(training_data_by_task, progress):
        data.load_state_dict(state)
    dp_random.set_state(progress["rng"])


@contextmanager
def preserve_training_data_progress(
    training_data_by_task: Mapping[str, Any],
) -> Iterator[None]:
    """Keep diagnostics and compilation from consuming the training stream."""
    progress = collect_training_data_progress(training_data_by_task)
    try:
        yield
    finally:
        restore_training_data_progress(training_data_by_task, progress)
