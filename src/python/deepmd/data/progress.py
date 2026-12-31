# SPDX-License-Identifier: LGPL-3.0-or-later
"""Checkpoints of the next training batches.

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

from deepmd import (
    sampling_rng,
)

DATA_PROGRESS_CHECKPOINT_KEY = "data_progress"
DATA_PROGRESS_VERSION = 1


def collect_training_data_progress(
    training_data_by_task: Mapping[str, Any],
) -> dict[str, Any]:
    """Collect every training cursor and the shared data-source RNG."""
    return {
        "version": DATA_PROGRESS_VERSION,
        "tasks": {
            key: data.state_dict() for key, data in training_data_by_task.items()
        },
        "rng": sampling_rng.get_state(),
    }


def _saved_sources(
    training_data_by_task: Mapping[str, Any],
    progress: Mapping[str, Any],
) -> Iterator[tuple[Any, Any]]:
    """Match saved entries to the same set of stateful training sources."""
    if progress.get("version") != DATA_PROGRESS_VERSION:
        raise ValueError(
            f"Expected data-progress checkpoint version {DATA_PROGRESS_VERSION}, "
            f"got {progress.get('version')!r}."
        )
    tasks = progress.get("tasks")
    if not isinstance(tasks, Mapping):
        raise ValueError("data-progress 'tasks' must be a mapping.")
    if set(tasks) != set(training_data_by_task):
        missing = sorted(training_data_by_task.keys() - tasks.keys())
        extra = sorted(tasks.keys() - training_data_by_task.keys())
        raise ValueError(
            "Training tasks differ from the saved data sources. "
            f"The checkpoint lacks {missing} and contains additional tasks {extra}."
        )
    try:
        sampling_rng.numpy_state(progress["rng"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid or missing data selection RNG state.") from error
    for key, data in training_data_by_task.items():
        yield data, tasks[key]


def prepare_training_data_schedule(
    training_data_by_task: Mapping[str, Any],
    progress: Mapping[str, Any],
) -> None:
    """Reconstruct the first pass used to determine steps and task weights.

    A pass can change length with the shuffle. The original sampling rules
    apply to epoch zero, irrespective of the checkpoint's consumed position.
    """
    for data, state in _saved_sources(training_data_by_task, progress):
        data.prepare_initial_epoch(state)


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
    sampling_rng.set_state(progress["rng"])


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
