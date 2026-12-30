# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training budgets and task probabilities in the order of the live tasks."""

from __future__ import (
    annotations,
)

import logging
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.loggers import (
    is_node_main_process,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
        Sequence,
    )

    from deepmd.train.tasks import (
        TrainingTask,
    )

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StepSchedule:
    """Number of training batches and optional probabilities in task order."""

    num_steps: int
    model_prob: np.ndarray | None = None


def _task_values(
    keys: Sequence[str], field: str, values: Mapping[str, float]
) -> np.ndarray:
    """Align a per-task option to the order used by the sampler."""
    missing = [key for key in keys if key not in values]
    if missing:
        raise ValueError(f"training.{field} must specify all tasks, missing {missing}")
    return np.asarray([values[key] for key in keys], dtype=np.float64)


def _epoch_lengths(
    keys: Sequence[str],
    epoch_length: Callable[[str], int],
    broadcast: Callable[[list[int]], Sequence[int]] | None,
) -> np.ndarray:
    """Use the chief's lengths so every rank enters the same collectives."""
    lengths = [int(epoch_length(key)) for key in keys]
    if broadcast is not None:
        lengths = list(broadcast(lengths))
    for key, length in zip(keys, lengths, strict=True):
        if length <= 0:
            raise ValueError(
                f"Number of training batches per epoch must be positive for "
                f"task '{key}', got {length}."
            )
    return np.asarray(lengths, dtype=np.float64)


def resolve_step_schedule(
    training_params: Mapping[str, Any],
    *,
    multi_task: bool,
    tasks: Mapping[str, TrainingTask],
    epoch_length: Callable[[str], int],
    broadcast: Callable[[list[int]], Sequence[int]] | None = None,
    rank: int = 0,
) -> StepSchedule:
    """Resolve a fixed step budget or a target number of passes over each reader.

    A named task collection uses the per-task options even if it contains
    only one task. Epoch budgets weight each task by its unrounded target
    steps. Only the combined budget rounds up. Explicit probabilities for
    a fixed budget bypass reader size and epoch length calculations.
    """
    keys = list(tasks)
    policy = training_params.get("model_prob_policy", "native_size")
    if policy not in ("native_size", "epoch_length"):
        raise ValueError(
            "training.model_prob_policy must be native_size or epoch_length"
        )
    if "model_prob_policy" in training_params and (not multi_task or len(keys) < 2):
        raise ValueError("training.model_prob_policy requires at least two tasks")

    steps = training_params.get("numb_steps")
    field = "num_epoch_dict" if multi_task else "numb_epoch"
    epochs = training_params.get(field)
    if multi_task and not epochs:
        epochs = None
    if steps is not None and epochs is not None:
        raise ValueError(
            f"training.numb_steps and training.{field} are mutually exclusive."
        )
    if steps is None and epochs is None:
        raise ValueError(f"Either training.numb_steps or training.{field} must be set.")

    if epochs is not None:
        targets = (
            _task_values(keys, field, epochs)
            if multi_task
            else np.asarray([epochs], dtype=np.float64)
        )
        if not np.isfinite(targets).all() or np.any(targets <= 0.0):
            raise ValueError(f"training.{field} must be finite and positive.")
        lengths = _epoch_lengths(keys, epoch_length, broadcast)
        with np.errstate(over="ignore"):
            weights = targets * lengths
            total = weights.sum()
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("Training step count must be finite and positive.")
        steps = int(np.ceil(total))
        if is_node_main_process(rank):
            log.info(
                "Computed num_steps=%d from %s=%s and epoch lengths %s.",
                steps,
                field,
                epochs,
                lengths,
            )
        return StepSchedule(steps, weights / total if multi_task else None)

    if not multi_task:
        return StepSchedule(int(steps))

    probabilities = training_params.get("model_prob")
    if probabilities:
        weights = _task_values(keys, "model_prob", probabilities)
    elif policy == "epoch_length":
        weights = _epoch_lengths(keys, epoch_length, broadcast)
    else:
        if is_node_main_process(rank):
            log.info(
                "training.model_prob is not set or empty, defaulting to the "
                "native data size per task (NumPy/HDF5 systems or LMDB frames)."
            )
        weights = np.asarray(
            [task.training_data.get_model_sampling_size() for task in tasks.values()],
            dtype=np.float64,
        )
    with np.errstate(over="ignore"):
        total = weights.sum()
    if not np.isfinite(total) or np.any(weights < 0.0) or total <= 0.0:
        raise ValueError(
            "Task weights must be non-negative with a finite, positive sum."
        )
    return StepSchedule(int(steps), weights / total)
