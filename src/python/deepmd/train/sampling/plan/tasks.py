# SPDX-License-Identifier: LGPL-3.0-or-later
"""Task probabilities and selection in declaration order."""

from __future__ import (
    annotations,
)

import logging
from bisect import (
    bisect_right,
)
from collections.abc import (
    Callable,
    Mapping,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

if TYPE_CHECKING:
    from deepmd.train.session.tasks import (
        TrainingTask,
    )

log = logging.getLogger(__name__)


def task_probabilities(
    tasks: Mapping[str, TrainingTask],
    probabilities: Mapping[str, float] | None,
    policy: str,
    lengths: tuple[int, ...] | None,
    *,
    rank: int,
) -> np.ndarray:
    """Normalize the fixed-budget weights in the sampler's task order."""
    if probabilities:
        weights = np.asarray([probabilities[key] for key in tasks], dtype=np.float64)
    elif policy == "epoch_length":
        weights = np.asarray(lengths, dtype=np.float64)
    else:
        if rank == 0:
            log.info(
                "training.model_prob is not set or empty, defaulting to the "
                "native data size per task (NPY systems or LMDB frames)."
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
    return weights / total


def bind_task_selection(
    tasks: Mapping[str, TrainingTask],
    probabilities: np.ndarray | None,
    rng: np.random.Generator,
    *,
    saved: Mapping[str, float] | None = None,
) -> Callable[[], TrainingTask]:
    """Bind the task order and the restored random stream for this run."""
    choices = tuple(tasks.values())
    if not choices:
        raise ValueError("At least one training task is required.")
    if len(choices) == 1:
        task = choices[0]
        return lambda: task

    assert probabilities is not None
    if saved is not None:
        if not isinstance(saved, Mapping) or tuple(saved) != tuple(tasks):
            raise ValueError(
                "The task order changed. Set training.reset_data_progress=true "
                "to restart sampling."
            )
        stored = np.asarray(list(saved.values()), dtype=np.float64)
        if stored.shape != probabilities.shape or not np.allclose(
            stored, probabilities, rtol=1e-12, atol=0
        ):
            raise ValueError(
                "Task probabilities changed. Set training.reset_data_progress=true "
                "to restart sampling."
            )
        # Rounding on another host must not move a sample across a threshold.
        probabilities = stored
    for choice, probability in zip(choices, probabilities, strict=True):
        choice.probability = float(probability)
    # Match Generator.choice's normalization and right-open intervals,
    # including zero-weight tasks, without rebuilding the CDF on every draw.
    cumulative = np.cumsum(probabilities / probabilities.sum())
    thresholds = (cumulative / cumulative[-1]).tolist()

    def select() -> TrainingTask:
        return choices[bisect_right(thresholds, rng.random())]

    return select
