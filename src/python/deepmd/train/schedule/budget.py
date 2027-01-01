# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training budgets and task probabilities in the order of the live tasks."""

from __future__ import (
    annotations,
)

import logging
import math
import sys
from dataclasses import (
    dataclass,
)
from fractions import (
    Fraction,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.train.options.training import (
    DEFAULT_MODEL_PROB_POLICY,
    training_budget,
)
from deepmd.train.sampling.plan.tasks import (
    task_probabilities,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
        Sequence,
    )

    from deepmd.train.session.tasks import (
        TrainingTask,
    )

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StepSchedule:
    """Number of training batches and optional probabilities in task order."""

    num_steps: int
    model_prob: np.ndarray | None = None
    epoch_lengths: tuple[int, ...] | None = None


def _epoch_lengths(
    tasks: Mapping[str, TrainingTask],
    world_size: int,
    broadcast: Callable[[list[int]], Sequence[int]] | None,
) -> list[int]:
    """Resolve rank-local workloads and use the chief's integer lengths.

    Each reader accounts for its own distributed padding. Replicated readers
    divide their global workload across ranks. Rounding near integer boundaries
    can vary across hosts, so every rank must adopt the same schedule.
    """
    lengths = []
    for task in tasks.values():
        data = task.training_data
        lengths.append(
            compute_total_numb_batch(
                data.get_epoch_batch_counts(world_size), data.epoch_shares
            )
        )
    if broadcast is not None:
        lengths = list(broadcast(lengths))
    for key, length in zip(tasks, lengths, strict=True):
        if length <= 0:
            raise ValueError(
                f"Number of training batches per epoch must be positive for "
                f"task '{key}', got {length}."
            )
    return lengths


def resolve_step_schedule(
    training_params: Mapping[str, Any],
    *,
    multi_task: bool,
    tasks: Mapping[str, TrainingTask],
    world_size: int = 1,
    broadcast: Callable[[list[int]], Sequence[int]] | None = None,
    rank: int = 0,
    saved: Mapping[str, Any] | None = None,
) -> StepSchedule:
    """Resolve a fixed step budget or a target number of passes over each reader.

    A named task collection uses the per-task options even if it contains
    only one task. Epoch budgets weight each task by its unrounded target
    steps. Only the combined budget rounds up. Explicit probabilities for
    a fixed budget bypass reader size and epoch length calculations.
    """
    field = training_budget(training_params, multi_task=multi_task, tasks=tasks)
    policy = training_params.get("model_prob_policy", DEFAULT_MODEL_PROB_POLICY)
    probabilities = training_params.get("model_prob")
    needs_lengths = field != "numb_steps" or (
        multi_task and not probabilities and policy == "epoch_length"
    )
    lengths = None
    if saved is not None:
        lengths = saved["epoch_lengths"]
        if lengths is not None and (
            not isinstance(lengths, tuple)
            or len(lengths) != len(tasks)
            or any(type(value) is not int or value < 1 for value in lengths)
        ):
            raise ValueError("Invalid checkpoint epoch lengths for the training tasks.")
    if needs_lengths and lengths is None:
        if saved is not None:
            raise ValueError("Missing checkpoint epoch lengths for the training tasks.")
        lengths = tuple(_epoch_lengths(tasks, world_size, broadcast))
    if field != "numb_steps":
        epochs = training_params[field]
        assert lengths is not None
        # Preserve decimal input through the only rounding operation. In
        # binary floating point, 100 * 0.14 is just above the integer 14.
        targets = [
            length * Fraction(str(epochs[key] if multi_task else epochs))
            for key, length in zip(tasks, lengths, strict=True)
        ]
        total = sum(targets)
        if total > sys.float_info.max:
            raise ValueError("Training step count must be finite and positive.")
        steps = math.ceil(total)
        if rank == 0:
            log.info(
                "Computed num_steps=%d from %s=%s and epoch lengths %s.",
                steps,
                field,
                epochs,
                lengths,
            )
        return StepSchedule(
            steps,
            np.array([float(target / total) for target in targets])
            if multi_task
            else None,
            lengths,
        )

    steps = int(training_params[field])
    if not multi_task:
        return StepSchedule(steps, epoch_lengths=lengths)

    return StepSchedule(
        steps,
        task_probabilities(tasks, probabilities, policy, lengths, rank=rank),
        lengths,
    )


def compute_total_numb_batch(
    numb_batches: Sequence[int | Fraction],
    sampler_weights: Sequence[Fraction],
) -> int:
    """Round the maximum per-source coverage up once, ignoring zero shares."""
    return math.ceil(
        max(
            Fraction(count) / share
            for count, share in zip(numb_batches, sampler_weights, strict=True)
            if share
        )
    )
