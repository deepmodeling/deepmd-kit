# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training tasks, scheduling, metrics and checkpoint management."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

from deepmd.data.progress import (
    DATA_PROGRESS_CHECKPOINT_KEY,
    collect_training_data_progress,
    preserve_training_data_progress,
    restore_training_data_progress,
)

from .bias import (
    change_model_out_bias,
    change_model_out_bias_by_task,
)
from .curve import (
    LearningCurveWriter,
    TrainStepResult,
)
from .data import (
    DEFAULT_TASK_KEY,
    TrainingTask,
    TrainingTaskConfig,
    iter_training_task_configs,
    print_data_summaries,
)
from .metrics import (
    TrainingMetricAccumulator,
    ValidationMetricAccumulator,
)
from .schedule import (
    StepSchedule,
    resolve_step_schedule,
)
from .sharding import (
    ShardingPolicy,
)
from .storage import (
    CheckpointStore,
    build_checkpoint_stores,
    resolve_keep_ckpt_count,
)
from .timing import (
    DisplayInterval,
    TrainingTimer,
)

if TYPE_CHECKING:
    import torch

__all__ = [
    "DATA_PROGRESS_CHECKPOINT_KEY",
    "DEFAULT_TASK_KEY",
    "CheckpointStore",
    "DisplayInterval",
    "LearningCurveWriter",
    "ShardingPolicy",
    "StepSchedule",
    "TrainStepResult",
    "TrainingMetricAccumulator",
    "TrainingTask",
    "TrainingTaskConfig",
    "TrainingTimer",
    "ValidationMetricAccumulator",
    "build_checkpoint_stores",
    "change_model_out_bias",
    "change_model_out_bias_by_task",
    "collect_training_data_progress",
    "count_parameters",
    "iter_training_task_configs",
    "preserve_training_data_progress",
    "print_data_summaries",
    "resolve_keep_ckpt_count",
    "resolve_step_schedule",
    "restore_training_data_progress",
]


def count_parameters(module: torch.nn.Module) -> tuple[int, int]:
    """
    Count the parameters of a module.

    Parameters
    ----------
    module : torch.nn.Module
        The module to inspect.

    Returns
    -------
    tuple[int, int]
        The number of trainable parameters and the total number of parameters.
    """
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total
