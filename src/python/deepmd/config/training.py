# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training options shared by input normalization and trainer construction."""

import math
from collections.abc import (
    Collection,
    Mapping,
)
from fractions import (
    Fraction,
)
from numbers import (
    Integral,
)
from typing import (
    Any,
)

from deepmd.numeric import (
    is_finite_number,
)

STEP_ALIASES = ("stop_batch", "num_step", "num_steps", "numb_step")
EPOCH_ALIASES = ("num_epochs", "num_epoch", "numb_epochs")
MODEL_PROB_POLICIES = ("native_size", "epoch_length")
DEFAULT_MODEL_PROB_POLICY = MODEL_PROB_POLICIES[0]
TASK_SAMPLING_MODES = ("synchronized", "independent")
DEFAULT_FULL_VAL_START = 0.5
ZERO_STAGES = (0, 1, 2, 3)


def require_learning_rate(config: Mapping[str, Any]) -> None:
    """Require a starting rate for training, including runs without warmup."""
    options = config.get("learning_rate")
    if not isinstance(options, Mapping) or options.get("start_lr") is None:
        raise ValueError(
            "Set learning_rate.start_lr to the learning rate after warmup."
        )


def check_task_names(
    tasks: Collection[str], field: str, values: Mapping[str, Any]
) -> None:
    """Match task names without imposing a common dictionary order."""
    if not isinstance(values, Mapping):
        raise ValueError(f"{field} must be a mapping keyed by task name.")
    missing = [key for key in tasks if key not in values]
    if missing:
        raise ValueError(f"{field} must specify all tasks, missing {missing}.")
    unknown = [key for key in values if key not in tasks]
    if unknown:
        raise ValueError(f"{field} contains unknown tasks {unknown}.")


def validate_task_choices(training: Mapping[str, Any], num_tasks: int) -> None:
    """Explicit task selection options require a choice between tasks."""
    if num_tasks < 2:
        for name in ("task_sampling", "model_prob_policy"):
            if name in training:
                raise ValueError(f"training.{name} requires at least two tasks.")


def task_sampling_mode(training: Mapping[str, Any], num_tasks: int) -> str:
    """Choose the random stream used to draw tasks on each process."""
    validate_task_choices(training, num_tasks)
    mode = training.get("task_sampling", "synchronized")
    if mode not in TASK_SAMPLING_MODES:
        raise ValueError("training.task_sampling must be synchronized or independent.")
    return mode


def _task_budget(
    training: Mapping[str, Any], key: str, tasks: Collection[str]
) -> Mapping[str, Any] | None:
    """An empty mapping requests the same defaults as an omitted option."""
    values = training.get(key)
    if values is None or (isinstance(values, Mapping) and not values):
        return None
    check_task_names(tasks, f"training.{key}", values)
    return values


def training_budget(
    training: Mapping[str, Any], *, multi_task: bool, tasks: Collection[str]
) -> str:
    """Validate the budget before aligning task values with the sampling order.

    A named task uses per-task budgets even when it is the only task.
    Each budget must be a scalar. A length-one sequence would broadcast
    against every task's epoch length when computing target steps.
    """
    validate_task_choices(training, len(tasks) if multi_task else 1)
    policy = training.get("model_prob_policy", DEFAULT_MODEL_PROB_POLICY)
    if policy not in MODEL_PROB_POLICIES:
        raise ValueError(
            "training.model_prob_policy must be native_size or epoch_length."
        )

    field = "num_epoch_dict" if multi_task else "numb_epoch"
    if multi_task and training.get("numb_epoch") is not None:
        raise ValueError("Use training.num_epoch_dict for named tasks.")
    epochs = _task_budget(training, field, tasks) if multi_task else training.get(field)
    steps = training.get("numb_steps")
    if steps is not None and epochs is not None:
        raise ValueError(
            f"training.numb_steps and training.{field} are mutually exclusive."
        )
    if steps is None and epochs is None:
        raise ValueError(f"Either training.numb_steps or training.{field} must be set.")
    if steps is not None and (
        not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 0
    ):
        raise ValueError("training.numb_steps must be a non-negative integer.")

    weights = _task_budget(training, "model_prob", tasks) if multi_task else None
    if epochs is not None:
        if weights is not None:
            raise ValueError(
                "training.num_epoch_dict and training.model_prob are mutually exclusive."
            )
        for key, value in epochs.items() if multi_task else ((None, epochs),):
            if not is_finite_number(value) or value <= 0:
                name = f"{field}.{key}" if multi_task else field
                raise ValueError(f"training.{name} must be finite and positive.")
        return field
    if weights is not None:
        for key, value in weights.items():
            if not is_finite_number(value) or value < 0:
                raise ValueError(
                    f"training.model_prob.{key} must be finite and non-negative."
                )
        total = sum(map(float, weights.values()))
        if not math.isfinite(total) or total <= 0:
            raise ValueError("training.model_prob must have a finite, positive sum.")
    return "numb_steps"


def validate_zero_stage(stage: int) -> None:
    """Validate the requested ZeRO stage before resolving the process count."""
    if (
        isinstance(stage, bool)
        or not isinstance(stage, Integral)
        or stage not in ZERO_STAGES
    ):
        raise ValueError(f"training.zero_stage must be 0, 1, 2, or 3, got {stage!r}")


def tensorboard_frequency(training: Mapping[str, Any]) -> int:
    """Resolve the write interval before opening a TensorBoard writer."""
    interval = training.get("tensorboard_freq", 1)
    if training.get("tensorboard") and (
        isinstance(interval, bool) or not isinstance(interval, Integral) or interval < 1
    ):
        raise ValueError("training.tensorboard_freq must be a positive integer")
    return interval


def validate_ema_stage(zero_stage: int, *, enable_ema: bool) -> None:
    """Check whether the given stage permits an averaged model."""
    if enable_ema and zero_stage >= 2:
        raise ValueError("training.enable_ema requires training.zero_stage < 2.")


def full_validation_modes(
    validating: Mapping[str, Any], *, enable_ema: bool
) -> tuple[bool, bool]:
    """Return the active validation modes for live and averaged parameters."""
    if float(validating.get("full_val_start", DEFAULT_FULL_VAL_START)) == 1.0:
        return False, False
    return (
        bool(validating.get("full_validation")),
        enable_ema and bool(validating.get("ema_full_validation")),
    )


def validate_full_validation_task(*, multi_task: bool, zero_stage: int) -> None:
    """Check the task layout and sharding stage for either validation mode."""
    if multi_task:
        raise ValueError(
            "Full validation only supports single-task energy or spin-energy training."
        )
    if zero_stage >= 2:
        raise ValueError("Full validation requires training.zero_stage < 2.")


def fraction_steps(num_steps: int, ratio: float) -> int:
    """Round a decimal fraction of the training budget down to a whole step."""
    return int(num_steps * Fraction(str(ratio)))


def resolve_full_validation_start_step(full_val_start: float, num_steps: int) -> int:
    """Convert the start of an enabled validation schedule to a step index."""
    if full_val_start >= 1:
        return int(full_val_start)
    return fraction_steps(num_steps, full_val_start)
