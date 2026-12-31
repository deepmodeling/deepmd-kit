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
    Real,
)
from typing import (
    Any,
)

MODEL_PROB_POLICIES = ("native_size", "epoch_length")
DEFAULT_MODEL_PROB_POLICY = MODEL_PROB_POLICIES[0]
TASK_SAMPLING_MODES = ("synchronized", "independent")
DEFAULT_FULL_VAL_START = 0.5


def is_finite_number(value: object) -> bool:
    """Check numerical configuration values without treating flags as coefficients."""
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    )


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


def training_budget(
    training: Mapping[str, Any], *, multi_task: bool, tasks: Collection[str]
) -> str:
    """Select the budget field without reading data or computing probabilities.

    A named task uses per-task budgets even when it is the only task.
    Empty per-task mappings represent omitted options.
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
    epochs = training.get(field)
    has_epochs = bool(epochs) if multi_task else epochs is not None
    has_steps = training.get("numb_steps") is not None
    if has_steps and has_epochs:
        raise ValueError(
            f"training.numb_steps and training.{field} are mutually exclusive."
        )
    if not has_steps and not has_epochs:
        raise ValueError(f"Either training.numb_steps or training.{field} must be set.")

    if multi_task:
        weights = training.get("model_prob")
        if has_epochs and weights:
            raise ValueError(
                "training.num_epoch_dict and training.model_prob are mutually exclusive."
            )
        if has_epochs:
            check_task_names(tasks, "training.num_epoch_dict", epochs)
        if weights:
            check_task_names(tasks, "training.model_prob", weights)
    return field if has_epochs else "numb_steps"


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
