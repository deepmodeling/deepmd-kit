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

from dargs import (
    Argument,
)

from deepmd.tensors.dtypes import (
    is_finite_number,
)
from deepmd.train.options.data import (
    training_data_args,
    validation_data_args,
)
from deepmd.train.options.precision import (
    amp_argument,
)
from deepmd.train.prepare.stat_cache import (
    StatFileSpec,
)

STEP_ALIASES = ("stop_batch", "num_step", "num_steps", "numb_step")
EPOCH_ALIASES = ("num_epochs", "num_epoch", "numb_epochs")
MODEL_PROB_POLICIES = ("native_size", "epoch_length")
DEFAULT_MODEL_PROB_POLICY = MODEL_PROB_POLICIES[0]
TASK_SAMPLING_MODES = ("synchronized", "independent")
ZERO_STAGES = (0, 1)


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
        raise ValueError(f"training.zero_stage must be 0 or 1, got {stage!r}")


def fraction_steps(num_steps: int, ratio: float) -> int:
    """Round a decimal fraction of the training budget down to a whole step."""
    return int(num_steps * Fraction(str(ratio)))


def training_args(multi_task: bool = False) -> Argument:
    epoch_field = "num_epoch_dict" if multi_task else "numb_epoch"
    doc_numb_steps = (
        "Nonnegative number of training steps. Each step uses one batch per process. "
        f"Omit ``{epoch_field}`` when specifying a step count."
    )
    doc_num_epoch = (
        "Positive number of epochs for a single task. Fractional epochs are allowed. "
        "Multiply this target by the nominal number of batches per epoch on "
        "each process and round up to obtain the step count. Random sampling "
        "can repeat frames. Omit ``numb_steps`` when using this option."
    )
    doc_num_epoch_dict = (
        "Set a positive epoch target for every task in ``model.model_dict``, "
        "even if there is only one task. Fractional epochs are allowed. "
        "Multiply each target by the task's nominal batches per epoch on each "
        "process. Training samples tasks in proportion to these products and "
        "rounds their sum up once to obtain the step count. Random sampling "
        "can repeat frames. Omit ``numb_steps`` and ``model_prob``."
    )
    doc_seed = "Random seed for sampling tasks and training data."
    doc_disp_file = "Learning curve file."
    doc_disp_freq = (
        "Training steps between learning curve entries. Values below one "
        "disable periodic entries."
    )
    doc_save_freq = (
        "Training steps between checkpoints. Values below one disable periodic "
        "saves. Training always saves the final step."
    )
    doc_save_ckpt = "Checkpoint path prefix."
    doc_reset_data_progress = (
        "On ``--restart``, reset the data position and the random selection of tasks "
        "and systems. Restore the model, optimizer, learning rate schedule and step. "
        "Use this when moving data or changing data settings. Batches may repeat "
        "and the original sampling order is lost. By default, saved data locations "
        "must match. This option has no effect on fresh training, initialization, "
        "fine-tuning or restarts without saved data progress."
    )
    doc_save_dir = (
        "Directory for numbered training and EMA checkpoints. It defaults to "
        "the directory containing ``save_ckpt``. Missing directories are created "
        "automatically. The latest checkpoint links and the ``checkpoint`` "
        "pointer file remain beside ``save_ckpt``."
    )
    doc_max_ckpt_keep = (
        "Keep this many recent training checkpoints. A value below 1 keeps all of them."
    )
    doc_ckpt_keep_ratio = (
        "Keep the most recent fraction of scheduled checkpoints, rounded up "
        "to at least one. Count the final step once. Use a fraction strictly "
        "between 0 and 1. Overrides ``max_ckpt_keep`` and ``ema_ckpt_keep``."
    )
    doc_enable_ema = (
        "Maintain an exponential moving average (EMA) of model parameters and "
        "save periodic EMA checkpoints with an ``_ema`` suffix in the prefix."
    )
    doc_ema_decay = (
        "Decay factor for the moving average of each parameter, "
        "``ema = ema_decay * ema + (1 - ema_decay) * param``."
    )
    doc_ema_ckpt_keep = (
        "Number of recent EMA checkpoints to keep. Specify a positive value "
        "or omit it to inherit ``max_ckpt_keep``."
    )
    doc_change_bias_after_training = (
        "After the final step, fit an output bias correction by least squares "
        "to the training residuals. The EMA checkpoint uses the bias fitted "
        "to the live model."
    )
    doc_disp_training = (
        "Report training metrics, write the learning curve and run sampled "
        "validation when available. Full validation has a separate schedule."
    )
    doc_time_training = (
        "Show the estimated finish time and report average step time when "
        "available. Each displayed interval includes its elapsed time even "
        "when this option is off."
    )
    doc_disp_avg = (
        "Display the arithmetic mean of per-step training metrics within each "
        "display interval, separately for each task. Tasks with no training "
        "steps in an interval display NaN. Validation metrics are evaluated "
        "at the display step, not averaged over training steps."
    )
    capture_window = (
        " Record steps 17 to 19, or the last three available steps for shorter runs."
    )
    doc_profiling = "Export a Chrome JSON trace." + capture_window
    doc_profiling_file = "Output file for the Chrome JSON trace."
    doc_enable_profiler = (
        "Write profiler data under `tensorboard_log_dir`." + capture_window
    )
    doc_tensorboard = (
        "Write training and sampled validation results to TensorBoard "
        "at each learning curve display."
    )
    doc_tensorboard_log_dir = "Directory for TensorBoard logs."
    doc_gradient_max_norm = "Maximum gradient norm. Set to 0 to disable clipping."
    doc_stat_file = (
        "Path to cached statistics. Use ``.h5`` or ``.hdf5`` for an HDF5 file, "
        "or a directory for NumPy arrays."
    )
    doc_stat_file_mode = (
        "``update`` creates the cache as needed and writes missing statistics. "
        "``read`` requires a complete existing cache and opens it read-only so "
        "several training processes can share one HDF5 file."
    )
    doc_model_prob = (
        "For fixed-step training, supply one nonnegative weight per task with "
        "a finite, positive sum. Training normalizes these weights. Omit "
        "``model_prob`` or use an empty mapping to follow ``model_prob_policy``."
    )
    doc_model_prob_policy = (
        "Default task weights for fixed-step training with at least two tasks. "
        "``native_size`` (default) counts NPY systems and retained LMDB "
        "frames. Grouped inputs sum these counts without applying group probabilities. "
        "``epoch_length`` weights tasks by nominal batches per epoch. "
        "Explicit ``model_prob`` weights take precedence."
    )
    doc_data_dict = (
        "Training and validation data keyed by the task names in ``model.model_dict``."
    )
    doc_task_sampling = (
        "With ``synchronized`` (default), all processes select the same task at each "
        "step. With ``independent``, each process draws its own task from the same "
        "probabilities. Set this option only when there are at least two tasks."
    )
    doc_zero_stage = (
        "ZeRO stage for distributed training with ``torchrun``. Stage 0 replicates "
        "the training state on each process. Stage 1 shards the optimizer state "
        "across processes while each keeps the complete model and gradients. "
        "Set ``change_bias_after_training`` to false when sharding. "
        "A single process always uses stage 0."
    )
    doc_neighbor_graph_method = (
        "Select the neighbor search for training and validation. Full neighborhoods "
        "include every eligible neighbor within the cutoff, as in DPA4 and DPA4C. "
        "Bounded neighborhoods cap the count.\n\n"
        "- ``auto`` uses ``nv`` for full neighborhoods on CUDA with nvalchemiops "
        "and ``dense`` for other full neighborhoods. For bounded neighborhoods, "
        "it chooses between cell lists and all-pairs search.\n"
        "- ``dense`` selects all-pairs search for every task.\n"
        "- ``nv`` requires CUDA, nvalchemiops and at least one full-neighborhood "
        "task. Bounded tasks then use ``auto``."
    )

    data_args = [
        training_data_args(),
        validation_data_args(),
        Argument(
            "stat_file",
            str,
            optional=True,
            doc=doc_stat_file,
        ),
        Argument(
            "stat_file_mode",
            str,
            optional=True,
            default=StatFileSpec.mode,
            doc=doc_stat_file_mode,
        ),
    ]
    if multi_task:
        args = [
            Argument(
                "task_sampling",
                str,
                optional=True,
                extra_check=lambda x: x in TASK_SAMPLING_MODES,
                doc=doc_task_sampling,
            ),
            Argument(
                "model_prob_policy",
                str,
                optional=True,
                extra_check=lambda x: x in MODEL_PROB_POLICIES,
                doc=doc_model_prob_policy,
            ),
            Argument(
                "model_prob",
                dict[str, float],
                optional=True,
                default={},
                doc=doc_model_prob,
            ),
            Argument(
                "num_epoch_dict",
                dict[str, float],
                optional=True,
                default={},
                doc=doc_num_epoch_dict,
            ),
            Argument("data_dict", dict, data_args, repeat=True, doc=doc_data_dict),
        ]
    else:
        args = [
            *data_args,
            Argument(
                "numb_epoch",
                [int, float],
                optional=True,
                doc=doc_num_epoch,
                alias=EPOCH_ALIASES,
            ),
        ]

    args += [
        Argument(
            "numb_steps",
            int,
            optional=True,
            doc=doc_numb_steps,
            alias=STEP_ALIASES,
        ),
        Argument(
            "acc_freq",
            int,
            optional=True,
            default=1,
            extra_check=lambda value: type(value) is int and value == 1,
            extra_check_errmsg="must be 1",
            doc="Each process contributes one batch per update attempt. Only 1 is supported.",
        ),
        Argument("seed", [int, None], optional=True, doc=doc_seed),
        Argument(
            "disp_file", str, optional=True, default="lcurve.out", doc=doc_disp_file
        ),
        Argument("disp_freq", int, optional=True, default=1000, doc=doc_disp_freq),
        Argument("save_freq", int, optional=True, default=1000, doc=doc_save_freq),
        Argument(
            "save_dir",
            [str, None],
            optional=True,
            default=None,
            doc=doc_save_dir,
        ),
        Argument(
            "save_ckpt", str, optional=True, default="model.ckpt", doc=doc_save_ckpt
        ),
        Argument(
            "reset_data_progress",
            bool,
            optional=True,
            default=False,
            doc=doc_reset_data_progress,
        ),
        Argument("max_ckpt_keep", int, optional=True, default=5, doc=doc_max_ckpt_keep),
        Argument(
            "ckpt_keep_ratio",
            [float, None],
            optional=True,
            default=None,
            doc=doc_ckpt_keep_ratio,
            extra_check=lambda x: x is None or 0.0 < x < 1.0,
            extra_check_errmsg="must be a fraction in the open interval (0, 1)",
        ),
        Argument(
            "enable_ema",
            bool,
            optional=True,
            default=False,
            doc=doc_enable_ema,
        ),
        Argument(
            "ema_decay",
            float,
            optional=True,
            default=0.999,
            doc=doc_ema_decay,
            extra_check=lambda x: is_finite_number(x) and 0.0 <= x < 1.0,
            extra_check_errmsg="must be greater than or equal to 0 and less than 1",
        ),
        Argument(
            "ema_ckpt_keep",
            [int, None],
            optional=True,
            default=None,
            doc=doc_ema_ckpt_keep,
            extra_check=lambda x: x is None or (type(x) is int and x > 0),
            extra_check_errmsg="must be greater than 0",
        ),
        Argument(
            "change_bias_after_training",
            bool,
            optional=True,
            default=False,
            doc=doc_change_bias_after_training,
        ),
        Argument(
            "disp_training", bool, optional=True, default=True, doc=doc_disp_training
        ),
        Argument(
            "time_training", bool, optional=True, default=True, doc=doc_time_training
        ),
        Argument(
            "disp_avg",
            bool,
            optional=True,
            default=False,
            doc=doc_disp_avg,
        ),
        Argument(
            "profiling",
            bool,
            optional=True,
            default=False,
            doc=doc_profiling,
        ),
        Argument(
            "profiling_file",
            str,
            optional=True,
            default="timeline.json",
            doc=doc_profiling_file,
        ),
        Argument(
            "enable_profiler",
            bool,
            optional=True,
            default=False,
            doc=doc_enable_profiler,
        ),
        Argument(
            "tensorboard",
            bool,
            optional=True,
            default=False,
            doc=doc_tensorboard,
        ),
        Argument(
            "tensorboard_log_dir",
            str,
            optional=True,
            default="log",
            doc=doc_tensorboard_log_dir,
        ),
        Argument(
            "gradient_max_norm",
            float,
            optional=True,
            doc=doc_gradient_max_norm,
            extra_check=lambda x: is_finite_number(x) and x >= 0,
            extra_check_errmsg="must be finite and nonnegative",
        ),
        Argument(
            "zero_stage",
            int,
            optional=True,
            default=0,
            doc=doc_zero_stage,
        ),
        Argument(
            "neighbor_graph_method",
            str,
            optional=True,
            default="auto",
            extra_check=lambda x: x in {"auto", "dense", "nv"},
            extra_check_errmsg="must be one of 'auto', 'dense', or 'nv'",
            doc=doc_neighbor_graph_method,
        ),
        Argument(
            "enable_compile",
            bool,
            optional=True,
            default=False,
            doc="Compile training computations with ``torch.compile``. "
            "Compilation can add startup time.",
        ),
        amp_argument(),
        Argument(
            "enable_tf32",
            bool,
            optional=True,
            default=False,
            doc="Use TF32 for CUDA matrix multiplication in training forward passes. "
            "Validation uses ``validating.tf32_infer``.",
        ),
    ]

    def _validate_stat_file_mode(data: dict[str, Any], scope: str) -> None:
        try:
            StatFileSpec(
                data.get("stat_file"), data.get("stat_file_mode", StatFileSpec.mode)
            )
        except ValueError as err:
            raise ValueError(f"{scope}: {err}") from err

    def training_extra_check(data: dict[str, Any]) -> bool:
        tasks = data.get("data_dict", {})
        training_budget(data, multi_task=multi_task, tasks=tasks)
        validate_zero_stage(data.get("zero_stage", 0))
        if multi_task:
            for key, task in tasks.items():
                _validate_stat_file_mode(task, f"training.data_dict[{key!r}]")
        else:
            _validate_stat_file_mode(data, "training")
        return True

    return Argument(
        "training",
        dict,
        args,
        doc="Training budget, data selection, reporting and checkpoint settings.",
        extra_check=training_extra_check,
    )
