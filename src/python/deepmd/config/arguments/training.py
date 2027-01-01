# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training controls and task-specific data selection."""

from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.config.precision import (
    AmpSchedule,
)
from deepmd.config.training import (
    EPOCH_ALIASES,
    MODEL_PROB_POLICIES,
    STEP_ALIASES,
    TASK_SAMPLING_MODES,
    tensorboard_frequency,
    training_budget,
    validate_ema_stage,
    validate_zero_stage,
)
from deepmd.dpmodel.stats.cache import (
    StatFileSpec,
)
from deepmd.numeric import (
    is_finite_number,
)

from .data import (
    training_data_args,
    validation_data_args,
)


def _check_enable_amp(spec: str | None) -> bool:
    if spec is not None:
        AmpSchedule.parse(spec)
    return True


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
        "Enable TensorBoard. Training scalars are per-task arithmetic means "
        "of the metrics from participating ranks."
    )
    doc_tensorboard_log_dir = "Directory for TensorBoard logs."
    doc_tensorboard_freq = "Training steps between TensorBoard writes."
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
        "``native_size`` (default) counts NumPy or HDF5 systems and retained LMDB "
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
        "and supports multi-task training. Stages 2 and 3 also shard gradients "
        "and parameters using FSDP2. Stage 3 releases the gathered parameters "
        "after the forward pass and gathers them again for the backward pass. "
        "Stages 2 and 3 require single-task training and "
        "``enable_compile`` set to false. Disable ``change_bias_after_training`` "
        "when using any sharding stage. Requesting stage 2 or 3 in the input "
        "rules out EMA and full validation even on a single process, where "
        "training runs at stage 0."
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
            "tensorboard_freq",
            int,
            optional=True,
            default=1,
            doc=doc_tensorboard_freq,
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
        Argument(
            "enable_amp",
            [str, None],
            optional=True,
            default=None,
            extra_check=_check_enable_amp,
            doc="Use ``bf16`` or ``fp16`` for mixed-precision training on CUDA. "
            "Omit this field or set it to null to disable training autocast. "
            "DPA4 applies autocast to interaction blocks and spin-free DPA4C "
            "to edge features. Native-spin DPA4C and Hessian supervision "
            "use full precision. Append a fraction in [0, 1] (default 1) to "
            "specify how much of the run uses mixed precision. For example, "
            "``bf16:0.9`` uses BF16 for the first 90% of steps and disables AMP "
            "and TF32 for the rest. Restarts count completed steps.",
        ),
        Argument(
            "enable_tf32",
            bool,
            optional=True,
            default=False,
            doc="Use TF32 for CUDA matrix multiplication in training forward passes. "
            "Validation uses ``validating.tf32_infer`` unless overridden by "
            "``DP_TF32_INFER``.",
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
        stage = data.get("zero_stage", 0)
        validate_zero_stage(stage)
        validate_ema_stage(stage, enable_ema=data.get("enable_ema", False))
        tensorboard_frequency(data)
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
