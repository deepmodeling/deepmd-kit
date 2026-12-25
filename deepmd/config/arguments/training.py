# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training controls and task-specific data selection."""

from typing import (
    Any,
)

from dargs import (
    Argument,
)

from .common import (
    supported_backends,
)
from .data import (
    training_data_args,
    validation_data_args,
)


def mixed_precision_args() -> Argument:
    doc_output_prec = "Precision of trainable variables. Only float32 is supported."
    doc_compute_prec = "Compute precision, either float16 or bfloat16."

    args = [
        Argument(
            "output_prec",
            str,
            optional=True,
            default="float32",
            doc=supported_backends("tf") + doc_output_prec,
        ),
        Argument(
            "compute_prec",
            str,
            optional=False,
            default="float16",
            doc=supported_backends("tf") + doc_compute_prec,
        ),
    ]

    doc_mixed_precision = (
        "Configure TensorFlow mixed precision. For PyTorch Exportable, "
        "use training.enable_amp."
    )
    return Argument(
        "mixed_precision",
        dict,
        optional=True,
        sub_fields=args,
        sub_variants=[],
        doc=supported_backends("tf") + doc_mixed_precision,
    )


def _check_enable_amp(spec: str | None, *, backend: str | None = None) -> bool:
    if spec is not None:
        from deepmd.dpmodel.train.amp import (
            AmpSchedule,
        )

        AmpSchedule.parse(spec, backend=backend)
    return True


def training_args(multi_task: bool = False) -> Argument:
    doc_numb_steps = (
        "Number of training steps (num_step). Each training uses one batch of data. "
        "Mutually exclusive with num_epoch in single-task mode. In multi-task "
        "mode, this is mutually exclusive with num_epoch_dict. "
        "Accepted names: num_step, num_steps, numb_step, numb_steps, stop_batch."
    )
    doc_num_epoch = (
        "Number of training epochs (num_epoch; can be fractional) for single-task "
        "mode only. Because each step samples the dataset stochastically, this "
        "corresponds to an expected epoch count rather than a deterministic full "
        "pass. When num_step is not set, the total steps are computed as "
        "ceil(num_epoch * total_numb_batch). total_numb_batch is computed as "
        "ceil(max_i(n_bch_i / p_i)), where n_bch_i is the number of batches for "
        "system i and p_i is the sampling probability after sys_probs/auto_prob "
        "normalization. Mutually exclusive with num_step. For multi-task mode, "
        "use num_epoch_dict instead. Accepted names: num_epoch, num_epochs, "
        "numb_epoch, numb_epochs."
    )
    doc_num_epoch_dict = (
        "Number of training epochs for each model branch in multi-task mode "
        "(can be fractional). This is a dictionary mapping model keys to the "
        "number of epochs to train that specific model. When set, model_prob "
        "is derived from the epoch targets and per-task total_numb_batch values: "
        "model_prob[i] = num_epoch_dict[i] * per_task_total[i] / sum_j(num_epoch_dict[j] * per_task_total[j]). "
        "Total training steps are computed as "
        "ceil(sum_i(num_epoch_dict[i] * per_task_total[i])). "
        "This parameter is mutually exclusive with training.model_prob and "
        "training.num_step. All model keys must be specified in the dictionary."
    )
    doc_seed = "The random seed for getting frames from the training data set."
    doc_disp_file = "The file for printing learning curve."
    doc_disp_freq = "The frequency of printing learning curve."
    doc_save_freq = "The frequency of saving check point."
    doc_save_ckpt = "The path prefix of saving check point files."
    doc_reset_data_progress = (
        "On --restart, discard the saved training-data cursors and task/system "
        "selection RNG, retaining their newly initialized state. Model weights, "
        "optimizer, learning-rate schedule and training step still resume. "
        "Use this explicit reset when relocating data or intentionally changing "
        "data settings; batches may repeat and exact data-order continuation "
        "is unavailable. By default, saved data progress is restored strictly, "
        "including dataset locations. Has no effect on fresh training, "
        "initialization, finetuning or checkpoints without data progress."
    )
    doc_save_dir = (
        "The directory in which periodic checkpoint files are written, "
        "including the regular checkpoints (the `save_ckpt` prefix) and, when "
        "EMA is enabled, the EMA checkpoints. It is created recursively if it "
        "does not exist. The latest-checkpoint symlinks (such as "
        "`model.ckpt.pt`) and the `checkpoint` pointer file remain in the "
        "working directory and reference the files in this directory. If not "
        "set, checkpoints are written to the working directory."
    )
    doc_max_ckpt_keep = (
        "The maximum number of recent periodic checkpoints to keep for the "
        "regular checkpoint family. The EMA checkpoint family inherits this "
        "value by default unless `ema_ckpt_keep` overrides it. The oldest "
        "checkpoints are deleted when a family's retention window is exceeded. "
        "Defaults to 5."
    )
    doc_ckpt_keep_ratio = (
        "An alternative to `max_ckpt_keep` that sets the number of retained "
        "checkpoints as a fraction in (0, 1) of the run: the most recent "
        "`ceil(ckpt_keep_ratio * ceil(numb_steps / save_freq))` checkpoints are kept. "
        "When set, it overrides `max_ckpt_keep` and `ema_ckpt_keep`."
    )
    doc_enable_ema = (
        "Whether to maintain an exponential moving average (EMA) of model "
        "parameters during training and save periodic EMA checkpoints with an "
        "`_ema` suffix in the checkpoint prefix."
    )
    doc_ema_decay = (
        "The decay factor used for the exponential moving average of model "
        "parameters. The EMA update is "
        "`ema = ema_decay * ema + (1 - ema_decay) * param`."
    )
    doc_ema_ckpt_keep = (
        "The maximum number of periodic EMA checkpoints to keep. "
        "EMA checkpoints use the same prefix-based cleanup rule as regular "
        "training checkpoints, but with an EMA-specific checkpoint prefix. "
        "When unset, it inherits `max_ckpt_keep`, so both checkpoint families "
        "retain the same number by default."
    )
    doc_change_bias_after_training = (
        "Whether to change the output bias after the last training step, "
        "by performing predictions using trained model on training data and "
        "doing least square on the errors to add the target shift on the bias."
    )
    doc_disp_training = "Displaying verbose information during training."
    doc_time_training = "Timing during training."
    doc_disp_avg = (
        "Display the arithmetic mean of per-step training metrics within each "
        "display interval, separately for each task. Tasks with no training "
        "steps in an interval display NaN. Validation metrics are evaluated "
        "at the display step, not averaged over training steps."
    )
    doc_profiling = (
        "Enable performance profiling. TensorFlow and PyTorch can export a Chrome "
        "JSON trace; PaddlePaddle starts its Nsight Systems profiling flow."
    )
    capture_window = " PT Exportable records steps 17 to 19, or the last three available steps for shorter runs."
    doc_profiling += capture_window
    doc_profiling_file = "Output file for the Chrome JSON trace."
    doc_enable_profiler = (
        "Enable the backend profiler. TensorFlow and PyTorch write profiler data "
        "under `tensorboard_log_dir`; PaddlePaddle starts Nsight Systems profiling."
    ) + capture_window
    doc_tensorboard = "Enable TensorBoard. PT Exportable training scalars are per-task arithmetic means of the metrics from participating ranks."
    doc_tensorboard_log_dir = "The log directory of tensorboard outputs"
    doc_tensorboard_freq = "The frequency of writing tensorboard events."
    doc_gradient_max_norm = (
        "Clips the gradient norm to a maximum value. "
        "If the gradient norm exceeds this value, it will be clipped to this limit. "
        "No gradient clipping will occur if set to 0."
    )
    doc_stat_file = (
        "The file path for saving the data statistics results. "
        "If set, the results will be saved and directly loaded during the next training session, "
        "avoiding the need to recalculate the statistics. "
        "If the file extension is .h5 or .hdf5, an HDF5 file is used to store the statistics; "
        "otherwise, a directory containing NumPy binary files are used."
    )
    doc_stat_file_mode = (
        supported_backends("pt", "jax", "pt_expt", "tf2")
        + "The access mode for `stat_file`. "
        "`update` creates the cache when needed and writes any missing statistics; "
        "this is the behavior used when the option is omitted. "
        "`read` requires a complete existing cache and opens it read-only, allowing "
        "multiple training processes to share an HDF5 statistics file safely."
    )
    doc_model_prob = (
        "The visiting probability of each model for each training step in the "
        "multi-task mode. Only used when num_epoch_dict is not set. If not set "
        "or an empty dict, defaults to each task's native data size: the number "
        "of NPY/HDF5 systems, or retained LMDB frames on the PyTorch and "
        "PyTorch Exportable backends. Grouped inputs sum their native sizes "
        "without applying group probabilities. Batch size and nominal epoch "
        "length do not affect these default weights."
    )
    doc_data_dict = "The multiple definition of the data, used in the multi-task mode."
    doc_acc_freq = (
        "Number of batches accumulated per optimizer step. "
        "Backends other than PaddlePaddle require the default value of 1."
    )
    doc_zero_stage = (
        "ZeRO optimization stage for distributed training memory reduction. "
        "0: standard DDP, lowest communication overhead but highest memory usage "
        "(full optimizer states, gradients, and parameters replicated on every GPU). "
        "1: DDP + ZeRO stage-1, shards optimizer states across GPUs via "
        "ZeroRedundancyOptimizer; same communication volume as DDP (2x model size) "
        "but reduces optimizer memory to 1/N per GPU. "
        "2: FSDP2 stage-2, shards optimizer states and gradients; same communication "
        "volume as stage-1 but further reduces gradient memory to 1/N per GPU. "
        "Stages 2 and 3 require FSDP2, which is available in PyTorch >= 2.6. "
        "Note: FSDP2 introduces DTensor dispatch overhead that can slow down "
        "models with many small layers; use torch.compile to mitigate. "
        "3: FSDP2 stage-3, shards parameters as well; maximum memory savings but "
        "50% more communication (3x model size) due to parameter all-gather in "
        "both forward and backward passes. "
        "Default is 0. Requires distributed launch via torchrun. "
        "Does not support LKF or change_bias_after_training. "
        "The PyTorch backend supports single-task training only; the PyTorch "
        "Exportable backend also supports multi-task training at stage 1. "
        "In the PyTorch Exportable backend, stages 2 and 3 additionally exclude "
        "`enable_compile`, whose traced graph cannot carry sharded parameters."
    )
    doc_neighbor_graph_method = (
        "Select the carry-all neighbor-graph builder for graph-eligible PyTorch "
        "Experimental energy models. `auto` uses the NV builder on CUDA when "
        "nvalchemiops is available and otherwise uses the in-tree dense builder. "
        "`nv` requires CUDA and nvalchemiops; `dense` always uses the in-tree "
        "all-pairs implementation. The selection is resolved once at training "
        "startup and applies consistently to eager, compiled, and full-validation "
        "forwards."
    )

    arg_training_data = training_data_args()
    arg_validation_data = validation_data_args()
    mixed_precision_data = mixed_precision_args()

    data_args = [
        arg_training_data,
        arg_validation_data,
        Argument(
            "stat_file",
            str,
            optional=True,
            doc=supported_backends("tf", "pt", "pd", "jax", "pt_expt", "tf2")
            + doc_stat_file,
        ),
        Argument(
            "stat_file_mode",
            str,
            optional=True,
            default="update",
            extra_check=lambda x: x in {"read", "update"},
            extra_check_errmsg="must be either 'read' or 'update'",
            doc=doc_stat_file_mode,
        ),
    ]
    args = (
        data_args
        if not multi_task
        else [
            Argument(
                "task_sampling",
                str,
                optional=True,
                extra_check=lambda x: x in ("synchronized", "independent"),
                doc=supported_backends("pt_expt")
                + "Multitask selection across ranks: synchronized or independent. "
                "Requires at least two tasks; omission uses synchronized sampling.",
            ),
            Argument(
                "model_prob_policy",
                str,
                optional=True,
                extra_check=lambda x: x in ("native_size", "epoch_length"),
                doc=supported_backends("pt", "pt_expt")
                + "Default task weights for fixed-step multi-task training: native_size (default) or epoch_length, proportional to nominal batches per task. Explicit model_prob takes precedence.",
            ),
            Argument("model_prob", dict, optional=True, default={}, doc=doc_model_prob),
            Argument(
                "num_epoch_dict",
                dict,
                optional=True,
                default={},
                doc=supported_backends("pt", "pd") + doc_num_epoch_dict,
            ),
            Argument("data_dict", dict, data_args, repeat=True, doc=doc_data_dict),
        ]
    )

    args += [
        mixed_precision_data,
        Argument(
            "numb_steps",
            int,
            optional=True,
            doc=doc_numb_steps,
            alias=[
                "stop_batch",
                "num_step",
                "num_steps",
                "numb_step",
            ],
        ),
        Argument(
            "numb_epoch",
            [int, float],
            optional=True,
            doc=supported_backends("tf", "pt", "pd") + doc_num_epoch,
            alias=["num_epochs", "num_epoch", "numb_epochs"],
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
            doc=supported_backends("pt", "pt_expt") + doc_save_dir,
        ),
        Argument(
            "save_ckpt", str, optional=True, default="model.ckpt", doc=doc_save_ckpt
        ),
        Argument(
            "reset_data_progress",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt_expt") + doc_reset_data_progress,
        ),
        Argument("max_ckpt_keep", int, optional=True, default=5, doc=doc_max_ckpt_keep),
        Argument(
            "ckpt_keep_ratio",
            [float, None],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt") + doc_ckpt_keep_ratio,
            extra_check=lambda x: x is None or 0.0 < x < 1.0,
            extra_check_errmsg="must be a fraction in the open interval (0, 1)",
        ),
        Argument(
            "enable_ema",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt", "pt_expt") + doc_enable_ema,
        ),
        Argument(
            "ema_decay",
            float,
            optional=True,
            default=0.999,
            doc=supported_backends("jax", "pt", "pt_expt") + doc_ema_decay,
            extra_check=lambda x: 0.0 <= x < 1.0,
            extra_check_errmsg="must be greater than or equal to 0 and less than 1",
        ),
        Argument(
            "ema_ckpt_keep",
            [int, None],
            optional=True,
            default=None,
            doc=supported_backends("pt", "pt_expt") + doc_ema_ckpt_keep,
            extra_check=lambda x: x is None or x > 0,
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
            doc=supported_backends("pt", "pt_expt") + doc_disp_avg,
        ),
        Argument(
            "profiling",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("tf", "pt", "pt_expt", "pd") + doc_profiling,
        ),
        Argument(
            "profiling_file",
            str,
            optional=True,
            default="timeline.json",
            doc=supported_backends("tf", "pt", "pt_expt") + doc_profiling_file,
        ),
        Argument(
            "enable_profiler",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("tf", "pt", "pt_expt", "pd") + doc_enable_profiler,
        ),
        Argument(
            "tensorboard",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("tf", "pt", "pt_expt", "pd", "tf2")
            + doc_tensorboard,
        ),
        Argument(
            "tensorboard_log_dir",
            str,
            optional=True,
            default="log",
            doc=supported_backends("tf", "pt", "pt_expt", "pd", "tf2")
            + doc_tensorboard_log_dir,
        ),
        Argument(
            "tensorboard_freq",
            int,
            optional=True,
            default=1,
            doc=supported_backends("tf", "pt", "pt_expt", "pd", "tf2")
            + doc_tensorboard_freq,
        ),
        Argument(
            "gradient_max_norm",
            float,
            optional=True,
            doc=supported_backends("jax", "pt", "pd", "pt_expt", "tf2")
            + doc_gradient_max_norm,
        ),
        Argument(
            "acc_freq",
            int,
            optional=True,
            default=1,
            doc=supported_backends("pd") + doc_acc_freq,
        ),
        Argument(
            "zero_stage",
            int,
            optional=True,
            default=0,
            doc=supported_backends("jax", "pt", "pt_expt") + doc_zero_stage,
        ),
        Argument(
            "neighbor_graph_method",
            str,
            optional=True,
            default="auto",
            extra_check=lambda x: x in {"auto", "dense", "nv"},
            extra_check_errmsg="must be one of 'auto', 'dense', or 'nv'",
            doc=supported_backends("pt_expt") + doc_neighbor_graph_method,
        ),
        Argument(
            "enable_compile",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt_expt", "tf2")
            + "Enable backend compiler acceleration during training. "
            "PyTorch Exportable uses make_fx to decompose autograd into "
            "primitive ops, then compiles with torch.compile/Inductor for "
            "kernel fusion. TensorFlow 2 enables XLA jit_compile for the "
            "formatted lower-forward path. "
            "The first training step will be slower due to one-time compilation.",
        ),
        Argument(
            "enable_cuda_graph",
            bool,
            optional=True,
            doc=supported_backends("pt_expt")
            + "Replay recurring single-task FP32 DPA4C energy training batches "
            "on NVIDIA CUDA or NCCL DDP. Disabled by default. Leave TF32, "
            "AMP and ZeRO off. With enable_compile, compile the loss and "
            "parameter gradients together before replay.",
        ),
        Argument(
            "enable_amp",
            [str, None],
            optional=True,
            default=None,
            extra_check=_check_enable_amp,
            doc=supported_backends("pt_expt")
            + "Use 'bf16' or 'fp16' for mixed-precision training on NVIDIA GPUs. "
            "Append a fraction in [0, 1], such as 'bf16:0.9', to disable AMP and TF32 "
            "for the remaining steps. The default fraction is 1. "
            "A null value preserves the descriptor's use_amp setting.",
        ),
        Argument(
            "enable_tf32",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt_expt")
            + "Enable TF32 matmul precision for CUDA training forwards. "
            "Independent of `enable_compile`; eval-time TF32 is controlled "
            "separately by `validating.tf32_infer` or `DP_TF32_INFER`. The "
            "PyTorch backend takes the same switch as `model.enable_tf32`, "
            "because there only the SeZM model implements the compile and "
            "precision path, while here it applies to every model.",
        ),
    ]

    def _validate_stat_file_mode(data: dict[str, Any], scope: str) -> None:
        if data.get("stat_file_mode") == "read" and not data.get("stat_file"):
            raise ValueError(
                f"{scope}.stat_file_mode='read' requires {scope}.stat_file."
            )

    def training_extra_check(data: dict | None) -> bool:
        if data is None:
            return True
        if (
            multi_task
            and "task_sampling" in data
            and len(data.get("data_dict", {})) < 2
        ):
            raise ValueError("training.task_sampling requires at least two tasks.")
        if multi_task:
            for model_key, data_dict in data.get("data_dict", {}).items():
                _validate_stat_file_mode(
                    data_dict,
                    f"training.data_dict[{model_key!r}]",
                )
        else:
            _validate_stat_file_mode(data, "training")
        num_steps = data.get("numb_steps")
        num_epoch = data.get("numb_epoch")
        num_epoch_dict = data.get("num_epoch_dict", {})
        model_prob = data.get("model_prob", {})
        zero_stage = int(data.get("zero_stage", 0))
        if data.get("enable_ema", False) and zero_stage >= 2:
            raise ValueError(
                "training.enable_ema currently only supports training.zero_stage < 2."
            )
        if multi_task:
            if num_epoch is not None:
                raise ValueError(
                    "training.num_epoch is only supported in single-task mode."
                )
            if num_epoch_dict:
                if num_steps is not None:
                    raise ValueError(
                        "training.num_epoch_dict is mutually exclusive with training.num_step."
                    )
                if model_prob:
                    raise ValueError(
                        "training.num_epoch_dict is mutually exclusive with training.model_prob."
                    )
            else:
                if num_steps is None:
                    raise ValueError(
                        "Multi-task mode requires either training.numb_steps or training.num_epoch_dict."
                    )
        else:
            if num_steps is not None and num_epoch is not None:
                raise ValueError(
                    "training.num_step and training.num_epoch are mutually exclusive."
                )
            if num_steps is None and num_epoch is None:
                raise ValueError(
                    "Single-task mode requires either training.numb_steps or training.num_epoch."
                )
        return True

    doc_training = "The training options."
    return Argument(
        "training",
        dict,
        args,
        [],
        doc=doc_training,
        extra_check=training_extra_check,
    )
