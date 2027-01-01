# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-validation metrics, scheduling and checkpoint selection."""

from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.evaluation.metrics import (
    ENERGY_FULL_VALIDATION_PROFILE,
    FULL_VALIDATION_PROFILES,
    SPIN_FULL_VALIDATION_PROFILE,
    FullValidationMetricProfile,
    normalize_full_validation_metric,
)

from .common import (
    supported_backends,
)


def _full_validation_profile_for_loss(loss_type: str) -> FullValidationMetricProfile:
    """Return the full validation metric profile for a loss type."""
    if loss_type == "ener_spin":
        return SPIN_FULL_VALIDATION_PROFILE
    return ENERGY_FULL_VALIDATION_PROFILE


def is_valid_full_validation_metric(metric: str) -> bool:
    """Check whether a metric is supported by any full validation profile."""
    normalized_metric = normalize_full_validation_metric(metric)
    return any(
        normalized_metric in profile.metric_key_map
        for profile in FULL_VALIDATION_PROFILES.values()
    )


def get_full_validation_metric_prefactors(
    metric: str, profile: FullValidationMetricProfile
) -> tuple[str, str]:
    """Get the loss prefactor keys required by a full validation metric."""
    normalized_metric = normalize_full_validation_metric(metric)
    if normalized_metric not in profile.prefactor_by_metric:
        valid_metrics = ", ".join(item.upper() for item in profile.prefactor_by_metric)
        raise ValueError(
            "validating.validation_metric must be one of "
            f"{valid_metrics} for {profile.name} training, got {metric!r}."
        )
    return profile.prefactor_by_metric[normalized_metric]


def validating_args() -> Argument:
    """Generate full validation arguments."""
    energy_metrics = ", ".join(
        item.upper() for item in ENERGY_FULL_VALIDATION_PROFILE.metric_key_map
    )
    spin_metrics = ", ".join(
        item.upper() for item in SPIN_FULL_VALIDATION_PROFILE.metric_key_map
    )
    valid_metrics = ", ".join(
        sorted(
            {
                metric.upper()
                for profile in FULL_VALIDATION_PROFILES.values()
                for metric in profile.metric_key_map
            }
        )
    )
    doc_full_validation_supported = supported_backends("pt", "jax", "pt_expt", "tf2")
    doc_full_validation = (
        "Whether to run an additional full validation pass over the entire "
        "validation dataset during training. This flow is independent from the "
        "display-time validation controlled by `training.disp_freq`. Only "
        "single-task energy or spin-energy training is supported. Multi-task "
        "and `training.zero_stage >= 2` are not supported."
    )
    doc_validation_freq = (
        "The frequency, in training steps, of running the full validation pass."
    )
    doc_save_best = "Whether to save an extra checkpoint when the selected full validation metric reaches a new best value."
    doc_save_best_dir = (
        "The directory in which the best checkpoints selected by full "
        "validation are written (the `best.ckpt` prefix, and the "
        "`best_ema.ckpt` prefix when EMA full validation is enabled). It is "
        "created recursively if it does not exist. If not set, the best "
        "checkpoints are written to the directory determined by "
        "`training.save_ckpt`. When a separate `training.save_dir` is used, PyTorch Exportable stores best files in a `<checkpoint basename>.best` subdirectory. To resume an older run with existing best records, set `validating.save_best_dir` to the original best directory."
    )
    doc_ema_full_validation = (
        "Whether to run the full validation flow on the EMA-smoothed model. "
        "This is independent from `validating.full_validation` and may be "
        "enabled on its own to validate only the EMA model. It reuses the full "
        "validation schedule, metric, and start step, writes results to an "
        "EMA-specific validation log such as `val_ema.log`, and saves EMA best "
        "checkpoints with a `best_ema.ckpt` prefix. Requires "
        "`training.enable_ema=true`."
    )
    doc_max_best_ckpt = (
        "The maximum number of top-ranked best checkpoints to keep. The best "
        "checkpoints are ranked by the selected validation metric in ascending "
        "order. Default is 1."
    )
    doc_validation_metric = (
        "Metric used to determine the best checkpoint during full validation. "
        "The string is case-insensitive. For energy training the supported "
        f"values are {energy_metrics}; for spin-energy training they are "
        f"{spin_metrics}. `E` and `V` are per-atom metrics, `S` is stress, the "
        "negated virial divided by the cell volume, `F` and `FR` use "
        "component-wise force errors, and `FM` uses magnetic-force errors, "
        "matching `dp test`. The corresponding loss prefactors must not both "
        "be 0; `S` and `V` are two presentations of the virial and both "
        "require `start_pref_v` and `limit_pref_v`. The validation log reports "
        "whichever of `S` and `V` is selected, defaulting to `S`."
    )
    doc_full_val_file = "The file for writing full validation results only. This file is independent from `training.disp_file`."
    doc_full_val_start = (
        "The starting point of full validation. `0` means the feature is active "
        "from the beginning and will trigger at every `validation_freq` steps. "
        "A value in `(0, 1)` is interpreted as a ratio of `training.numb_steps`. "
        "`1` disables the feature. A value larger than `1` is interpreted as the "
        "starting step after integer conversion."
    )
    doc_compiled_infer = (
        "Whether to route eval-time forwards (including full validation) "
        "through `torch.compile` instead of eager. When `true`, this flag is "
        "translated into `DP_COMPILE_INFER=1` at trainer startup before any "
        "model is constructed. A manually exported `DP_COMPILE_INFER` takes "
        "precedence over this option. In the PyTorch backend it applies when "
        "`model.use_compile=true`; in the PyTorch Exportable backend it applies "
        "when `training.enable_compile=true`."
    )
    doc_tf32_infer = (
        "Whether to enable TF32 `high` matmul precision for eval-time forwards "
        "(including regular validation and full validation). When `true`, this "
        "flag is translated into `DP_TF32_INFER=1` at trainer startup before any "
        "model is constructed. A manually exported `DP_TF32_INFER` takes "
        "precedence over this option. This does not affect training forwards, "
        "which are controlled by `model.enable_tf32` (PyTorch) or "
        "`training.enable_tf32` (PyTorch Exportable)."
    )
    doc_amp_infer = (
        "Whether to enable bf16 automatic mixed precision for eval-time forwards "
        "(including regular validation and full validation). When `true`, this "
        "flag is translated into `DP_AMP_INFER=1` at trainer startup before any "
        "model is constructed. A manually exported `DP_AMP_INFER` takes "
        "precedence over this option. Validation precision is independent of "
        "`training.enable_amp` and `descriptor.use_amp`."
    )
    args = [
        Argument(
            "full_validation",
            bool,
            optional=True,
            default=False,
            doc=doc_full_validation_supported + doc_full_validation,
        ),
        Argument(
            "ema_full_validation",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "jax", "pt_expt") + doc_ema_full_validation,
        ),
        Argument(
            "validation_freq",
            int,
            optional=True,
            default=5000,
            doc=doc_full_validation_supported + doc_validation_freq,
            extra_check=lambda x: x > 0,
            extra_check_errmsg="must be greater than 0",
        ),
        Argument(
            "save_best",
            bool,
            optional=True,
            default=True,
            doc=doc_full_validation_supported + doc_save_best,
        ),
        Argument(
            "save_best_dir",
            [str, None],
            optional=True,
            default=None,
            doc=doc_full_validation_supported + doc_save_best_dir,
        ),
        Argument(
            "max_best_ckpt",
            int,
            optional=True,
            default=1,
            doc=doc_full_validation_supported + doc_max_best_ckpt,
            extra_check=lambda x: x > 0,
            extra_check_errmsg="must be greater than 0",
        ),
        Argument(
            "validation_metric",
            str,
            optional=True,
            default="E:MAE",
            doc=doc_full_validation_supported + doc_validation_metric,
            extra_check=is_valid_full_validation_metric,
            extra_check_errmsg="must be one of " + valid_metrics,
        ),
        Argument(
            "full_val_file",
            str,
            optional=True,
            default="val.log",
            doc=doc_full_validation_supported + doc_full_val_file,
        ),
        Argument(
            "full_val_start",
            [int, float],
            optional=True,
            default=0.5,
            doc=doc_full_validation_supported + doc_full_val_start,
            extra_check=lambda x: x >= 0,
            extra_check_errmsg="must be greater than or equal to 0",
        ),
        Argument(
            "compiled_infer",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("pt", "pt_expt") + doc_compiled_infer,
        ),
        Argument(
            "tf32_infer",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt", "pt_expt") + doc_tf32_infer,
        ),
        Argument(
            "amp_infer",
            bool,
            optional=True,
            default=False,
            doc=supported_backends("jax", "pt", "pt_expt") + doc_amp_infer,
        ),
    ]
    return Argument(
        "validating",
        dict,
        sub_fields=args,
        sub_variants=[],
        optional=True,
        default={},
        doc=doc_full_validation_supported
        + "Independent full validation options for single-task energy or "
        + "spin-energy training.",
    )


def validate_full_validation_config(
    data: dict[str, Any], multi_task: bool = False
) -> None:
    """Validate cross-section constraints for full validation."""
    validating = data.get("validating") or {}
    training_params = data.get("training", {}) or {}
    full_validation_enabled = bool(validating.get("full_validation", False))
    # EMA full validation only takes effect when EMA itself is enabled; when
    # `enable_ema` is off the option is silently ignored rather than rejected.
    ema_full_validation_enabled = bool(
        validating.get("ema_full_validation", False)
    ) and bool(training_params.get("enable_ema", False))
    if not full_validation_enabled and not ema_full_validation_enabled:
        return
    if float(validating.get("full_val_start", 0.0)) == 1.0:
        return

    if multi_task:
        raise ValueError(
            "validating.full_validation only supports single-task energy training; multi-task training is not supported."
        )

    loss_params = data.get("loss", {})
    loss_type = loss_params.get("type", "ener")
    if loss_type not in ("ener", "ener_spin"):
        raise ValueError(
            "validating.full_validation only supports single-task energy or "
            f"spin-energy training; got loss.type={loss_type!r}."
        )
    profile = _full_validation_profile_for_loss(loss_type)

    metric = str(validating.get("validation_metric", "E:MAE"))
    if normalize_full_validation_metric(metric) not in profile.metric_key_map:
        valid_metrics = ", ".join(item.upper() for item in profile.metric_key_map)
        raise ValueError(
            "validating.validation_metric must be one of "
            f"{valid_metrics} for {profile.name} training, got {metric!r}."
        )

    if not training_params.get("validation_data"):
        raise ValueError(
            "full validation requires `training.validation_data`. It is only supported for single-task energy or spin-energy training."
        )

    zero_stage = int(training_params.get("zero_stage", 0))
    if zero_stage >= 2:
        raise ValueError(
            "validating.full_validation only supports single-task energy "
            "training with training.zero_stage < 2."
        )

    pref_start_key, pref_limit_key = get_full_validation_metric_prefactors(
        metric, profile
    )
    pref_start = float(loss_params.get(pref_start_key, 0.0))
    pref_limit = float(loss_params.get(pref_limit_key, 0.0))
    if pref_start == 0.0 or pref_limit == 0.0:
        raise ValueError(
            f"validating.validation_metric={metric!r} requires "
            f"`loss.{pref_start_key}` and `loss.{pref_limit_key}` to both "
            "be non-zero."
        )
