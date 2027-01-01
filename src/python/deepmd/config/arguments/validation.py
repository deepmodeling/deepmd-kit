# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-validation metrics, scheduling and checkpoint selection."""

from typing import (
    Any,
)

from dargs import (
    Argument,
)

from deepmd.config.training import (
    DEFAULT_FULL_VAL_START,
    full_validation_modes,
    validate_full_validation_task,
)
from deepmd.metrics.validation import (
    ENERGY_FULL_VALIDATION_PROFILE,
    FULL_VALIDATION_PROFILES,
    SPIN_FULL_VALIDATION_PROFILE,
    normalize_full_validation_metric,
)
from deepmd.numeric import (
    is_finite_number,
)


def is_valid_full_validation_metric(metric: str) -> bool:
    """Check whether a metric is supported by any full validation profile."""
    normalized_metric = normalize_full_validation_metric(metric)
    return any(
        normalized_metric in profile.metric_key_map
        for profile in FULL_VALIDATION_PROFILES.values()
    )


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
    doc_full_validation = (
        "Evaluate the current model on the entire validation dataset, independently "
        "of batch sampling at ``training.disp_freq``."
    )
    doc_validation_freq = "Training steps between full validation passes."
    doc_save_best = (
        "Save a checkpoint whenever its validation score ranks among the best "
        "``max_best_ckpt`` scores."
    )
    doc_save_best_dir = (
        "Directory for selected checkpoints with prefixes ``best.ckpt`` and "
        "``best_ema.ckpt``. Each saved file has a unique identifier. "
        "Missing directories are created automatically. By default, "
        "checkpoints are saved beside ``training.save_ckpt``. If ``training.save_dir`` "
        "is set, the default is ``<save_dir>/<save_ckpt filename>.best``. "
        "On restart, point to the directory containing the recorded best checkpoints. "
        "A new metric or validation set starts a separate ranking when its first "
        "checkpoint is saved."
    )
    doc_ema_full_validation = (
        "Evaluate the moving average model on the entire validation dataset. "
        "This option takes effect only with ``training.enable_ema`` and can be "
        "used on its own. Both models use the same start step, frequency and metric. "
        "EMA results use a separate log such as ``val_ema.log`` and the "
        "``best_ema.ckpt`` checkpoint prefix."
    )
    doc_max_best_ckpt = (
        "Number of checkpoints to retain per ranking. Training and EMA "
        "checkpoints are ranked separately in ascending order of validation error."
    )
    doc_validation_metric = (
        "Case-insensitive metric for ranking checkpoints. Energy training accepts "
        f"{energy_metrics}. Spin-energy training accepts {spin_metrics}. "
        "``E`` and ``V`` are per-atom metrics. Stress ``S`` is the negated virial "
        "divided by the cell volume. ``F`` and ``FR`` use component-wise force "
        "errors and ``FM`` uses magnetic-force errors, matching ``dp test``. "
        "Both loss weights for the selected metric must be nonzero. "
        "``S`` and ``V`` both require ``start_pref_v`` and ``limit_pref_v``. "
        "The log reports the selected one of ``S`` and ``V``, defaulting to ``S``."
    )
    doc_full_val_file = "Full validation log, independent of ``training.disp_file``."
    doc_full_val_start = (
        "Set to 0 to validate every ``validation_freq`` steps from the beginning. "
        "A fraction in (0, 1) sets the start step as a share of the total step "
        "count. A value above 1 sets an absolute start step. Both are rounded "
        "down to a whole step. Set to 1 to disable both full validation modes."
    )
    doc_compiled_infer = (
        "Compile validation when ``training.enable_compile`` is enabled. "
        "Otherwise, validation uses eager execution."
    )
    doc_tf32_infer = (
        "Use TF32 (``high`` matrix multiplication precision) for validation, "
        "independently of ``training.enable_tf32``. Override with ``DP_TF32_INFER``."
    )
    doc_amp_infer = (
        "Use BF16 automatic mixed precision for validation, independently of "
        "``training.enable_amp``. Override with ``DP_AMP_INFER``."
    )
    args = [
        Argument(
            "full_validation",
            bool,
            optional=True,
            default=False,
            doc=doc_full_validation,
        ),
        Argument(
            "ema_full_validation",
            bool,
            optional=True,
            default=False,
            doc=doc_ema_full_validation,
        ),
        Argument(
            "validation_freq",
            int,
            optional=True,
            default=5000,
            doc=doc_validation_freq,
            extra_check=lambda x: type(x) is int and x > 0,
            extra_check_errmsg="must be greater than 0",
        ),
        Argument(
            "save_best",
            bool,
            optional=True,
            default=True,
            doc=doc_save_best,
        ),
        Argument(
            "save_best_dir",
            [str, None],
            optional=True,
            default=None,
            doc=doc_save_best_dir,
        ),
        Argument(
            "max_best_ckpt",
            int,
            optional=True,
            default=1,
            doc=doc_max_best_ckpt,
            extra_check=lambda x: type(x) is int and x > 0,
            extra_check_errmsg="must be greater than 0",
        ),
        Argument(
            "validation_metric",
            str,
            optional=True,
            default="E:MAE",
            doc=doc_validation_metric,
            extra_check=is_valid_full_validation_metric,
            extra_check_errmsg="must be one of " + valid_metrics,
        ),
        Argument(
            "full_val_file",
            str,
            optional=True,
            default="val.log",
            doc=doc_full_val_file,
        ),
        Argument(
            "full_val_start",
            [int, float],
            optional=True,
            default=DEFAULT_FULL_VAL_START,
            doc=doc_full_val_start,
            extra_check=lambda x: is_finite_number(x) and x >= 0,
            extra_check_errmsg="must be finite and nonnegative",
        ),
        Argument(
            "compiled_infer",
            bool,
            optional=True,
            default=False,
            doc=doc_compiled_infer,
        ),
        Argument(
            "tf32_infer",
            bool,
            optional=True,
            default=False,
            doc=doc_tf32_infer,
        ),
        Argument(
            "amp_infer",
            bool,
            optional=True,
            default=False,
            doc=doc_amp_infer,
        ),
    ]
    section = Argument(
        "validating",
        dict,
        sub_fields=args,
        sub_variants=[],
        optional=True,
        doc="Compilation and precision options apply to sampled and full "
        "validation in this training run. Environment variables override the "
        "precision settings. Full validation runs on its own schedule and "
        "requires single-task energy or spin-energy training, "
        "``training.validation_data`` and ``training.zero_stage`` below 2.",
    )
    section.default = section.normalize_value({})
    return section


def validate_full_validation_config(
    data: dict[str, Any], multi_task: bool = False
) -> None:
    """Validate cross-section constraints for full validation."""
    validating = data.get("validating") or {}
    training = data.get("training") or {}
    live, ema = full_validation_modes(
        validating, enable_ema=training.get("enable_ema", False)
    )
    if not (live or ema):
        return
    validate_full_validation_task(
        multi_task=multi_task, zero_stage=int(training.get("zero_stage", 0))
    )
    loss_params = data.get("loss", {})
    loss_type = loss_params.get("type", "ener")
    if loss_type not in ("ener", "ener_spin"):
        raise ValueError(
            "Full validation only supports single-task energy or spin-energy "
            f"training. Got loss.type={loss_type!r}."
        )
    profile = (
        SPIN_FULL_VALIDATION_PROFILE
        if loss_type == "ener_spin"
        else ENERGY_FULL_VALIDATION_PROFILE
    )
    metric = str(validating.get("validation_metric", "E:MAE"))
    token = profile.resolve_metric(metric)
    if not training.get("validation_data"):
        raise ValueError("Full validation requires `training.validation_data`.")

    pref_start_key, pref_limit_key = profile.prefactor_by_metric[token]
    pref_start = float(loss_params.get(pref_start_key, 0.0))
    pref_limit = float(loss_params.get(pref_limit_key, 0.0))
    if pref_start == 0.0 or pref_limit == 0.0:
        raise ValueError(
            f"validating.validation_metric={metric!r} requires "
            f"`loss.{pref_start_key}` and `loss.{pref_limit_key}` to both "
            "be non-zero."
        )
