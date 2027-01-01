# SPDX-License-Identifier: LGPL-3.0-or-later
"""Full-validation metrics, scheduling and checkpoint selection."""

from collections.abc import (
    Mapping,
)
from dataclasses import (
    dataclass,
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
from deepmd.train.options.training import (
    fraction_steps,
)

DEFAULT_FULL_VAL_START = 0.5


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


def validate_full_validation_task(*, multi_task: bool) -> None:
    """Check the task layout for either validation mode."""
    if multi_task:
        raise ValueError(
            "Full validation only supports single-task energy or spin-energy training."
        )


def resolve_full_validation_start_step(full_val_start: float, num_steps: int) -> int:
    """Convert the start of an enabled validation schedule to a step index."""
    if full_val_start >= 1:
        return int(full_val_start)
    return fraction_steps(num_steps, full_val_start)


@dataclass(frozen=True)
class MetricFamily:
    """One quantity a full validation profile reports, as MAE and RMSE.

    Families sharing a loss prefactor pair are alternative presentations of the
    same trained quantity, such as the second-rank response reported either as
    stress or as per-atom virial. The log table shows exactly one of them.

    Attributes
    ----------
    observable : str
        Field of the shared energy evaluation result.
    token : str
        Family identifier used in ``validation_metric``, such as ``"e"``.
    mae_key : str
        Internal metric key carrying the mean absolute error.
    rmse_key : str
        Internal metric key carrying the root mean square error.
    unit : tuple[str, float]
        Display unit and the factor converting an internal value into it.
    prefactors : tuple[str, str]
        Both weights must be nonzero to select this family for checkpoint ranking.
    """

    observable: str
    token: str
    mae_key: str
    rmse_key: str
    unit: tuple[str, float]
    prefactors: tuple[str, str]

    def metrics(self) -> tuple[tuple[str, str], ...]:
        """Return the ``(kind, metric_key)`` pairs this family contributes."""
        return (("mae", self.mae_key), ("rmse", self.rmse_key))


@dataclass(frozen=True)
class FullValidationMetricProfile:
    """Quantities reported for energy or spin-energy validation.

    Families appear in table order. When several families share the same
    loss prefactors, the selected metric determines which one is shown.
    Otherwise the first family is displayed.
    """

    name: str
    families: tuple[MetricFamily, ...]
    needs_spin: bool

    @property
    def metric_key_map(self) -> dict[str, str]:
        """Map a normalized metric token to its internal metric key."""
        return {
            f"{family.token}:{kind}": key
            for family in self.families
            for kind, key in family.metrics()
        }

    def resolve_metric(self, metric: str) -> str:
        """Validate a ranking metric and return its normalized token."""
        token = normalize_full_validation_metric(metric)
        available = self.metric_key_map
        if token not in available:
            choices = ", ".join(item.upper() for item in available)
            raise ValueError(
                "validating.validation_metric must be one of "
                f"{choices} for {self.name} training, got {metric!r}."
            )
        return token

    @property
    def prefactor_by_metric(self) -> dict[str, tuple[str, str]]:
        """Map a normalized metric token to its loss prefactor keys."""
        return {
            f"{family.token}:{kind}": family.prefactors
            for family in self.families
            for kind, _ in family.metrics()
        }


#: Per-atom energy, reported by every profile.
_ENERGY_FAMILY = MetricFamily(
    observable="energy_per_atom",
    token="e",
    mae_key="mae_e_per_atom",
    rmse_key="rmse_e_per_atom",
    unit=("meV/atom", 1000.0),
    prefactors=("start_pref_e", "limit_pref_e"),
)
#: The second-rank response as stress, the default presentation. Declared
#: ahead of the per-atom virial so the table shows stress unless
#: ``validation_metric`` selects the virial instead.
_STRESS_FAMILY = MetricFamily(
    observable="stress",
    token="s",
    mae_key="mae_s",
    rmse_key="rmse_s",
    unit=("meV/Å³", 1000.0),
    prefactors=("start_pref_v", "limit_pref_v"),
)
#: The second-rank response as virial normalized by the atom count.
_VIRIAL_FAMILY = MetricFamily(
    observable="virial_per_atom",
    token="v",
    mae_key="mae_v_per_atom",
    rmse_key="rmse_v_per_atom",
    unit=("meV/atom", 1000.0),
    prefactors=("start_pref_v", "limit_pref_v"),
)

ENERGY_FULL_VALIDATION_PROFILE = FullValidationMetricProfile(
    name="energy",
    families=(
        _ENERGY_FAMILY,
        MetricFamily(
            observable="force",
            token="f",
            mae_key="mae_f",
            rmse_key="rmse_f",
            unit=("meV/Å", 1000.0),
            prefactors=("start_pref_f", "limit_pref_f"),
        ),
        _STRESS_FAMILY,
        _VIRIAL_FAMILY,
    ),
    needs_spin=False,
)

SPIN_FULL_VALIDATION_PROFILE = FullValidationMetricProfile(
    name="spin",
    families=(
        _ENERGY_FAMILY,
        MetricFamily(
            observable="force",
            token="fr",
            mae_key="mae_fr",
            rmse_key="rmse_fr",
            unit=("meV/Å", 1000.0),
            prefactors=("start_pref_fr", "limit_pref_fr"),
        ),
        MetricFamily(
            observable="force_magnetic",
            token="fm",
            mae_key="mae_fm",
            rmse_key="rmse_fm",
            unit=("meV/μB", 1000.0),
            prefactors=("start_pref_fm", "limit_pref_fm"),
        ),
        _STRESS_FAMILY,
        _VIRIAL_FAMILY,
    ),
    needs_spin=True,
)

FULL_VALIDATION_PROFILES: dict[str, FullValidationMetricProfile] = {
    ENERGY_FULL_VALIDATION_PROFILE.name: ENERGY_FULL_VALIDATION_PROFILE,
    SPIN_FULL_VALIDATION_PROFILE.name: SPIN_FULL_VALIDATION_PROFILE,
}


def normalize_full_validation_metric(metric: str) -> str:
    """Normalize the full validation metric string."""
    return metric.strip().lower()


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
        "independently of ``training.enable_tf32``."
    )
    doc_amp_infer = (
        "Use BF16 automatic mixed precision for validation, independently of "
        "``training.enable_amp``."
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
        "validation in this training run. The precision settings are independent "
        "of the inference environment. Full validation runs on its own schedule and "
        "requires single-task energy or spin-energy training with "
        "``training.validation_data``.",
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
    validate_full_validation_task(multi_task=multi_task)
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
