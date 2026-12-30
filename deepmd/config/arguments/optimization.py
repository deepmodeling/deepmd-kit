# SPDX-License-Identifier: LGPL-3.0-or-later
"""Learning rate schedules and optimizer settings."""

from typing import (
    Any,
)

from dargs import (
    Argument,
    Variant,
)

from .common import (
    supported_backends,
)
from .plugin import (
    ArgsPlugin,
)

lr_args_plugin = ArgsPlugin()


def _check_lr_stop_args(data: dict[str, Any]) -> bool:
    """
    Check that stop_lr and stop_lr_ratio are mutually exclusive.
    If neither is provided, set a default stop_lr for backward compatibility.

    Parameters
    ----------
    data : dict[str, Any]
        The learning rate configuration dictionary.

    Returns
    -------
    bool
        True if validation passes.

    Raises
    ------
    ValueError
        If both stop_lr and stop_lr_ratio are provided.
    """
    has_stop_lr = "stop_lr" in data and data["stop_lr"] is not None
    has_stop_lr_ratio = "stop_lr_ratio" in data and data["stop_lr_ratio"] is not None

    if has_stop_lr and has_stop_lr_ratio:
        raise ValueError(
            "stop_lr and stop_lr_ratio are mutually exclusive. "
            f"Got stop_lr={data['stop_lr']}, stop_lr_ratio={data['stop_lr_ratio']}"
        )
    # Set default stop_lr for backward compatibility (old default was 5e-8)
    if not has_stop_lr and not has_stop_lr_ratio:
        data["stop_lr"] = 5e-8
    return True


def _check_warmup_args(data: dict[str, Any]) -> bool:
    """
    Check that warmup_steps and warmup_ratio are mutually exclusive.

    Parameters
    ----------
    data : dict[str, Any]
        The learning rate configuration dictionary.

    Returns
    -------
    bool
        True if validation passes.

    Raises
    ------
    ValueError
        If both warmup_steps (non-zero) and warmup_ratio are provided.
    """
    # warmup_steps default is 0, so check for non-zero value
    has_warmup_steps = "warmup_steps" in data and data["warmup_steps"] != 0
    has_warmup_ratio = "warmup_ratio" in data and data["warmup_ratio"] is not None

    if has_warmup_steps and has_warmup_ratio:
        raise ValueError(
            "warmup_steps and warmup_ratio are mutually exclusive. "
            f"Got warmup_steps={data['warmup_steps']}, warmup_ratio={data['warmup_ratio']}"
        )
    return True


def _check_decay_steps_args(data: dict[str, Any]) -> bool:
    """
    Check that decay_steps is positive and decay_rate is valid for exponential learning rate.

    Parameters
    ----------
    data : dict[str, Any]
        The learning rate configuration dictionary.

    Returns
    -------
    bool
        True if validation passes.

    Raises
    ------
    ValueError
        If decay_steps is not positive.
        If decay_rate is not positive.
    """
    lr_type = data.get("type", "exp")
    if lr_type != "exp":
        return True

    decay_steps = data.get("decay_steps")
    if decay_steps is not None and decay_steps <= 0:
        raise ValueError(f"decay_steps ({decay_steps}) must be positive.")

    decay_rate = data.get("decay_rate")
    if decay_rate is not None and (decay_rate <= 0 or decay_rate > 1):
        raise ValueError(
            f"decay_rate ({decay_rate}) must be in (0, 1] for exponential decay."
        )
    return True


def _check_wsd_args(data: dict[str, Any]) -> bool:
    """
    Check WSD-specific learning rate arguments.

    Parameters
    ----------
    data : dict[str, Any]
        The learning rate configuration dictionary.

    Returns
    -------
    bool
        True if validation passes.

    Raises
    ------
    ValueError
        If the WSD-specific arguments are invalid.
    """
    lr_type = data.get("type", "exp")
    if lr_type != "wsd":
        return True

    start_lr = data.get("start_lr")
    if start_lr is not None and start_lr <= 0:
        raise ValueError(f"start_lr ({start_lr}) must be positive for WSD.")

    stop_lr = data.get("stop_lr")
    if stop_lr is not None and stop_lr <= 0:
        raise ValueError(f"stop_lr ({stop_lr}) must be positive for WSD.")

    stop_lr_ratio = data.get("stop_lr_ratio")
    if stop_lr_ratio is not None and stop_lr_ratio <= 0:
        raise ValueError(f"stop_lr_ratio ({stop_lr_ratio}) must be positive for WSD.")

    decay_phase_ratio = data.get("decay_phase_ratio")
    if decay_phase_ratio is not None and (
        decay_phase_ratio <= 0 or decay_phase_ratio > 1
    ):
        raise ValueError(f"decay_phase_ratio ({decay_phase_ratio}) must be in (0, 1].")

    decay_type = data.get("decay_type")
    if decay_type is not None and decay_type not in (
        "inverse_linear",
        "cosine",
        "linear",
    ):
        raise ValueError(
            f"decay_type must be one of {('inverse_linear', 'cosine', 'linear')}. Got decay_type={decay_type}."
        )
    return True


@lr_args_plugin.register(
    "exp", doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
)
def learning_rate_exp() -> list[Argument]:
    """
    Defines an exponential-decayed learning rate schedule with optional warmup.

    The learning rate starts at `start_lr` (after warmup) and decays exponentially
    to `stop_lr` over the training steps.
    """
    doc_decay_steps = (
        "The learning rate is decaying every this number of training steps. "
        "If decay_steps exceeds the decay phase steps (num_steps - warmup_steps) "
        "and decay_rate is not provided, it will be automatically adjusted to a "
        "sensible default value."
    )
    doc_decay_rate = (
        "The decay rate for the learning rate. "
        "If this is provided, it will be used directly as the decay rate for learning rate "
        "instead of calculating it through interpolation between start_lr and stop_lr."
    )
    doc_smooth = (
        "If True, use smooth exponential decay (lr decays continuously). "
        "If False (default), use stepped decay (lr decays every decay_steps)."
    )

    # Only exp-specific arguments (common args are outside Variant)
    return [
        Argument("decay_steps", int, optional=True, default=5000, doc=doc_decay_steps),
        Argument(
            "decay_rate",
            float,
            optional=True,
            default=None,
            doc=doc_decay_rate,
        ),
        Argument("smooth", bool, optional=True, default=False, doc=doc_smooth),
    ]


@lr_args_plugin.register(
    "cosine", doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
)
def learning_rate_cosine() -> list[Argument]:
    """
    Defines a cosine annealing learning rate schedule with optional warmup.

    The learning rate starts at `start_lr` (after warmup) and gradually
    decreases to `stop_lr` following a cosine curve over the training steps.
    """
    # Cosine annealing has no type-specific arguments
    # (common args like start_lr, stop_lr, warmup settings are outside Variant)
    return []


@lr_args_plugin.register(
    "wsd", doc=supported_backends("tf", "pt", "jax", "pd", "pt_expt", "tf2")
)
def learning_rate_wsd() -> list[Argument]:
    """
    Defines a warmup-stable-decay learning rate schedule with configurable
    decay rules.

    The learning rate stays at `start_lr` during the stable phase and then
    decays to `stop_lr` with the selected decay rule.
    """
    doc_decay_phase_ratio = (
        "The ratio of the decay phase to total training steps. "
        "The remaining post-warmup steps are used as the stable phase. "
        "Default is 0.1."
    )
    doc_decay_type = "The decay rule used in the decay phase. Supported values are `inverse_linear` (default), `cosine`, and `linear`."
    return [
        Argument(
            "decay_phase_ratio",
            float,
            optional=True,
            default=0.1,
            doc=doc_decay_phase_ratio,
        ),
        Argument(
            "decay_type",
            str,
            optional=True,
            default="inverse_linear",
            doc=doc_decay_type,
        ),
    ]


def learning_rate_variant_type_args() -> Variant:
    doc_lr = "The type of the learning rate."

    return Variant(
        "type",
        lr_args_plugin.get_all_argument(),
        optional=True,
        default_tag="exp",
        doc=doc_lr,
    )


def learning_rate_args(fold_subdoc: bool = False) -> Argument:
    doc_scale_by_worker = "When parallel training or batch size scaled, how to alter learning rate. Valid values are `linear`(default), `sqrt` or `none`."
    doc_lr = "The definition of learning rate"
    doc_start_lr = "The learning rate at the start of the training (after warmup)."
    doc_stop_lr = "The desired learning rate at the end of training. Mutually exclusive with stop_lr_ratio."
    doc_stop_lr_ratio = "The ratio of stop_lr to start_lr. stop_lr = start_lr * stop_lr_ratio. Mutually exclusive with stop_lr."
    doc_warmup_steps = (
        "The number of steps for learning rate warmup. "
        "During warmup, the learning rate increases linearly from "
        "warmup_start_factor * start_lr to start_lr. "
        "Mutually exclusive with warmup_ratio. Default is 0 (no warmup)."
    )
    doc_warmup_ratio = (
        "The ratio of warmup steps to total training steps. "
        "The actual number of warmup steps is int(warmup_ratio * num_steps)."
        "Mutually exclusive with warmup_steps."
    )
    doc_warmup_start_factor = (
        "The factor of start_lr for the initial warmup learning rate. "
        "The warmup learning rate starts from warmup_start_factor * start_lr. "
        "Default is 0.0, meaning the learning rate starts from zero."
    )

    def _check_lr_args(data: dict[str, Any]) -> bool:
        """Check learning rate argument constraints."""
        # Check stop_lr and stop_lr_ratio
        _check_lr_stop_args(data)
        # Check warmup_steps and warmup_ratio
        _check_warmup_args(data)
        # Check decay_steps and decay_rate
        _check_decay_steps_args(data)
        # Check WSD-specific arguments
        _check_wsd_args(data)
        return True

    # Common arguments for all learning rate types (outside Variant)
    common_args = [
        Argument("start_lr", float, optional=False, doc=doc_start_lr),
        Argument(
            "stop_lr",
            float,
            optional=True,
            default=None,
            doc=doc_stop_lr,
        ),
        Argument(
            "stop_lr_ratio",
            float,
            optional=True,
            default=None,
            doc=doc_stop_lr_ratio,
        ),
        Argument(
            "warmup_steps",
            int,
            optional=True,
            default=0,
            doc=doc_warmup_steps,
        ),
        Argument(
            "warmup_ratio",
            float,
            optional=True,
            default=None,
            doc=doc_warmup_ratio,
        ),
        Argument(
            "warmup_start_factor",
            float,
            optional=True,
            default=0.0,
            doc=doc_warmup_start_factor,
        ),
        Argument(
            "scale_by_worker",
            str,
            optional=True,
            default="linear",
            doc=doc_scale_by_worker,
        ),
    ]

    return Argument(
        "learning_rate",
        dict,
        common_args,
        [learning_rate_variant_type_args()],
        optional=True,
        doc=doc_lr,
        fold_subdoc=fold_subdoc,
        extra_check=_check_lr_args,
    )


opt_args_plugin = ArgsPlugin()

_OPTIMIZER_BACKENDS = {
    "Adam": ("tf", "pt", "jax", "pd", "pt_expt", "tf2"),
    "AdamW": ("pt", "jax", "pd", "pt_expt", "tf2"),
    "LKF": ("pt",),
    "AdaMuon": ("pt",),
    "HybridMuon": ("pt", "jax", "pt_expt"),
}


def validate_optimizer_backend(kind: str, backend: str) -> None:
    """Check the backend support declared for built-in optimizers."""
    if not isinstance(kind, str):
        raise ValueError(f"optimizer.type must be a string, got {kind!r}.")
    if kind in _OPTIMIZER_BACKENDS and backend not in _OPTIMIZER_BACKENDS[kind]:
        raise ValueError(
            f"Unsupported optimizer type: {kind} for the {backend} backend."
        )


@opt_args_plugin.register("Adam", doc=supported_backends(*_OPTIMIZER_BACKENDS["Adam"]))
def optimizer_adam() -> list[Argument]:
    doc_adam_beta1 = "Adam beta1 coefficient for first moment decay."
    doc_adam_beta2 = "Adam beta2 coefficient for second moment decay."
    doc_adam_eps = (
        "Adam epsilon, added for numerical stability. The default is PyTorch's own; "
        "recipes carried over from other frameworks sometimes assume a different one."
    )
    doc_weight_decay = (
        "Weight decay coefficient for Adam, applied as an L2 penalty to gradients."
    )
    return [
        Argument(
            "adam_beta1",
            float,
            optional=True,
            default=0.9,
            doc=supported_backends(*_OPTIMIZER_BACKENDS["Adam"]) + doc_adam_beta1,
        ),
        Argument(
            "adam_beta2",
            float,
            optional=True,
            default=0.999,
            doc=supported_backends(*_OPTIMIZER_BACKENDS["Adam"]) + doc_adam_beta2,
        ),
        Argument(
            "adam_eps",
            float,
            optional=True,
            default=1e-8,
            doc=supported_backends("jax", "pt_expt") + doc_adam_eps,
        ),
        Argument(
            "weight_decay",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("jax", "pt", "pd", "pt_expt") + doc_weight_decay,
        ),
    ]


@opt_args_plugin.register(
    "AdamW", doc=supported_backends(*_OPTIMIZER_BACKENDS["AdamW"])
)
def optimizer_adamw() -> list[Argument]:
    doc_adam_beta1 = "AdamW beta1 coefficient for first moment decay."
    doc_adam_beta2 = "AdamW beta2 coefficient for second moment decay."
    doc_adam_eps = (
        "AdamW epsilon, added for numerical stability. The default is PyTorch's own; "
        "recipes carried over from other frameworks sometimes assume a different one."
    )
    doc_weight_decay = "Decoupled weight decay coefficient for the AdamW optimizer."
    return [
        Argument(
            "adam_beta1",
            float,
            optional=True,
            default=0.9,
            doc=supported_backends(*_OPTIMIZER_BACKENDS["AdamW"]) + doc_adam_beta1,
        ),
        Argument(
            "adam_beta2",
            float,
            optional=True,
            default=0.999,
            doc=supported_backends(*_OPTIMIZER_BACKENDS["AdamW"]) + doc_adam_beta2,
        ),
        Argument(
            "adam_eps",
            float,
            optional=True,
            default=1e-8,
            doc=supported_backends("jax", "pt_expt") + doc_adam_eps,
        ),
        Argument(
            "weight_decay",
            float,
            optional=True,
            default=0.001,
            doc=supported_backends(*_OPTIMIZER_BACKENDS["AdamW"]) + doc_weight_decay,
        ),
    ]


@opt_args_plugin.register("LKF", doc=supported_backends(*_OPTIMIZER_BACKENDS["LKF"]))
def optimizer_lkf() -> list[Argument]:
    doc_kf_blocksize = "The blocksize for the Kalman filter."
    doc_kf_start_pref_e = (
        "The prefactor of energy loss at the start of Kalman filter updates."
    )
    doc_kf_limit_pref_e = (
        "The prefactor of energy loss at the end of training for Kalman filter updates."
    )
    doc_kf_start_pref_f = (
        "The prefactor of force loss at the start of Kalman filter updates."
    )
    doc_kf_limit_pref_f = (
        "The prefactor of force loss at the end of training for Kalman filter updates."
    )
    return [
        Argument(
            "kf_blocksize",
            int,
            optional=True,
            default=5120,
            doc=supported_backends("pt") + doc_kf_blocksize,
        ),
        Argument(
            "kf_start_pref_e",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt") + doc_kf_start_pref_e,
        ),
        Argument(
            "kf_limit_pref_e",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt") + doc_kf_limit_pref_e,
        ),
        Argument(
            "kf_start_pref_f",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt") + doc_kf_start_pref_f,
        ),
        Argument(
            "kf_limit_pref_f",
            float,
            optional=True,
            default=1.0,
            doc=supported_backends("pt") + doc_kf_limit_pref_f,
        ),
    ]


@opt_args_plugin.register(
    "AdaMuon", doc=supported_backends(*_OPTIMIZER_BACKENDS["AdaMuon"])
)
def optimizer_adamuon() -> list[Argument]:
    return [
        Argument(
            "momentum",
            float,
            optional=True,
            default=0.95,
            alias=["muon_momentum"],
            doc=supported_backends("pt")
            + "Momentum coefficient for AdaMuon optimizer.",
        ),
        Argument(
            "adam_beta1",
            float,
            optional=True,
            default=0.9,
            doc=supported_backends("pt")
            + "Adam beta1 coefficient for AdaMuon optimizer.",
        ),
        Argument(
            "adam_beta2",
            float,
            optional=True,
            default=0.95,
            doc=supported_backends("pt")
            + "Adam beta2 coefficient for AdaMuon optimizer.",
        ),
        Argument(
            "weight_decay",
            float,
            optional=True,
            default=0.001,
            doc=supported_backends("pt")
            + "Weight decay coefficient. Applied only to >=2D parameters (AdaMuon path).",
        ),
        Argument(
            "lr_adjust",
            float,
            optional=True,
            default=10.0,
            doc=supported_backends("pt")
            + "Learning rate adjustment factor for Adam (1D params). "
            "If lr_adjust <= 0: use match-RMS scaling (scale = lr_adjust_coeff * sqrt(max(m, n))), Adam uses lr directly. "
            "If lr_adjust > 0: use rectangular correction (scale = sqrt(max(1.0, m/n))), Adam uses lr/lr_adjust.",
        ),
        Argument(
            "lr_adjust_coeff",
            float,
            optional=True,
            default=0.2,
            doc=supported_backends("pt")
            + "Coefficient for match-RMS scaling. Only effective when lr_adjust <= 0.",
        ),
    ]


@opt_args_plugin.register(
    "HybridMuon",
    doc=supported_backends(*_OPTIMIZER_BACKENDS["HybridMuon"])
    + "HybridMuon optimizer (DeePMD-kit custom implementation). "
    + "This is a Hybrid optimizer that automatically combines Muon and Adam. "
    + "For matrix params: Muon update with Newton-Schulz based on selected muon_mode. "
    + "For 1D params: Standard Adam. "
    + "Name-based Adam routing is enabled: final effective parameter name segment containing 'bias' "
    + "or starting with 'adam_' (case-insensitive) always uses Adam (no weight decay); "
    + "segment starting with 'adamw_' (case-insensitive) uses AdamW-style decoupled decay. "
    + "Trailing numeric ParameterList indices are ignored when deriving the effective segment. "
    + "This is DIFFERENT from PyTorch's torch.optim.Muon which ONLY supports 2D parameters.",
)
def optimizer_hybrid_muon() -> list[Argument]:
    return [
        Argument(
            "momentum",
            float,
            optional=True,
            default=0.95,
            alias=["muon_momentum"],
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Momentum coefficient for HybridMuon optimizer (>=2D params). "
            "Used in Nesterov momentum update: m_t = beta*m_{t-1} + (1-beta)*g_t.",
        ),
        Argument(
            "adam_beta1",
            float,
            optional=True,
            default=0.9,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Adam beta1 coefficient for 1D parameters (biases, norms).",
        ),
        Argument(
            "adam_beta2",
            float,
            optional=True,
            default=0.95,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Adam beta2 coefficient for 1D parameters (biases, norms).",
        ),
        Argument(
            "weight_decay",
            float,
            optional=True,
            default=0.001,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Weight decay coefficient. Applied to Muon-routed parameters and "
            + "the AdamW-style decay path for matrix parameters.",
        ),
        Argument(
            "lr_adjust",
            float,
            optional=True,
            default=0.0,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Learning rate adjustment mode for HybridMuon scaling and Adam learning rate. "
            "If lr_adjust <= 0: use match-RMS scaling (scale = coeff*sqrt(max(m,n))), Adam uses lr directly. "
            "If lr_adjust > 0: use rectangular correction (scale = sqrt(max(1, m/n))), Adam uses lr/lr_adjust. "
            "Default is 0.0 (match-RMS scaling).",
        ),
        Argument(
            "lr_adjust_coeff",
            float,
            optional=True,
            default=0.18,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Coefficient for match-RMS scaling. Only effective when lr_adjust <= 0. "
            + "Default 0.18 follows DeepSeek-V4's calibration so Muon update RMS "
            + "matches AdamW's typical RMS; Moonlight's original recipe uses 0.2.",
        ),
        Argument(
            "muon_mode",
            str,
            optional=True,
            default="slice",
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Muon routing mode. "
            + "'2d': only effective-rank-2 params are eligible for Muon; effective rank >2 goes to AdamW-style decoupled decay path. "
            + "'flat': effective-rank >=2 params are flattened to matrix-view (prod(shape[:-1]), shape[-1]) for Muon. "
            + "'slice' (default): effective-rank >=3 params use per-slice Muon on the last two dimensions; no cross-slice mixing. "
            + "Routing uses effective shape after removing singleton dimensions.",
        ),
        Argument(
            "enable_gram",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Enable the compiled Gram Newton-Schulz path for rectangular Muon matrices. "
            + "Square matrices keep using the current standard Newton-Schulz path.",
        ),
        Argument(
            "flash_muon",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("pt", "pt_expt")
            + "Enable triton-accelerated Newton-Schulz orthogonalization. "
            "Requires triton and CUDA. Falls back to PyTorch implementation "
            "when triton is unavailable or running on CPU. Ignored when enable_gram is true.",
        ),
        Argument(
            "magma_muon",
            bool,
            optional=True,
            default=True,
            doc=supported_backends("jax", "pt", "pt_expt")
            + "Enable Magma-lite damping on the Muon route only. "
            "When enabled, HybridMuon computes momentum-gradient alignment "
            "per Muon block, applies EMA smoothing, and rescales Muon updates "
            "to improve stability. Adam/AdamW routes are unchanged.",
        ),
    ]


def optimizer_variant_type_args() -> Variant:
    doc_opt_type = "The type of optimizer to use."
    return Variant(
        "type",
        opt_args_plugin.get_all_argument(),
        optional=True,
        default_tag="Adam",
        doc=doc_opt_type,
    )


def optimizer_args(fold_subdoc: bool = False) -> Argument:
    doc_optimizer = (
        "The optimizer definition. See each type and parameter for backend support."
    )
    return Argument(
        "optimizer",
        dict,
        [],
        [optimizer_variant_type_args()],
        optional=True,
        doc=doc_optimizer,
        fold_subdoc=fold_subdoc,
    )
