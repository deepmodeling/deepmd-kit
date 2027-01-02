# SPDX-License-Identifier: LGPL-3.0-or-later
"""Learning-rate constraints independent of the training budget."""

from collections.abc import (
    Mapping,
)
from numbers import (
    Integral,
)
from typing import (
    Any,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.tensors.dtypes import (
    is_finite_number,
)

WSD_DECAY_TYPES = ("inverse_linear", "cosine", "linear")


def require_learning_rate(config: Mapping[str, Any]) -> None:
    """Require a starting rate for training, including runs without warmup."""
    options = config.get("learning_rate")
    if not isinstance(options, Mapping) or options.get("start_lr") is None:
        raise ValueError(
            "Set learning_rate.start_lr to the learning rate after warmup."
        )


def training_stop_lr(options: dict[str, Any]) -> float | None:
    """Apply the training default only when no absolute or relative target is set."""
    if options.get("stop_lr") is None and options.get("stop_lr_ratio") is None:
        return 5e-8
    return options.get("stop_lr")


def validate_lr_options(
    *,
    start_lr: float | None,
    stop_lr: float | None,
    stop_lr_ratio: float | None,
    warmup_steps: int,
    warmup_ratio: float | None,
    warmup_start_factor: float,
) -> float:
    """Resolve the target and keep the loss interpolation factor in [0, 1]."""
    if not is_finite_number(start_lr) or start_lr <= 0:
        raise ValueError(
            f"learning_rate.start_lr ({start_lr!r}) must be positive and finite."
        )
    if stop_lr is not None and stop_lr_ratio is not None:
        raise ValueError(
            "stop_lr and stop_lr_ratio are mutually exclusive. "
            f"Got stop_lr={stop_lr}, stop_lr_ratio={stop_lr_ratio}."
        )
    if stop_lr_ratio is not None:
        if not is_finite_number(stop_lr_ratio) or not 0 <= stop_lr_ratio <= 1:
            raise ValueError(f"stop_lr_ratio ({stop_lr_ratio}) must be in [0, 1].")
        stop_lr = float(start_lr) * float(stop_lr_ratio)
    if stop_lr is None:
        raise ValueError("Either stop_lr or stop_lr_ratio must be provided.")
    if not is_finite_number(stop_lr) or not 0 <= stop_lr <= start_lr:
        raise ValueError(
            f"stop_lr ({stop_lr}) must be in [0, start_lr ({start_lr})]. "
            "Set stop_lr or stop_lr_ratio explicitly if the default is too large."
        )
    if warmup_steps != 0 and warmup_ratio is not None:
        raise ValueError(
            "warmup_steps and warmup_ratio are mutually exclusive. "
            f"Got warmup_steps={warmup_steps}, warmup_ratio={warmup_ratio}."
        )
    if (
        isinstance(warmup_steps, bool)
        or not isinstance(warmup_steps, Integral)
        or warmup_steps < 0
    ):
        raise ValueError(
            f"warmup_steps ({warmup_steps}) must be a non-negative integer."
        )
    if warmup_ratio is not None and (
        not is_finite_number(warmup_ratio) or not 0 <= warmup_ratio < 1
    ):
        raise ValueError(f"warmup_ratio ({warmup_ratio}) must be in [0, 1).")
    if not is_finite_number(warmup_start_factor) or not 0 <= warmup_start_factor <= 1:
        raise ValueError(
            f"warmup_start_factor ({warmup_start_factor}) must be in [0, 1]."
        )
    return float(stop_lr)


def validate_exp_decay(decay_steps: int, decay_rate: float | None) -> None:
    """Check the decay interval and multiplier before adapting them to the budget."""
    if (
        isinstance(decay_steps, bool)
        or not isinstance(decay_steps, Integral)
        or decay_steps <= 0
    ):
        raise ValueError(f"decay_steps ({decay_steps}) must be a positive integer.")
    if decay_rate is not None and (
        not is_finite_number(decay_rate) or not 0 < decay_rate <= 1
    ):
        raise ValueError(f"decay_rate ({decay_rate}) must be in (0, 1].")


def validate_wsd_decay(
    stop_lr: float, decay_phase_ratio: float, decay_type: str
) -> None:
    """Check the duration and shape of the final WSD phase."""
    if stop_lr <= 0:
        raise ValueError(f"stop_lr ({stop_lr}) must be positive for WSD.")
    if not is_finite_number(decay_phase_ratio) or not 0 < decay_phase_ratio <= 1:
        raise ValueError(f"decay_phase_ratio ({decay_phase_ratio}) must be in (0, 1].")
    if decay_type not in WSD_DECAY_TYPES:
        raise ValueError(
            f"decay_type must be one of {WSD_DECAY_TYPES}. Got decay_type={decay_type}."
        )


def _check_lr_args(data: dict[str, Any]) -> bool:
    """Check the supplied fields without deriving a step count or mutating input."""
    target = validate_lr_options(
        start_lr=data.get("start_lr"),
        stop_lr=data["stop_lr"],
        stop_lr_ratio=data["stop_lr_ratio"],
        warmup_steps=data["warmup_steps"],
        warmup_ratio=data["warmup_ratio"],
        warmup_start_factor=data["warmup_start_factor"],
    )
    kind = data["type"]
    if kind == "exp":
        validate_exp_decay(data["decay_steps"], data["decay_rate"])
    elif kind == "wsd":
        validate_wsd_decay(target, data["decay_phase_ratio"], data["decay_type"])
    return True


def _exponential_fields() -> list[Argument]:
    doc_decay_steps = (
        "Number of steps per decay interval. Let D be the number of steps "
        "after warmup. If ``decay_rate`` is omitted and the interval is at least D, "
        "training uses 100 steps for D of 1010 or more and ``floor(D / 100) + 1`` "
        "steps otherwise."
    )
    doc_decay_rate = (
        "Multiplier per interval in (0, 1]. With an explicit multiplier, "
        "``stop_lr`` sets a lower bound. Otherwise the schedule derives the "
        "multiplier using a target of at least ``min(1e-10, start_lr)``. A zero "
        "target therefore does not force the last update's rate to zero."
    )
    doc_smooth = (
        "Apply exponential decay at every step, with ``decay_steps`` as the time "
        "scale. Otherwise the rate changes only at interval boundaries."
    )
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


def _wsd_fields() -> list[Argument]:
    doc_decay_phase_ratio = (
        "Fraction of all training steps used for decay, in (0, 1]. The decay "
        "phase lasts at least one step and at most the steps remaining after warmup."
    )
    options = ", ".join(f"``{name}``" for name in WSD_DECAY_TYPES)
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
            doc=f"Decay rule for the final phase. Choose from {options}.",
        ),
    ]


def learning_rate_args(fold_subdoc: bool = False) -> Argument:
    doc_lr = (
        "Required for training. Set ``learning_rate.start_lr`` to the learning "
        "rate after warmup. Training uses the specified learning rate for any "
        "worker count and batch size."
    )
    doc_start_lr = "Positive, finite learning rate after warmup."
    doc_stop_lr = (
        "Target final learning rate between zero and ``start_lr``, strictly "
        "positive for WSD. Omit ``stop_lr`` when using ``stop_lr_ratio``. "
        "If both are omitted, training uses 5e-8."
    )
    doc_stop_lr_ratio = (
        "Set the target rate to ``start_lr * stop_lr_ratio`` with a ratio in "
        "[0, 1], strictly positive for WSD. Omit ``stop_lr`` "
        "when using this option."
    )
    doc_warmup_steps = (
        "Steps of linear warmup from ``warmup_start_factor * start_lr`` to "
        "``start_lr``. Leave at least one step after warmup. Omit ``warmup_ratio`` "
        "when using this option."
    )
    doc_warmup_ratio = (
        "Fraction of training steps in [0, 1) used for warmup, rounded down to a whole "
        "step. Omit ``warmup_steps`` when using this option."
    )
    doc_warmup_start_factor = (
        "Initial warmup rate as a fraction of ``start_lr`` in [0, 1]."
    )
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
    ]

    schedule = Variant(
        "type",
        [
            Argument(
                "exp",
                dict,
                _exponential_fields(),
                doc="After warmup, multiply the learning rate by a constant factor per interval.",
            ),
            Argument(
                "cosine",
                dict,
                doc="After warmup, follow a half cosine from ``start_lr`` to the target rate.",
            ),
            Argument(
                "wsd",
                dict,
                _wsd_fields(),
                doc="After warmup, keep the learning rate at ``start_lr`` until the final "
                "decay phase. Choose a positive target rate.",
            ),
        ],
        optional=True,
        default_tag="exp",
        doc="Learning rate schedule after warmup.",
    )
    return Argument(
        "learning_rate",
        dict,
        common_args,
        [schedule],
        doc=doc_lr,
        fold_subdoc=fold_subdoc,
        extra_check=_check_lr_args,
    )
