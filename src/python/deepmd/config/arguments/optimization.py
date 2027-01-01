# SPDX-License-Identifier: LGPL-3.0-or-later
"""Learning rate schedules and optimizer settings."""

from typing import (
    Any,
)

from dargs import (
    Argument,
    Variant,
)

from deepmd.config.learning_rate import (
    WSD_DECAY_TYPES,
    training_stop_lr,
    validate_exp_decay,
    validate_lr_options,
    validate_wsd_decay,
)
from deepmd.config.optimization import (
    validate_adam_coefficients,
    validate_update_coefficients,
)

from .plugin import (
    ArgsPlugin,
    ComponentVariant,
)

lr_args_plugin = ArgsPlugin()


def _check_lr_args(data: dict[str, Any]) -> bool:
    """Check the supplied fields without deriving a step count or mutating input."""
    target = validate_lr_options(
        start_lr=data.get("start_lr"),
        stop_lr=training_stop_lr(data),
        stop_lr_ratio=data.get("stop_lr_ratio"),
        warmup_steps=data.get("warmup_steps", 0),
        warmup_ratio=data.get("warmup_ratio"),
        warmup_start_factor=data.get("warmup_start_factor", 0.0),
    )
    kind = data.get("type", "exp")
    if kind == "exp":
        validate_exp_decay(data.get("decay_steps", 5000), data.get("decay_rate"))
    elif kind == "wsd":
        validate_wsd_decay(
            target,
            data.get("decay_phase_ratio", 0.1),
            data.get("decay_type", "inverse_linear"),
        )
    return True


@lr_args_plugin.register(
    "exp",
    doc="After warmup, multiply the learning rate by a constant factor per interval.",
)
def learning_rate_exp() -> list[Argument]:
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


@lr_args_plugin.register(
    "cosine",
    doc="After warmup, follow a half cosine from ``start_lr`` to the target rate.",
)
def learning_rate_cosine() -> list[Argument]:
    return []


@lr_args_plugin.register(
    "wsd",
    doc="After warmup, keep the learning rate at ``start_lr`` until the final "
    "decay phase. Choose a positive target rate.",
)
def learning_rate_wsd() -> list[Argument]:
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


def learning_rate_variant_type_args() -> Variant:
    return ComponentVariant(
        lr_args_plugin,
        default_tag="exp",
        doc="Learning rate schedule after warmup.",
    )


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

    return Argument(
        "learning_rate",
        dict,
        common_args,
        [learning_rate_variant_type_args()],
        doc=doc_lr,
        fold_subdoc=fold_subdoc,
        extra_check=_check_lr_args,
    )


def _adam_arguments(name: str, decay_doc: str) -> list[Argument]:
    return [
        Argument(
            "adam_beta1",
            float,
            optional=True,
            default=0.9,
            doc=f"{name} beta1 coefficient for first moment decay.",
        ),
        Argument(
            "adam_beta2",
            float,
            optional=True,
            default=0.999,
            doc=f"{name} beta2 coefficient for second moment decay.",
        ),
        Argument(
            "adam_eps",
            float,
            optional=True,
            default=1e-8,
            doc="Epsilon added to the denominator for numerical stability.",
        ),
        Argument("weight_decay", float, optional=True, default=0.0, doc=decay_doc),
    ]


def _muon_arguments() -> list[Argument]:
    return [
        Argument(
            "momentum",
            float,
            optional=True,
            default=0.95,
            alias=["muon_momentum"],
            doc="Momentum coefficient for parameters updated by Muon.",
        ),
        Argument(
            "adam_beta1",
            float,
            optional=True,
            default=0.9,
            doc="First moment decay coefficient for Adam and AdamW.",
        ),
        Argument(
            "adam_beta2",
            float,
            optional=True,
            default=0.95,
            doc="Second moment decay coefficient for Adam and AdamW.",
        ),
        Argument(
            "weight_decay",
            float,
            optional=True,
            default=0.001,
            doc="Decoupled weight decay coefficient for Muon and AdamW.",
        ),
        Argument(
            "lr_adjust",
            float,
            optional=True,
            default=0.0,
            doc="For a matrix with m rows and n columns, scale the Muon update "
            "by ``lr_adjust_coeff * sqrt(max(m, n))`` if ``lr_adjust <= 0``. "
            "For positive ``lr_adjust``, use ``sqrt(max(1, m/n))`` and divide "
            "the Adam and AdamW learning rates by ``lr_adjust``.",
        ),
        Argument(
            "lr_adjust_coeff",
            float,
            optional=True,
            default=0.18,
            doc="Muon scaling coefficient used when ``lr_adjust <= 0``.",
        ),
        Argument(
            "muon_mode",
            str,
            optional=True,
            default="slice",
            doc="How Muon treats eligible tensors after removing singleton "
            "dimensions. `2d` applies Muon only to matrices and AdamW to "
            "higher-rank tensors. `flat` combines all leading dimensions "
            "into one matrix dimension. `slice` applies Muon independently "
            "to matrices along the final two dimensions.",
        ),
        Argument(
            "enable_gram",
            bool,
            optional=True,
            default=True,
            doc="Use Gram Newton-Schulz for rectangular matrices and standard "
            "Newton-Schulz for square matrices.",
        ),
        Argument(
            "flash_muon",
            bool,
            optional=True,
            default=True,
            doc="When ``enable_gram`` is false, use Triton for eligible matrices on "
            "NVIDIA GPUs with native BF16 support. Other cases use PyTorch.",
        ),
        Argument(
            "magma_muon",
            bool,
            optional=True,
            default=True,
            doc="Scale each Muon update using a smoothed momentum-gradient "
            "alignment score for its matrix slice. Adam and AdamW updates are "
            "unaffected.",
        ),
    ]


def _check_optimizer(choice: Argument, data: dict[str, Any]) -> bool:
    """Validate a complete set of coefficients, including omitted defaults."""
    data = choice.normalize_value(data)
    betas = (data["adam_beta1"], data["adam_beta2"])
    if choice.name == "HybridMuon":
        validate_update_coefficients(
            momentum=data["momentum"],
            weight_decay=data["weight_decay"],
            lr_adjust=data["lr_adjust"],
            lr_adjust_coeff=data["lr_adjust_coeff"],
            adam_betas=betas,
        )
    else:
        validate_adam_coefficients(
            betas=betas, eps=data["adam_eps"], weight_decay=data["weight_decay"]
        )
    return True


def optimizer_args(fold_subdoc: bool = False) -> Argument:
    optimizer = Variant(
        "type",
        [
            Argument(
                "Adam",
                dict,
                _adam_arguments(
                    "Adam", "Weight decay applied as an L2 penalty to gradients."
                ),
                doc="Adam applies weight decay as an L2 penalty.",
            ),
            Argument(
                "AdamW",
                dict,
                _adam_arguments("AdamW", "Decoupled weight decay coefficient."),
                doc="AdamW decouples weight decay from the gradient update.",
            ),
            Argument(
                "HybridMuon",
                dict,
                _muon_arguments(),
                doc="HybridMuon applies Muon to eligible matrices and Adam to vectors. "
                "The model can assign specific parameters to Adam or AdamW, including "
                "biases and sparsely updated embedding tables. Shared parameters use "
                "one update rule across all tasks.",
            ),
        ],
        optional=True,
        default_tag="Adam",
        doc="The type of optimizer to use.",
    )
    return Argument(
        "optimizer",
        dict,
        [],
        [optimizer],
        optional=True,
        default={"type": optimizer.default_tag},
        extra_check=lambda data: _check_optimizer(optimizer.get_choice(data), data),
        doc="The optimizer definition.",
        fold_subdoc=fold_subdoc,
    )
