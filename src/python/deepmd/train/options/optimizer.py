# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical requirements shared by optimizer configuration and restart."""

from typing import (
    Any,
)

import numpy as np
from dargs import (
    Argument,
    Variant,
)

from deepmd.tensors.dtypes import (
    is_finite_number,
)


def validate_update_coefficients(
    *,
    momentum: float,
    weight_decay: float,
    lr_adjust: float,
    lr_adjust_coeff: float,
    adam_betas: tuple[float, float],
) -> None:
    """Check the interpolation, decay and scaling factors of HybridMuon."""
    if not is_finite_number(momentum) or not 0 <= momentum <= 1:
        raise ValueError(f"HybridMuon momentum must be in [0, 1], got {momentum}")
    for name, value in (
        ("weight_decay", weight_decay),
        ("lr_adjust_coeff", lr_adjust_coeff),
    ):
        if not is_finite_number(value) or value < 0:
            raise ValueError(
                f"HybridMuon {name} must be finite and nonnegative, got {value}"
            )
    if not is_finite_number(lr_adjust):
        raise ValueError(f"HybridMuon lr_adjust must be finite, got {lr_adjust}")
    # HybridMuon stores moments and bias corrections in FP32. Both Adam
    # coefficients must remain strictly below one in that precision.
    if len(adam_betas) != 2 or any(
        not is_finite_number(b) or not 0 <= b < 1 or np.float32(b) == 1
        for b in adam_betas
    ):
        raise ValueError(
            f"HybridMuon requires two Adam betas in [0, 1) at FP32 precision, got {adam_betas}"
        )


def validate_adam_coefficients(
    kind: str, *, betas: tuple[float, float], eps: float, weight_decay: float
) -> None:
    """Require a positive denominator even for parameters with zero gradient."""
    if len(betas) != 2:
        raise ValueError(f"{kind} requires two Adam coefficients, got {betas}.")
    for index, beta in enumerate(betas, start=1):
        if not is_finite_number(beta) or not 0 <= beta < 1:
            raise ValueError(
                f"{kind} optimizer.adam_beta{index} must be in [0, 1), got {beta}."
            )
    if not is_finite_number(eps) or eps <= 0:
        raise ValueError(
            f"{kind} optimizer.adam_eps must be finite and positive, got {eps}."
        )
    if not is_finite_number(weight_decay) or weight_decay < 0:
        raise ValueError(
            f"{kind} optimizer.weight_decay must be finite and nonnegative, got {weight_decay}."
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


def _check_optimizer(data: dict[str, Any]) -> bool:
    """Check coefficients after the selected optimizer supplies its defaults."""
    betas = (data["adam_beta1"], data["adam_beta2"])
    if data["type"] == "HybridMuon":
        validate_update_coefficients(
            momentum=data["momentum"],
            weight_decay=data["weight_decay"],
            lr_adjust=data["lr_adjust"],
            lr_adjust_coeff=data["lr_adjust_coeff"],
            adam_betas=betas,
        )
    else:
        validate_adam_coefficients(
            data["type"],
            betas=betas,
            eps=data["adam_eps"],
            weight_decay=data["weight_decay"],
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
        extra_check=_check_optimizer,
        doc="The optimizer definition.",
        fold_subdoc=fold_subdoc,
    )
