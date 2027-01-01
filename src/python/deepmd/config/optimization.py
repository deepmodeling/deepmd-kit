# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical requirements shared by optimizer configuration and restart."""

import numpy as np

from deepmd.numeric import (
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
