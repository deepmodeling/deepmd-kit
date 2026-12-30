# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Utility helpers for the DPA4/SeZM descriptor package.

This module provides small numerical helpers and dtype conversion utilities
shared across the SeZM descriptor implementation.
"""

from __future__ import (
    annotations,
)

import math
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.precision import (
    is_half_precision,
)

ATTN_RES_MODES = ("none", "independent", "dependent")
RADIAL_SO2_MODES = ("none", "degree", "degree_channel")
SO3_READOUT_MODES = ("none", "glu", "mlp")


def normalize_mode(
    name: str, value: str, choices: tuple[str, ...] = ATTN_RES_MODES
) -> str:
    """Normalize a descriptor mode and check its supported values."""
    mode = str(value).lower()
    if mode not in choices:
        allowed = ", ".join(map(repr, choices))
        raise ValueError(f"`{name}` must be one of {allowed}, got {value!r}")
    return mode


def parse_depth_attn_res(full_attn_res: str, block_attn_res: str) -> tuple[str, str]:
    """Resolve mutually exclusive unit and block histories."""
    full = normalize_mode("full_attn_res", full_attn_res)
    block = normalize_mode("block_attn_res", block_attn_res)
    if full != "none" and block != "none":
        raise ValueError("`full_attn_res` and `block_attn_res` cannot both be enabled")
    return full, block


def init_trunc_normal_fan_in_out(
    weight: np.ndarray,
    seed: int | list[int] | None,
    scale: float = 1.0,
) -> None:
    """Initialize weight with truncated normal distribution.

    Uses Xavier-like variance scaling: std = scale / sqrt(fan_in + fan_out).
    Truncation at +/-3*std prevents extreme outliers.

    Parameters
    ----------
    weight : np.ndarray
        Weight matrix with shape (in_features, out_features).
    seed : int | list[int] | None
        Random seed for reproducibility.
    scale : float, default=1.0
        Multiplicative scale factor in the standard deviation numerator.
    """
    if weight.ndim != 2:
        raise ValueError("`weight` must be a 2D tensor")
    if scale <= 0:
        raise ValueError("`scale` must be positive")
    fan_in, fan_out = weight.shape
    std = float(scale) / math.sqrt(fan_in + fan_out)
    rng = np.random.default_rng(seed)
    # Rejection sampling reproduces the truncated normal on [-3*std, 3*std].
    values = rng.normal(0.0, std, size=weight.shape)
    out_of_bounds = np.abs(values) > 3.0 * std
    while out_of_bounds.any():
        values[out_of_bounds] = rng.normal(
            0.0, std, size=int(np.count_nonzero(out_of_bounds))
        )
        out_of_bounds = np.abs(values) > 3.0 * std
    weight[...] = values.astype(weight.dtype, copy=False)


def safe_norm(x: Any, eps: float = 1e-7) -> Any:
    """
    Compute vector norm with smooth epsilon regularization.

    Uses float32 for computation when input is fp16/bf16.

    Parameters
    ----------
    x : Array
        Vectors with shape (..., D).
    eps : float
        Lower bound for the norm.

    Returns
    -------
    Array
        Regularized norms with shape (..., 1).
    """
    xp = array_api_compat.array_namespace(x)
    in_dtype = x.dtype
    promote = is_half_precision(in_dtype)
    if promote:
        x = xp.astype(x, xp.float32)
    eps_sq = float(eps) * float(eps)
    norm = xp.sqrt(xp.sum(x * x, axis=-1, keepdims=True) + eps_sq)
    if promote:
        norm = xp.astype(norm, in_dtype)
    return norm
