# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Attention utilities for DPA4/SeZM message passing.

This module implements the destination-wise envelope-gated softmax used by the
SO(2) attention path in the SeZM descriptor.
"""

from __future__ import (
    annotations,
)

import math
from typing import (
    Any,
)

import array_api_compat

from deepmd.dpmodel.definition.precision import (
    is_half_precision,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
    node_rows,
    sum_to_nodes,
)
from deepmd.dpmodel.nn.layers.activation import (
    softplus_t,
)
from deepmd.tensors.array_api import (
    xp_maximum_at,
    xp_stop_gradient,
)


def inverse_softplus(value: float) -> float:
    """Return the raw parameter whose softplus is ``value``.

    Parameters
    ----------
    value : float
        A positive target value of ``softplus(raw) = log(1 + exp(raw))``.

    Returns
    -------
    float
        ``log(exp(value) - 1)``, evaluated as ``value + log(1 - exp(-value))``
        so that it stays finite for large values.

    Raises
    ------
    ValueError
        If ``value`` is not positive.
    """
    if not value > 0.0:
        raise ValueError(f"The target softplus output must be positive, got {value}.")
    return value + math.log(-math.expm1(-value))


def segment_envelope_gated_softmax(
    logits: Any,
    edge_env: Any,
    dst: Any,
    n_nodes: int,
    z_bias_raw: Any,
    eps: float,
    accumulation_dtype: Any = None,
) -> Any:
    """
    Compute destination-wise envelope-gated softmax attention.

    The physical mass of an edge is ``edge_env**2 * exp(logits)`` and the
    denominator of its destination is the sum of the edge masses plus the
    positive null mass ``softplus(z_bias_raw) + eps``. An edge whose envelope
    is zero is therefore absent from both.

    Parameters
    ----------
    logits
        Attention logits with shape (E, F, H).
    edge_env
        Cutoff envelope weights with shape (E, 1) or (E,), zero on invalid slots.
    dst
        Destination node indices with shape (E,). Edges may appear in any order.
    n_nodes
        Number of nodes.
    z_bias_raw
        Unconstrained denominator bias with shape (F, H).
        Softplus is applied to keep the bias strictly positive.
    eps
        Small positive floor added to the physical null mass.
    accumulation_dtype
        Precision of the destination sums and their adjoints. Defaults to
        the softmax compute precision.

    Returns
    -------
    Array
        Normalized edge weights with shape (E, F, H). Zero on invalid slots.
    """
    xp = array_api_compat.array_namespace(logits)
    n_edge, n_focus, n_head = logits.shape
    n_channel = n_focus * n_head
    device = logits.device
    input_dtype = logits.dtype
    promote = is_half_precision(input_dtype)
    compute_dtype = xp.float32 if promote else input_dtype
    dst = xp.astype(dst, xp.int64, copy=False)

    # === Step 1. Choose the detached per-segment shift ===
    # Use log(edge_env) only to pick the detached shift m; squaring
    # exp(0.5 * (logits - m)) * edge_env keeps first and second derivatives
    # finite and accurate when edge_env is representable but edge_env**2
    # underflows.
    logits_2d = xp.astype(
        xp.reshape(logits, (n_edge, n_channel)), compute_dtype, copy=False
    )
    edge_env_1d = xp.astype(xp.reshape(edge_env, (n_edge,)), compute_dtype, copy=False)
    edge_positive = edge_env_1d > 0.0
    one = xp.ones((), dtype=compute_dtype, device=device)
    safe_env = xp.where(edge_positive, edge_env_1d, one)
    log_weight = 2.0 * xp.log(safe_env)

    effective_logits = logits_2d + log_weight[:, None]
    minus_inf = xp.full((), float("-inf"), dtype=compute_dtype, device=device)
    effective_logits = xp.where(
        edge_positive[:, None],
        effective_logits,
        minus_inf,
    )
    null_mass = xp.reshape(
        softplus_t(xp.astype(z_bias_raw, compute_dtype, copy=False)) + float(eps),
        (1, n_channel),
    )
    null_logit = xp.log(null_mass)

    # === Step 2. Destination-wise max including the physical null mass ===
    # The null initialization keeps empty and all-masked segments finite.
    # The normalization is identically shift-invariant, so detaching the
    # shift keeps scatter_reduce out of first- and second-order graphs.
    group_max = xp_maximum_at(
        xp.zeros((n_nodes, n_channel), dtype=compute_dtype, device=device) + null_logit,
        dst,
        effective_logits,
    )  # (N, n_channel)
    group_max = xp_stop_gradient(group_max)
    edge_max = xp.take(group_max, dst, axis=0)

    # === Step 3. Normalize edge and null masses in the shared shifted frame ===
    relative = logits_2d - edge_max
    scale = xp.exp(0.5 * xp.where(edge_positive[:, None], relative, minus_inf))
    edge_exp = (scale * safe_env[:, None]) ** 2
    denom_sum = sum_to_nodes(edge_exp, dst, n_nodes, accumulation_dtype)
    denominator = denom_sum + xp.exp(null_logit - group_max)
    alpha = edge_exp / node_rows(denominator, dst, accumulation_dtype)
    if promote:
        alpha = xp.astype(alpha, input_dtype)
    return xp.reshape(alpha, (n_edge, n_focus, n_head))
