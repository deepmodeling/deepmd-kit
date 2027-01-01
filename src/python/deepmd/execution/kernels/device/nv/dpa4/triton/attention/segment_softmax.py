# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
# ruff: noqa: ANN001, ANN202
r"""Fused destination-segmented softmax for the SeZM attention weights.

The attention path normalizes per-edge logits over each destination node's
incoming edges together with a per-channel null mass (see
``segment_envelope_gated_softmax``).  Expressed in ATen the forward is a
``scatter_reduce`` / ``scatter_add`` / ``index_select`` chain whose backward
and second order the force-loss trace expands into a dozen materialized
surfaces and serialized scatters per convolution block.  This module runs the
whole normalization as one CSR-segmented operator per direction: one kernel
for the forward, one for the first-order backward, one for the second order,
each walking the destination-sorted edge list the flash aggregation already
maintains.

Mathematics
-----------
Per destination segment and channel, with :math:`l_e` the effective logit
(:math:`\text{logit}_e + 2\ln \text{env}_e`; edges with a non-positive
envelope are excluded), :math:`l_0` the null logit, and
:math:`w = \exp(l - m)` in the shared shifted frame,

.. math::

    \alpha_e = w_e / D, \qquad D = w_0 + \textstyle\sum_e w_e .

First order, given the output cotangent :math:`\bar g_e` and
:math:`S = \sum_e \alpha_e \bar g_e`:

.. math::

    \partial l_e = \alpha_e (\bar g_e - S), \qquad
    \partial l_0 = -\alpha_0 S, \qquad
    \partial \text{env}_e = \partial l_e \cdot 2 / \text{env}_e .

Second order, given cotangents :math:`h_e` of :math:`\partial l_e`,
:math:`h^{env}_e` of :math:`\partial \text{env}_e` and :math:`h_0` of
:math:`\partial l_0`.  The envelope cotangent first folds onto the logit
cotangent, :math:`h_e \mathrel{+}= h^{env}_e \cdot 2/\text{env}_e`, leaving a
direct curvature term :math:`-h^{env}_e \, \partial l_e \cdot
2/\text{env}_e^2` on the envelope.  With the segment scalars

.. math::

    T = \textstyle\sum_e h_e \alpha_e, \quad
    U = \textstyle\sum_e h_e \alpha_e \bar g_e, \quad
    Q = U - 2TS - 2 h_0 \alpha_0 S,

the gradients are

.. math::

    \partial \bar g_e &= \alpha_e (h_e - T - h_0 \alpha_0), \\
    q_e &= h_e \bar g_e - h_e S - (T + h_0 \alpha_0) \bar g_e, \\
    \partial l_e &= \alpha_e (q_e - Q), \qquad
    \partial l_0 = \alpha_0 (-h_0 S - Q).

Being the highest order required, nothing differentiates the second-order
body in turn.

Layout contract
---------------
Channels are the trailing axis with width ``C = F * H`` (a handful in
production). Each program owns one destination segment and holds the channel
vector in registers. The forward saves the weights and per-node log normalizer.
A positive envelope can have a squared mass below the working precision.
The adjoints evaluate the ratios of weight to envelope before contraction
to retain the slope and curvature of such edges.
"""

from __future__ import (
    annotations,
)

import torch
from torch import (
    Tensor,
)
from torch._subclasses.fake_tensor import (
    is_fake,
)
from torch.library import (
    wrap_triton,
)

from deepmd.execution.compile.fx import (
    stop_gradient,
)
from deepmd.execution.kernels.device.nv.launch.triton_operands import (
    TRITON_AVAILABLE,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)

__all__ = [
    "MAX_CHANNELS",
    "segment_softmax",
]

MAX_CHANNELS = 16
_SEG_BLOCK = 32  # edges reduced per inner tile; segments iterate in tiles


def _segment_softmax_reference(
    logits: Tensor,
    edge_env: Tensor,
    null_logit: Tensor,
    dst: Tensor,
    n_nodes: int,
) -> tuple[Tensor, Tensor]:
    """Eager ground truth: the scatter/gather softmax with a null mass.

    Parameters
    ----------
    logits : Tensor
        Attention logits with shape ``(E, C)``, float32.
    edge_env : Tensor
        Cutoff envelope with shape ``(E,)``, float32; non-positive entries
        exclude the edge.
    null_logit : Tensor
        Per-channel null logit with shape ``(C,)``, float32.
    dst : Tensor
        Destination node index with shape ``(E,)``.
    n_nodes : int
        Number of destination nodes.

    Returns
    -------
    tuple[Tensor, Tensor]
        Normalized edge and null weights with shapes (E, C) and (N, C).
    """
    n_edge, n_channel = logits.shape
    dtype = torch.promote_types(
        logits.dtype, torch.promote_types(edge_env.dtype, null_logit.dtype)
    )
    logits = logits.to(dtype=dtype)
    edge_env = edge_env.to(dtype=dtype)
    null_logit = null_logit.to(dtype=dtype)
    positive = edge_env > 0.0
    safe_env = torch.where(positive, edge_env, torch.ones_like(edge_env))
    eff = torch.where(
        positive.unsqueeze(1),
        logits + 2.0 * torch.log(safe_env).unsqueeze(1),
        torch.full_like(logits, float("-inf")),
    )
    dst_index = dst.reshape(n_edge, 1).expand(n_edge, n_channel)
    group_max = null_logit.expand(n_nodes, n_channel).clone()
    group_max = torch.scatter_reduce(
        group_max, 0, dst_index, eff, reduce="amax", include_self=True
    )
    # Form the square last so that autograd retains the slope and curvature
    # when the envelope itself is representable but its square underflows.
    shift = stop_gradient(group_max)
    relative = logits - shift.index_select(0, dst)
    scale = torch.exp(0.5 * torch.where(positive[:, None], relative, -torch.inf))
    edge_exp = (scale * safe_env[:, None]).square()
    denom = torch.zeros(n_nodes, n_channel, dtype=dtype, device=logits.device)
    denom = torch.scatter_add(denom, 0, dst_index, edge_exp)
    null_mass = torch.exp(null_logit.unsqueeze(0) - shift)
    denom = denom + null_mass
    return edge_exp / denom.index_select(0, dst), null_mass / denom


if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _segment_logits(
        logits_ptr, env_ptr, order_ptr, tile, offs, end, nc, c_mask, C: tl.constexpr
    ):
        """Mask inactive logits but keep all real edges for the final store."""
        idx = tile + offs
        e_mask = idx < end
        edge = tl.load(order_ptr + idx, mask=e_mask, other=0).to(tl.int64)
        env = tl.load(env_ptr + edge, mask=e_mask, other=0.0)
        active = e_mask & (env > 0.0)
        lw = 2.0 * tl.log(tl.where(active, env, 1.0))
        lg = tl.load(
            logits_ptr + edge[:, None] * C + nc[None, :],
            mask=active[:, None] & c_mask[None, :],
            other=float("-inf"),
        )
        eff = tl.where(active[:, None], lg + lw[:, None], float("-inf"))
        return edge, e_mask, eff

    @triton.jit
    def _seg_softmax_fwd_kernel(
        logits_ptr,  # (E, C) attention logits
        env_ptr,  # (E,) cutoff envelope
        null_ptr,  # (C,) null logit
        order_ptr,  # (E,) destination-sorted edge order
        rowptr_ptr,  # (N + 1,) CSR row pointers
        alpha_ptr,  # (E, C) output weights
        anull_ptr,  # (N, C) output null weights
        log_z_ptr,  # (N, C) unshifted log normalizer
        C: tl.constexpr,
        CP: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """One program per destination segment: max, denominator, weights."""
        node = tl.program_id(0).to(tl.int64)
        beg = tl.load(rowptr_ptr + node).to(tl.int64)
        end = tl.load(rowptr_ptr + node + 1).to(tl.int64)

        nc = tl.arange(0, CP)
        c_mask = nc < C
        null = tl.load(null_ptr + nc, mask=c_mask, other=0.0)

        # === Pass 1. Segment maximum in the shared shifted frame ===
        m = null
        offs = tl.arange(0, BLOCK_E)
        for tile in range(beg, end, BLOCK_E):
            edge, e_mask, eff = _segment_logits(
                logits_ptr, env_ptr, order_ptr, tile, offs, end, nc, c_mask, C
            )
            m = tl.maximum(m, tl.max(eff, axis=0))

        # === Pass 2. Denominator including the null mass ===
        denom = tl.exp(null - m)
        for tile in range(beg, end, BLOCK_E):
            edge, e_mask, eff = _segment_logits(
                logits_ptr, env_ptr, order_ptr, tile, offs, end, nc, c_mask, C
            )
            denom += tl.sum(tl.exp(eff - m[None, :]), axis=0)

        tl.store(anull_ptr + node * C + nc, tl.exp(null - m) / denom, mask=c_mask)
        tl.store(log_z_ptr + node * C + nc, m + tl.log(denom), mask=c_mask)

        # === Pass 3. Normalized weights ===
        for tile in range(beg, end, BLOCK_E):
            edge, e_mask, eff = _segment_logits(
                logits_ptr, env_ptr, order_ptr, tile, offs, end, nc, c_mask, C
            )
            alpha = tl.exp(eff - m[None, :]) / denom[None, :]
            tl.store(
                alpha_ptr + edge[:, None] * C + nc[None, :],
                alpha,
                mask=e_mask[:, None] & c_mask[None, :],
            )

    @triton.jit
    def _weight_over_env(alpha, env, logits_ptr, offset, log_z, mask):
        """Recover the unsquared scale when the FP32 mass loses precision."""
        live = mask & (env[:, None] > 0.0)
        tiny = live & (alpha < 2.0**-126)
        logits = tl.load(logits_ptr + offset, mask=tiny, other=0.0)
        scale = tl.exp(logits - log_z[None, :])
        ratio = alpha / tl.where(live, env[:, None], 1.0)
        return tl.where(tiny, scale * env[:, None], ratio), tiny, scale

    @triton.jit
    def _seg_softmax_bwd_kernel(
        galpha_ptr,  # (E, C) output cotangent
        alpha_ptr,  # (E, C) saved weights
        anull_ptr,  # (N, C) saved null weights
        log_z_ptr,
        logits_ptr,
        env_ptr,  # (E,) cutoff envelope
        order_ptr,
        rowptr_ptr,
        glogit_ptr,  # (E, C) logit gradient
        genv_ptr,  # (E,) envelope gradient
        gnull_ptr,  # (N, C) per-node null-logit gradient
        C: tl.constexpr,
        CP: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """First order: ``glogit = alpha * (galpha - S)`` per segment."""
        node = tl.program_id(0).to(tl.int64)
        beg = tl.load(rowptr_ptr + node).to(tl.int64)
        end = tl.load(rowptr_ptr + node + 1).to(tl.int64)

        nc = tl.arange(0, CP)
        c_mask = nc < C
        offs = tl.arange(0, BLOCK_E)

        # === Pass 1. S = sum(alpha * galpha) ===
        s_vec = tl.zeros((CP,), dtype=tl.float32)
        for tile in range(beg, end, BLOCK_E):
            idx = tile + offs
            e_mask = idx < end
            edge = tl.load(order_ptr + idx, mask=e_mask, other=0).to(tl.int64)
            em = e_mask[:, None] & c_mask[None, :]
            alpha = tl.load(
                alpha_ptr + edge[:, None] * C + nc[None, :], mask=em, other=0.0
            )
            galpha = tl.load(
                galpha_ptr + edge[:, None] * C + nc[None, :], mask=em, other=0.0
            )
            s_vec += tl.sum(alpha * galpha, axis=0)

        anull = tl.load(anull_ptr + node * C + nc, mask=c_mask, other=0.0)
        tl.store(gnull_ptr + node * C + nc, -anull * s_vec, mask=c_mask)

        log_z = tl.load(log_z_ptr + node * C + nc, mask=c_mask, other=0.0)

        # === Pass 2. Per-edge gradients ===
        for tile in range(beg, end, BLOCK_E):
            idx = tile + offs
            e_mask = idx < end
            edge = tl.load(order_ptr + idx, mask=e_mask, other=0).to(tl.int64)
            em = e_mask[:, None] & c_mask[None, :]
            alpha = tl.load(
                alpha_ptr + edge[:, None] * C + nc[None, :], mask=em, other=0.0
            )
            galpha = tl.load(
                galpha_ptr + edge[:, None] * C + nc[None, :], mask=em, other=0.0
            )
            glogit = alpha * (galpha - s_vec[None, :])
            tl.store(glogit_ptr + edge[:, None] * C + nc[None, :], glogit, mask=em)
            env = tl.load(env_ptr + edge, mask=e_mask, other=1.0)
            ratio, _, _ = _weight_over_env(
                alpha, env, logits_ptr, edge[:, None] * C + nc[None, :], log_z, em
            )
            genv = 2.0 * tl.sum(ratio * (galpha - s_vec[None, :]), axis=1)
            tl.store(genv_ptr + edge, genv, mask=e_mask)

    @triton.jit
    def _seg_softmax_2nd_kernel(
        h_ptr,  # (E, C) cotangent of the logit gradient
        henv_ptr,  # (E,) cotangent of the envelope gradient
        hnull_ptr,  # (N, C) cotangent of the null-logit gradient
        galpha_ptr,  # (E, C) output cotangent of the layer
        alpha_ptr,  # (E, C) saved weights
        anull_ptr,  # (N, C) saved null weights
        log_z_ptr,
        logits_ptr,
        env_ptr,  # (E,) cutoff envelope
        order_ptr,
        rowptr_ptr,
        dgalpha_ptr,  # (E, C) gradient w.r.t. galpha
        dlogit_ptr,  # (E, C) gradient w.r.t. the logits
        denv_ptr,  # (E,) gradient w.r.t. the envelope
        dnull_ptr,  # (N, C) per-node gradient w.r.t. the null logit
        C: tl.constexpr,
        CP: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Second order of the segmented softmax backward (see module docs)."""
        node = tl.program_id(0).to(tl.int64)
        beg = tl.load(rowptr_ptr + node).to(tl.int64)
        end = tl.load(rowptr_ptr + node + 1).to(tl.int64)

        nc = tl.arange(0, CP)
        c_mask = nc < C
        offs = tl.arange(0, BLOCK_E)

        log_z = tl.load(log_z_ptr + node * C + nc, mask=c_mask, other=0.0)

        # === Pass 1. Segment scalars S, T, U ===
        s_vec = tl.zeros((CP,), dtype=tl.float32)
        t_vec = tl.zeros((CP,), dtype=tl.float32)
        u_vec = tl.zeros((CP,), dtype=tl.float32)
        for tile in range(beg, end, BLOCK_E):
            idx = tile + offs
            e_mask = idx < end
            edge = tl.load(order_ptr + idx, mask=e_mask, other=0).to(tl.int64)
            em = e_mask[:, None] & c_mask[None, :]
            alpha = tl.load(
                alpha_ptr + edge[:, None] * C + nc[None, :], mask=em, other=0.0
            )
            galpha = tl.load(
                galpha_ptr + edge[:, None] * C + nc[None, :], mask=em, other=0.0
            )
            h = tl.load(h_ptr + edge[:, None] * C + nc[None, :], mask=em, other=0.0)
            env = tl.load(env_ptr + edge, mask=e_mask, other=1.0)
            henv = tl.load(henv_ptr + edge, mask=e_mask, other=0.0)
            ratio, _, _ = _weight_over_env(
                alpha, env, logits_ptr, edge[:, None] * C + nc[None, :], log_z, em
            )
            weighted_h = alpha * h + 2.0 * henv[:, None] * ratio
            s_vec += tl.sum(alpha * galpha, axis=0)
            t_vec += tl.sum(weighted_h, axis=0)
            u_vec += tl.sum(weighted_h * galpha, axis=0)

        anull = tl.load(anull_ptr + node * C + nc, mask=c_mask, other=0.0)
        h0 = tl.load(hnull_ptr + node * C + nc, mask=c_mask, other=0.0)
        h0a0 = h0 * anull
        q_seg = u_vec - 2.0 * t_vec * s_vec - 2.0 * h0a0 * s_vec
        tl.store(
            dnull_ptr + node * C + nc,
            anull * (-h0 * s_vec - q_seg),
            mask=c_mask,
        )

        # === Pass 2. Per-edge outputs ===
        for tile in range(beg, end, BLOCK_E):
            idx = tile + offs
            e_mask = idx < end
            edge = tl.load(order_ptr + idx, mask=e_mask, other=0).to(tl.int64)
            em = e_mask[:, None] & c_mask[None, :]
            alpha = tl.load(
                alpha_ptr + edge[:, None] * C + nc[None, :], mask=em, other=0.0
            )
            galpha = tl.load(
                galpha_ptr + edge[:, None] * C + nc[None, :], mask=em, other=0.0
            )
            h_raw = tl.load(h_ptr + edge[:, None] * C + nc[None, :], mask=em, other=0.0)
            env = tl.load(env_ptr + edge, mask=e_mask, other=1.0)
            henv = tl.load(henv_ptr + edge, mask=e_mask, other=0.0)
            ratio, tiny, scale = _weight_over_env(
                alpha, env, logits_ptr, edge[:, None] * C + nc[None, :], log_z, em
            )
            weighted_env = henv[:, None] * ratio
            t = (t_vec + h0a0)[None, :]
            residual = galpha - s_vec[None, :]
            dgalpha = alpha * (h_raw - t) + 2.0 * weighted_env
            tl.store(dgalpha_ptr + edge[:, None] * C + nc[None, :], dgalpha, mask=em)

            q = h_raw * residual - t * galpha - q_seg[None, :]
            dlogit = alpha * q + 2.0 * weighted_env * residual
            tl.store(dlogit_ptr + edge[:, None] * C + nc[None, :], dlogit, mask=em)

            # A small h_env can underflow in weighted_env before division.
            # Form alpha / env**2 first unless that ratio would overflow.
            env_safe = tl.where(env > 0.0, env, 1.0)[:, None]
            factor = tl.where(tiny, scale, ratio / env_safe)
            curvature = tl.where(
                factor < float("inf"), henv[:, None] * factor, weighted_env / env_safe
            )
            denv = 2.0 * tl.sum(ratio * q + curvature * residual, axis=1)
            tl.store(denv_ptr + edge, denv, mask=e_mask)


def _use_triton(
    logits: Tensor,
    edge_env: Tensor,
    null_logit: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    *,
    target_device: torch.device | None = None,
) -> bool:
    """Return whether the fused path serves these operands' device and dtype."""
    device = logits.device if target_device is None else target_device
    return (
        TRITON_AVAILABLE
        and is_nvidia(device)
        and (is_nvidia(logits.device) or is_fake(logits))
        and edge_env.device == logits.device
        and null_logit.device == logits.device
        and order.device == logits.device
        and row_ptr.device == logits.device
        and logits.dtype is torch.float32
        and edge_env.dtype is torch.float32
        and null_logit.dtype is torch.float32
    )


def _seg_softmax_impl(
    logits: Tensor,
    edge_env: Tensor,
    null_logit: Tensor,
    order: Tensor,
    row_ptr: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Save the normalized weights and segment log normalizers."""
    n_channel = logits.shape[1]
    n_nodes = row_ptr.shape[0] - 1
    alpha = torch.empty_like(logits)
    alpha_null = logits.new_empty((n_nodes, n_channel))
    log_z = torch.empty_like(alpha_null)
    cp = triton.next_power_of_2(max(n_channel, 2))
    wrap_triton(_seg_softmax_fwd_kernel)[(n_nodes,)](
        logits,
        edge_env,
        null_logit,
        order,
        row_ptr,
        alpha,
        alpha_null,
        log_z,
        C=n_channel,
        CP=cp,
        BLOCK_E=_SEG_BLOCK,
        num_warps=1,
        num_stages=2,
    )
    return alpha, alpha_null, log_z


def _seg_softmax_bwd_impl(
    galpha: Tensor,
    logits: Tensor,
    edge_env: Tensor,
    null_logit: Tensor,
    alpha: Tensor,
    alpha_null: Tensor,
    log_z: Tensor,
    order: Tensor,
    row_ptr: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return logit, envelope and per-node null gradients."""
    n_channel = galpha.shape[1]
    n_nodes = row_ptr.shape[0] - 1
    glogit = torch.empty_like(galpha)
    genv = torch.empty_like(edge_env)
    gnull = torch.empty((n_nodes, n_channel), device=galpha.device, dtype=galpha.dtype)
    cp = triton.next_power_of_2(max(n_channel, 2))
    wrap_triton(_seg_softmax_bwd_kernel)[(n_nodes,)](
        galpha,
        alpha,
        alpha_null,
        log_z,
        logits,
        edge_env,
        order,
        row_ptr,
        glogit,
        genv,
        gnull,
        C=n_channel,
        CP=cp,
        BLOCK_E=_SEG_BLOCK,
        num_warps=1,
        num_stages=2,
    )
    return glogit, genv, gnull


def _seg_softmax_2nd_impl(
    h_logit: Tensor,
    h_env: Tensor,
    h_null: Tensor,
    galpha: Tensor,
    alpha: Tensor,
    alpha_null: Tensor,
    log_z: Tensor,
    logits: Tensor,
    edge_env: Tensor,
    order: Tensor,
    row_ptr: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Second order of the backward (see the module docstring).

    The incoming cotangents may be broadcast views (the null cotangent in
    particular arrives expanded from the reduced ``(C,)`` gradient), so every
    kernel operand is compacted to the flat layout the pointers assume.
    """
    n_channel = galpha.shape[1]
    n_nodes = row_ptr.shape[0] - 1
    dgalpha = torch.empty_like(galpha)
    dlogit = torch.empty_like(galpha)
    denv = torch.empty_like(edge_env)
    dnull = torch.empty((n_nodes, n_channel), device=galpha.device, dtype=galpha.dtype)
    cp = triton.next_power_of_2(max(n_channel, 2))
    wrap_triton(_seg_softmax_2nd_kernel)[(n_nodes,)](
        h_logit.contiguous(),
        h_env.contiguous(),
        h_null.contiguous(),
        galpha,
        alpha,
        alpha_null,
        log_z,
        logits,
        edge_env,
        order,
        row_ptr,
        dgalpha,
        dlogit,
        denv,
        dnull,
        C=n_channel,
        CP=cp,
        BLOCK_E=_SEG_BLOCK,
        num_warps=1,
        num_stages=2,
    )
    return dgalpha, dlogit, denv, dnull


_seg_softmax_op = torch.library.triton_op(
    "sezm_triton::segment_softmax", mutates_args=()
)(_seg_softmax_impl)
_seg_softmax_bwd_op = torch.library.triton_op(
    "sezm_triton::segment_softmax_bwd", mutates_args=()
)(_seg_softmax_bwd_impl)
_seg_softmax_2nd_op = torch.library.triton_op(
    "sezm_triton::segment_softmax_2nd", mutates_args=()
)(_seg_softmax_2nd_impl)


@_seg_softmax_op.register_fake
def _(logits, edge_env, null_logit, order, row_ptr):
    n_nodes = row_ptr.shape[0] - 1
    return (
        torch.empty_like(logits),
        logits.new_empty((n_nodes, logits.shape[1])),
        logits.new_empty((n_nodes, logits.shape[1])),
    )


@_seg_softmax_bwd_op.register_fake
def _(galpha, logits, edge_env, null_logit, alpha, alpha_null, log_z, order, row_ptr):
    return (
        torch.empty_like(galpha),
        torch.empty_like(edge_env),
        torch.empty_like(alpha_null),
    )


@_seg_softmax_2nd_op.register_fake
def _(
    h_logit,
    h_env,
    h_null,
    galpha,
    alpha,
    alpha_null,
    log_z,
    logits,
    edge_env,
    order,
    row_ptr,
):
    return (
        torch.empty_like(galpha),
        torch.empty_like(galpha),
        torch.empty_like(edge_env),
        torch.empty_like(alpha_null),
    )


def _seg_softmax_setup_context(ctx, inputs, output):
    logits, edge_env, null_logit, order, row_ptr = inputs
    alpha, alpha_null, log_z = output
    ctx.mark_non_differentiable(alpha_null, log_z)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        logits, edge_env, null_logit, alpha.detach(), alpha_null, log_z, order, row_ptr
    )


def _seg_softmax_backward(ctx, galpha, _galpha_null, _glog_z):
    """The null and normalizer outputs carry state for both adjoints."""
    if galpha is None:
        return None, None, None, None, None
    glogit, genv, gnull = _seg_softmax_bwd_op(galpha.contiguous(), *ctx.saved_tensors)
    return glogit, genv, gnull.sum(dim=0), None, None


_seg_softmax_op.register_autograd(
    _seg_softmax_backward, setup_context=_seg_softmax_setup_context
)


def _seg_softmax_bwd_setup_context(ctx, inputs, output):
    galpha, logits, edge_env, null_logit, alpha, alpha_null, log_z, order, row_ptr = (
        inputs
    )
    ctx.save_for_backward(
        galpha, alpha, alpha_null, log_z, logits, edge_env, order, row_ptr
    )


def _seg_softmax_bwd_backward(ctx, h_logit, h_env, h_null):
    """Second order of the segmented softmax.

    The analytic expressions return the *total* gradients with respect to the
    logits, the envelope and the null logit -- their traversal of the saved
    weights' dependence on those inputs is already folded in -- so the weight
    operands receive no cotangent of their own.
    """
    dgalpha, dlogit, denv, dnull = _seg_softmax_2nd_op(
        h_logit, h_env, h_null, *ctx.saved_tensors
    )
    return dgalpha, dlogit, denv, dnull.sum(dim=0), None, None, None, None, None


_seg_softmax_bwd_op.register_autograd(
    _seg_softmax_bwd_backward, setup_context=_seg_softmax_bwd_setup_context
)


def _segment_softmax_for_target(
    logits: Tensor,
    edge_env: Tensor,
    null_logit: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    dst: Tensor,
    *,
    target_device: torch.device | None = None,
) -> Tensor:
    """Dispatch segmented softmax against an explicit export target or tensor device."""
    if not _use_triton(
        logits,
        edge_env,
        null_logit,
        order,
        row_ptr,
        target_device=target_device,
    ):
        return _segment_softmax_reference(
            logits, edge_env, null_logit, dst, row_ptr.shape[0] - 1
        )[0]
    return _seg_softmax_op(
        logits.contiguous(),
        edge_env.contiguous(),
        null_logit.contiguous(),
        order.contiguous(),
        row_ptr.contiguous(),
    )[0]


def segment_softmax(
    logits: Tensor,
    edge_env: Tensor,
    null_logit: Tensor,
    order: Tensor,
    row_ptr: Tensor,
    dst: Tensor,
) -> Tensor:
    """Destination-segmented softmax with a per-channel null mass.

    Parameters
    ----------
    logits : Tensor
        Attention logits with shape ``(E, C)``, float32.
    edge_env : Tensor
        Cutoff envelope with shape ``(E,)``, float32.  The per-edge mass is
        ``env**2 * exp(logits)``; non-positive entries exclude the edge.
    null_logit : Tensor
        Per-channel null logit with shape ``(C,)``, float32.
    order : Tensor
        Destination-sorted edge order with shape ``(E,)``.
    row_ptr : Tensor
        CSR row pointers with shape ``(N + 1,)``.
    dst : Tensor
        Destination node index with shape ``(E,)``.

    Returns
    -------
    Tensor
        Normalized weights with shape ``(E, C)``, float32.
    """
    return _segment_softmax_for_target(
        logits, edge_env, null_logit, order, row_ptr, dst
    )
