# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
# ruff: noqa: ANN001, ANN202
r"""Gated SO(2) activation and its derivatives.

One layer combines SiLU on scalar rows with sigmoid gates on value rows.
The standalone activation and both mixing stacks share these pointwise
operations and their analytic derivatives.

Operation
---------
Within one layer the pre-activation ``z`` is split into the scalar rows
:math:`s` (the ``l = 0`` block, ``Cf`` channels) and, for every degree
:math:`g = 1 \ldots L`, a triple of value rows sharing one gate group: the
``m = 0`` row and the ``m = \pm 1`` pair. With :math:`G` the gate projection,

.. math::

    q = s\,G, \qquad
    \mathrm{act} = \bigl[\, s\,\sigma(s),\;
        z_{r}\,\sigma(q)_{g(r)} \,\bigr],

where :math:`r` runs over the value rows and :math:`g(r)` is the gate group of
that row. The scalar rows therefore drive every gate, which is what couples the
three rows of a group and makes the second order non-separable.

First order
-----------
Given the output cotangent :math:`\bar u`, writing
:math:`A(s) = \sigma(s)\bigl(1 + s(1-\sigma(s))\bigr)` for the SiLU derivative,

.. math::

    \bar z_s &= \bar u_s\,A(s) + \bar q G^{\mathsf T},\\
    \bar z_r &= \bar u_r\,\sigma(q)_{g(r)},\\
    \bar q_g &= \Sigma_g\,\sigma'(q)_g,
        \qquad \Sigma_g = \sum_{r \in g} \bar u_r z_r .

When fold_logit is true, the caller adds the projection of the logit
gradient. Otherwise, the kernel adds it.

Second order
------------
Let :math:`S = \langle h_z, \bar z\rangle + \langle h_q, \bar q\rangle`.
Differentiating the first order at incoming cotangents :math:`h_z` (of
:math:`\bar z`) and :math:`h_q` (of :math:`\bar q`) needs the second derivatives

.. math::

    A'(s) = \sigma(s)\bigl(1-\sigma(s)\bigr)
            \bigl[2 + s\bigl(1-2\sigma(s)\bigr)\bigr],
    \qquad
    \sigma''(q) = \sigma'(q)\bigl(1 - 2\sigma(q)\bigr).

With the effective logit cotangent
:math:`\tilde h_q = h_q + h_{z,s} G` (the second term present only when the
kernel projects the logit gradient) and :math:`w_g = \tilde h_{q,g}\,\sigma'(q)_g`,

.. math::

    \frac{\partial S}{\partial \bar u_s} &= h_{z,s}\,A(s), &
    \frac{\partial S}{\partial \bar u_r} &= h_{z,r}\,\sigma(q)_{g(r)}
        + w_{g(r)} z_r, \\
    \frac{\partial S}{\partial z_r} &= w_{g(r)}\,\bar u_r, &
    \frac{\partial S}{\partial z_s} &= h_{z,s}\,\bar u_s\,A'(s)
        + \bigl(\partial S/\partial q\bigr) G^{\mathsf T},

with the logit term collecting both routes through the gate,

.. math::

    \frac{\partial S}{\partial q_g}
      = \Bigl(\sum_{r \in g} h_{z,r}\,\bar u_r\Bigr)\sigma'(q)_g
      + \tilde h_{q,g}\,\Sigma_g\,\sigma''(q)_g .

The gate projection's gradient, :math:`s^{\mathsf T}(\partial S/\partial q)`
plus :math:`h_{z,s}^{\mathsf T}\bar q` when the kernel projects the logit gradient,
reduces over all edges via a batched matrix product.
"""

from __future__ import (
    annotations,
)

import torch
from torch import (
    Tensor,
)
from torch.library import (
    wrap_triton,
)

from deepmd.execution.kernels.device.nv.launch.triton_configs import (
    GATE_BMM_MIN_FOCUS_DIM,
    gate_config,
    gated_second_order_config,
    point_config,
    point_recompute_config,
    point_train_config,
    recompute_config,
)
from deepmd.execution.kernels.device.nv.launch.triton_operands import (
    TRITON_AVAILABLE,
    has_no_edges,
    supports_tensor,
)

__all__ = [
    "fused_gated_activation",
    "gated_activation_second_order",
]


def gated_activation_second_order_reference(
    grad_grad_z: Tensor | None,
    grad_grad_logit: Tensor | None,
    grad: Tensor,
    z: Tensor,
    gw: Tensor,
    lmax: int,
    focus_dim: int,
    fold_logit: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Eager ground truth for :func:`gated_activation_second_order`.

    Parameters
    ----------
    grad_grad_z : Tensor or None
        Cotangent of the pre-activation gradient, with shape ``(F, E, ROW)``.
    grad_grad_logit : Tensor or None
        Cotangent of the gate-logit gradient, with shape ``(F, E, lmax * Cf)``.
    grad : Tensor
        Output cotangent of the layer, with shape ``(F, E, ROW)``.
    z : Tensor
        Pre-activation of the layer, with shape ``(F, E, ROW)``.
    gw : Tensor
        Gate projection, with shape ``(F, Cf, lmax * Cf)``.
    lmax : int
        Maximum degree.
    focus_dim : int
        Per-focus channel width.
    fold_logit : bool
        Whether the caller, rather than this operator, contracts the gate-logit
        gradient back onto the scalar rows.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        Gradients with respect to ``(grad, z, gw)``.
    """
    lmax = int(lmax)
    focus_dim = int(focus_dim)
    m0 = (lmax + 1) * focus_dim
    n_focus, n_edge = z.shape[0], z.shape[1]

    def fold(value: Tensor) -> Tensor:
        """Sum the two signed-``m`` halves that share a gate group."""
        return value.view(n_focus, n_edge, 2, value.shape[-1] // 2).sum(2)

    scalar = z[:, :, :focus_dim]
    grad_scalar = grad[:, :, :focus_dim]
    grad_gated0 = grad[:, :, focus_dim:m0]
    grad_gated1 = grad[:, :, m0:]
    z_gated0 = z[:, :, focus_dim:m0]
    z_gated1 = z[:, :, m0:]

    sig = torch.sigmoid(torch.bmm(scalar, gw))
    d_sig = sig * (1.0 - sig)
    dd_sig = d_sig * (1.0 - 2.0 * sig)
    silu_sig = torch.sigmoid(scalar)
    dd_silu = silu_sig * (1.0 - silu_sig) * (2.0 + scalar * (1.0 - 2.0 * silu_sig))

    grad_sig = grad_gated0 * z_gated0 + fold(grad_gated1 * z_gated1)

    zero_logit = torch.zeros_like(sig)
    hz_scalar = (
        grad_grad_z[:, :, :focus_dim]
        if grad_grad_z is not None
        else torch.zeros_like(scalar)
    )
    hz_gated0 = (
        grad_grad_z[:, :, focus_dim:m0] if grad_grad_z is not None else zero_logit
    )
    hz_gated1 = (
        grad_grad_z[:, :, m0:]
        if grad_grad_z is not None
        else torch.zeros_like(z_gated1)
    )
    h_logit = grad_grad_logit if grad_grad_logit is not None else zero_logit
    if not fold_logit:
        h_logit = h_logit + torch.bmm(hz_scalar, gw)

    weighted = h_logit * d_sig
    d_logit = (
        hz_gated0 * grad_gated0 + fold(hz_gated1 * grad_gated1)
    ) * d_sig + h_logit * grad_sig * dd_sig

    grad_wrt_grad = torch.cat(
        [
            hz_scalar * silu_sig * (1.0 + scalar * (1.0 - silu_sig)),
            hz_gated0 * sig + weighted * z_gated0,
            hz_gated1 * sig.repeat(1, 1, 2) + weighted.repeat(1, 1, 2) * z_gated1,
        ],
        dim=-1,
    )
    grad_wrt_z = torch.cat(
        [
            hz_scalar * grad_scalar * dd_silu + torch.bmm(d_logit, gw.transpose(1, 2)),
            weighted * grad_gated0,
            weighted.repeat(1, 1, 2) * grad_gated1,
        ],
        dim=-1,
    )
    grad_wrt_gw = torch.bmm(scalar.transpose(1, 2), d_logit)
    if not fold_logit:
        grad_wrt_gw = grad_wrt_gw + torch.bmm(
            hz_scalar.transpose(1, 2), grad_sig * d_sig
        )
    return grad_wrt_grad, grad_wrt_z, grad_wrt_gw


if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _gate_channels(CF: tl.constexpr):
        """Pad the contraction axis to the minimum width of a Triton dot."""
        width: tl.constexpr = triton.next_power_of_2(max(16, CF))
        return tl.arange(0, width)

    @triton.jit
    def _second_order_kernel(
        hz_ptr,  # (F, E, ROW) cotangent of the pre-activation gradient
        hq_ptr,  # (F, E, L*CF) cotangent of the gate-logit gradient
        g_ptr,  # (F, E, ROW) output cotangent of the layer
        z_ptr,  # (F, E, ROW) pre-activation
        gw_ptr,  # (F, CF, L*CF) gate projection
        gwt_ptr,  # (F, L*CF, CF) transposed gate projection
        dg_ptr,  # (F, E, ROW) gradient w.r.t. the output cotangent
        dz_ptr,  # (F, E, ROW) gradient w.r.t. the pre-activation
        dq_ptr,  # (F, E, L*CF) gradient w.r.t. the gate logit
        gq_ptr,  # (F, E, L*CF) first derivative for the gate weight contraction
        hp_ptr,  # (F, E, ROW) running head added onto dg, read when HAS_ADD
        n_edge,
        L: tl.constexpr,
        CF: tl.constexpr,
        FOLD_LOGIT: tl.constexpr,
        HAS_HZ: tl.constexpr,
        HAS_HQ: tl.constexpr,
        HAS_ADD: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Second order of one gated layer, one program per edge block.

        Each gate group is handled in registers: its sigmoid is recomputed from
        the scalar rows, the three value rows sharing it are read once, and both
        the gate and the value contributions are accumulated before any store.
        The two projections against the gate weight are register dots, matching
        the first-order kernel's schedule.
        """
        ROW: tl.constexpr = (3 * L + 1) * CF
        LG: tl.constexpr = L * CF

        pid_m = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        nc = _gate_channels(CF)
        cm = mm & (nc < CF)[None, :]
        wm = ((nc < CF)[:, None]) & ((nc < CF)[None, :])

        g_row = g_ptr + fid * n_edge * ROW + offs_m * ROW
        z_row = z_ptr + fid * n_edge * ROW + offs_m * ROW
        hz_row = hz_ptr + fid * n_edge * ROW + offs_m * ROW
        dg_row = dg_ptr + fid * n_edge * ROW + offs_m * ROW
        dz_row = dz_ptr + fid * n_edge * ROW + offs_m * ROW
        hp_row = hp_ptr + fid * n_edge * ROW + offs_m * ROW
        hq_row = hq_ptr + (fid * n_edge + offs_m) * LG
        dq_row = dq_ptr + (fid * n_edge + offs_m) * LG

        # === Scalar rows: SiLU value path and the source of every gate ===
        z_s = tl.load(z_row[:, None] + nc[None, :], mask=cm, other=0.0).to(tl.float32)
        g_s = tl.load(g_row[:, None] + nc[None, :], mask=cm, other=0.0).to(tl.float32)
        if HAS_HZ:
            hz_s = tl.load(hz_row[:, None] + nc[None, :], mask=cm, other=0.0).to(
                tl.float32
            )
        else:
            hz_s = tl.zeros((BLOCK_M, nc.shape[0]), dtype=tl.float32)
        s0 = tl.sigmoid(z_s)
        d_silu = s0 * (1.0 - s0)
        # d/ds of the SiLU derivative.
        dd_silu = d_silu * (2.0 + z_s * (1.0 - 2.0 * s0))
        dg_s = hz_s * s0 * (1.0 + z_s * (1.0 - s0))
        if HAS_ADD:
            dg_s += tl.load(hp_row[:, None] + nc[None, :], mask=cm, other=0.0)
        tl.store(dg_row[:, None] + nc[None, :], dg_s, mask=cm)
        dz_s = hz_s * g_s * dd_silu

        for g in tl.static_range(L):
            gw_g = tl.load(
                gw_ptr + fid * CF * LG + nc[:, None] * LG + (g * CF + nc)[None, :],
                mask=wm,
                other=0.0,
            ).to(tl.float32)
            q_g = tl.dot(z_s, gw_g, input_precision="ieee")
            sig_g = tl.sigmoid(q_g)
            d_sig = sig_g * (1.0 - sig_g)
            dd_sig = d_sig * (1.0 - 2.0 * sig_g)

            # The three value rows that share this gate group.
            r0 = (1 + g) * CF
            rn = ((L + 1) + g) * CF
            rp = ((2 * L + 1) + g) * CF
            g_r0 = tl.load(g_row[:, None] + (r0 + nc)[None, :], mask=cm, other=0.0).to(
                tl.float32
            )
            g_rn = tl.load(g_row[:, None] + (rn + nc)[None, :], mask=cm, other=0.0).to(
                tl.float32
            )
            g_rp = tl.load(g_row[:, None] + (rp + nc)[None, :], mask=cm, other=0.0).to(
                tl.float32
            )
            z_r0 = tl.load(z_row[:, None] + (r0 + nc)[None, :], mask=cm, other=0.0).to(
                tl.float32
            )
            z_rn = tl.load(z_row[:, None] + (rn + nc)[None, :], mask=cm, other=0.0).to(
                tl.float32
            )
            z_rp = tl.load(z_row[:, None] + (rp + nc)[None, :], mask=cm, other=0.0).to(
                tl.float32
            )
            if HAS_HZ:
                hz_r0 = tl.load(
                    hz_row[:, None] + (r0 + nc)[None, :], mask=cm, other=0.0
                ).to(tl.float32)
                hz_rn = tl.load(
                    hz_row[:, None] + (rn + nc)[None, :], mask=cm, other=0.0
                ).to(tl.float32)
                hz_rp = tl.load(
                    hz_row[:, None] + (rp + nc)[None, :], mask=cm, other=0.0
                ).to(tl.float32)
            else:
                hz_r0 = tl.zeros((BLOCK_M, nc.shape[0]), dtype=tl.float32)
                hz_rn = tl.zeros((BLOCK_M, nc.shape[0]), dtype=tl.float32)
                hz_rp = tl.zeros((BLOCK_M, nc.shape[0]), dtype=tl.float32)

            # Effective logit cotangent: the incoming one plus, when the scalar
            # contraction is folded into this operator, the route through it.
            if HAS_HQ:
                h_q = tl.load(
                    hq_row[:, None] + (g * CF + nc)[None, :], mask=cm, other=0.0
                ).to(tl.float32)
            else:
                h_q = tl.zeros((BLOCK_M, nc.shape[0]), dtype=tl.float32)
            if not FOLD_LOGIT:
                h_q = h_q + tl.dot(hz_s, gw_g, input_precision="ieee")
            weighted = h_q * d_sig

            sum_gz = g_r0 * z_r0 + g_rn * z_rn + g_rp * z_rp
            sum_hg = hz_r0 * g_r0 + hz_rn * g_rn + hz_rp * g_rp
            d_q = sum_hg * d_sig + h_q * sum_gz * dd_sig

            dg_r0 = hz_r0 * sig_g + weighted * z_r0
            dg_rn = hz_rn * sig_g + weighted * z_rn
            dg_rp = hz_rp * sig_g + weighted * z_rp
            if HAS_ADD:
                dg_r0 += tl.load(
                    hp_row[:, None] + (r0 + nc)[None, :], mask=cm, other=0.0
                )
                dg_rn += tl.load(
                    hp_row[:, None] + (rn + nc)[None, :], mask=cm, other=0.0
                )
                dg_rp += tl.load(
                    hp_row[:, None] + (rp + nc)[None, :], mask=cm, other=0.0
                )
            tl.store(dg_row[:, None] + (r0 + nc)[None, :], dg_r0, mask=cm)
            tl.store(dg_row[:, None] + (rn + nc)[None, :], dg_rn, mask=cm)
            tl.store(dg_row[:, None] + (rp + nc)[None, :], dg_rp, mask=cm)
            tl.store(dz_row[:, None] + (r0 + nc)[None, :], weighted * g_r0, mask=cm)
            tl.store(dz_row[:, None] + (rn + nc)[None, :], weighted * g_rn, mask=cm)
            tl.store(dz_row[:, None] + (rp + nc)[None, :], weighted * g_rp, mask=cm)
            tl.store(dq_row[:, None] + (g * CF + nc)[None, :], d_q, mask=cm)
            if not FOLD_LOGIT and HAS_HZ:
                gq_row = gq_ptr + (fid * n_edge + offs_m) * LG
                tl.store(
                    gq_row[:, None] + (g * CF + nc)[None, :], sum_gz * d_sig, mask=cm
                )

            gwt_g = tl.load(
                gwt_ptr + fid * LG * CF + (g * CF + nc)[:, None] * CF + nc[None, :],
                mask=wm,
                other=0.0,
            ).to(tl.float32)
            dz_s = tl.dot(d_q, gwt_g, dz_s, input_precision="ieee")

        tl.store(dz_row[:, None] + nc[None, :], dz_s, mask=cm)


def gated_activation_second_order(
    grad_grad_z: Tensor | None,
    grad_grad_logit: Tensor | None,
    grad: Tensor,
    z: Tensor,
    gw: Tensor,
    gwt: Tensor,
    lmax: int,
    focus_dim: int,
    fold_logit: bool,
    out_z: Tensor | None = None,
    add_to: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Differentiate one gated layer with respect to its inputs and projection.

    Parameters
    ----------
    grad_grad_z : Tensor or None
        Cotangent of the pre-activation gradient, with shape ``(F, E, ROW)``.
    grad_grad_logit : Tensor or None
        Cotangent of the gate-logit gradient, with shape ``(F, E, lmax * Cf)``.
    grad : Tensor
        Output cotangent of the layer, with shape ``(F, E, ROW)``.
    z : Tensor
        Pre-activation of the layer, with shape ``(F, E, ROW)``.
    gw : Tensor
        Gate projection, with shape ``(F, Cf, lmax * Cf)``.
    gwt : Tensor
        Transposed gate projection, with shape ``(F, lmax * Cf, Cf)``.
    lmax : int
        Maximum degree.
    focus_dim : int
        Per-focus channel width.
    fold_logit : bool
        Whether the caller contracts the gate-logit gradient onto the scalars.
    out_z : Tensor, optional
        Contiguous destination the pre-activation gradient is written into,
        sparing the caller a copy when it lands in a stacked buffer.
    add_to : Tensor, optional
        Running head folded onto the first output in-kernel, sparing the
        caller a separate elementwise addition per layer.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        Gradients with respect to ``(grad, z, gw)``.
    """
    if grad_grad_z is None and grad_grad_logit is None:
        zero = torch.zeros_like(grad) if add_to is None else add_to.clone()
        dz = torch.zeros_like(z) if out_z is None else out_z.zero_()
        return zero, dz, torch.zeros_like(gw)
    if not supports_tensor(grad):
        result = gated_activation_second_order_reference(
            grad_grad_z,
            grad_grad_logit,
            grad,
            z,
            gw,
            int(lmax),
            int(focus_dim),
            bool(fold_logit),
        )
        head = result[0] if add_to is None else result[0] + add_to
        if out_z is None:
            return head, result[1], result[2]
        out_z.copy_(result[1])
        return head, out_z, result[2]
    lmax = int(lmax)
    focus_dim = int(focus_dim)
    n_focus, n_edge = z.shape[:2]
    gate_width = lmax * focus_dim
    grad_wrt_grad = torch.empty_like(grad)
    grad_wrt_z = torch.empty_like(z) if out_z is None else out_z
    grad_wrt_logit = torch.empty(
        (n_focus, n_edge, gate_width), device=z.device, dtype=torch.float32
    )
    empty = torch.empty(0, device=z.device, dtype=z.dtype)
    grad_logit = (
        z.new_empty(grad_wrt_logit.shape)
        if not fold_logit and grad_grad_z is not None
        else None
    )
    block_m, warps, stages = gated_second_order_config(focus_dim, lmax)
    wrap_triton(_second_order_kernel)[(triton.cdiv(n_edge, block_m), n_focus)](
        grad_grad_z if grad_grad_z is not None else empty,
        grad_grad_logit if grad_grad_logit is not None else empty,
        grad,
        z,
        gw,
        gwt,
        grad_wrt_grad,
        grad_wrt_z,
        grad_wrt_logit,
        grad_logit if grad_logit is not None else empty,
        add_to if add_to is not None else empty,
        n_edge,
        L=lmax,
        CF=focus_dim,
        FOLD_LOGIT=bool(fold_logit),
        HAS_HZ=grad_grad_z is not None,
        HAS_HQ=grad_grad_logit is not None,
        HAS_ADD=add_to is not None,
        BLOCK_M=block_m,
        num_warps=warps,
        num_stages=stages,
    )
    # The gate weight reduces the whole edge axis, which cuBLAS handles well.
    grad_wrt_gw = torch.bmm(
        z[:, :, :focus_dim].transpose(1, 2), grad_wrt_logit.to(z.dtype)
    )
    if grad_logit is not None:
        grad_wrt_gw = grad_wrt_gw + torch.bmm(
            grad_grad_z[:, :, :focus_dim].transpose(1, 2), grad_logit
        )
    return grad_wrt_grad, grad_wrt_z, grad_wrt_gw


if TRITON_AVAILABLE:

    @triton.jit
    def _stack_gate_kernel(
        u_ptr,
        z_ptr,  # z_all stack, layer selected by ``layer``
        gw_ptr,  # (NL, F, CF, L*CF) stacked gate projections
        v_ptr,  # (F, E, ROW) layer output, focus-major
        sig_ptr,  # (F, E, L*CF); output when SIG_IN == 0, input when SIG_IN == 1
        n_edge,
        layer,
        L: tl.constexpr,
        CF: tl.constexpr,
        SIG_IN: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Gate evaluation and ``m = 0`` finish: ``v = u + act(z)`` on the m0 rows.

        Register tiles are ``CP`` wide (``CF`` padded to a power of two) with a
        column mask, so non-power-of-two focus widths are supported; padded dot
        lanes carry zeros and are never stored.  With ``SIG_IN`` the sigmoid
        projection has already been produced by a cuBLAS bmm (wide-channel
        regime) and this kernel only reads it.
        """
        ROW: tl.constexpr = (3 * L + 1) * CF
        LG: tl.constexpr = L * CF

        pid_m = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)
        n_focus = tl.num_programs(1)

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        nc = _gate_channels(CF)
        cm = mm & (nc < CF)[None, :]
        wm = ((nc < CF)[:, None]) & ((nc < CF)[None, :])

        u_row = u_ptr + fid * n_edge * ROW + offs_m * ROW
        z_row = z_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_m * ROW
        v_row = v_ptr + fid * n_edge * ROW + offs_m * ROW
        sig_row = sig_ptr + (fid * n_edge + offs_m) * LG

        # l = 0 scalar rows pass through silu. Loads widen to fp32 for the
        # sigmoid; stores narrow back to the output dtype.
        z_s = tl.load(z_row[:, None] + nc[None, :], mask=cm, other=0.0).to(tl.float32)
        u_s = tl.load(u_row[:, None] + nc[None, :], mask=cm, other=0.0)
        tl.store(v_row[:, None] + nc[None, :], u_s + z_s * tl.sigmoid(z_s), mask=cm)

        # Per-group sigmoid gates and the gated m = 0 rows.
        for g in tl.static_range(L):
            if SIG_IN:
                sig_g = tl.load(
                    sig_row[:, None] + (g * CF + nc)[None, :], mask=cm, other=0.0
                )
            else:
                gw_g = tl.load(
                    gw_ptr
                    + (layer * n_focus + fid) * CF * LG
                    + nc[:, None] * LG
                    + (g * CF + nc)[None, :],
                    mask=wm,
                    other=0.0,
                ).to(tl.float32)
                sig_g = tl.sigmoid(tl.dot(z_s, gw_g, input_precision="ieee"))
                tl.store(sig_row[:, None] + (g * CF + nc)[None, :], sig_g, mask=cm)
            z_g = tl.load(
                z_row[:, None] + ((1 + g) * CF + nc)[None, :], mask=cm, other=0.0
            )
            u_g = tl.load(
                u_row[:, None] + ((1 + g) * CF + nc)[None, :], mask=cm, other=0.0
            )
            tl.store(
                v_row[:, None] + ((1 + g) * CF + nc)[None, :],
                u_g + z_g * sig_g,
                mask=cm,
            )

    @triton.jit
    def _stack_recompute_kernel(
        z_ptr,  # z_all stack (NL, F, E, ROW), layer selected by ``layer``
        gw_ptr,  # (NL, F, CF, L*CF) stacked gate projections
        sig_ptr,  # (F, E, L*CF) output
        n_edge,
        layer,
        L: tl.constexpr,
        CF: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Recompute the gate sigmoids from the saved pre-activation (backward)."""
        ROW: tl.constexpr = (3 * L + 1) * CF
        LG: tl.constexpr = L * CF

        pid_m = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)
        n_focus = tl.num_programs(1)

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        nc = _gate_channels(CF)
        cm = mm & (nc < CF)[None, :]
        wm = ((nc < CF)[:, None]) & ((nc < CF)[None, :])

        z_row = z_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_m * ROW
        z_s = tl.load(z_row[:, None] + nc[None, :], mask=cm, other=0.0).to(tl.float32)
        sig_row = sig_ptr + (fid * n_edge + offs_m) * LG
        for g in tl.static_range(L):
            gw_g = tl.load(
                gw_ptr
                + (layer * n_focus + fid) * CF * LG
                + nc[:, None] * LG
                + (g * CF + nc)[None, :],
                mask=wm,
                other=0.0,
            ).to(tl.float32)
            sig_g = tl.sigmoid(tl.dot(z_s, gw_g, input_precision="ieee"))
            tl.store(sig_row[:, None] + (g * CF + nc)[None, :], sig_g, mask=cm)

    @triton.jit
    def _stack_point_bwd_kernel(
        g_ptr,  # (F, E, ROW) upstream gradient of the layer output
        z_ptr,  # z_all stack, layer selected by ``layer``
        sig_ptr,  # (F, E, L*CF) gate sigmoids
        gwt_ptr,  # (NL, F, L*CF, CF) transposed gate projections
        gz_ptr,  # (F, E, ROW) pre-activation gradient output
        gl_ptr,  # (F, E, L*CF) gate-logit gradient output
        un_ptr,  # (F, E, ROW) layer output, read only when RECOVER_INPUT
        up_ptr,  # (F, E, ROW) layer input, written only when RECOVER_INPUT
        n_edge,
        layer,
        L: tl.constexpr,
        CF: tl.constexpr,
        GLOGIT_OUT: tl.constexpr,
        GLOGIT_STORE: tl.constexpr,
        RECOMPUTE_SIG: tl.constexpr,
        RECOVER_INPUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Pointwise part of the gated-layer backward.

        Produces the pre-activation gradient ``gz`` for the value rows and the
        gate-path contribution to the ``l = 0`` scalar rows.  The gate-logit
        contraction back to the scalars is either folded in as a ``CP x CP``
        register dot (small ``CF``) or emitted to ``gl`` for an external
        batched GEMM (wide-channel regime, where the register dot spills);
        ``GLOGIT_OUT`` selects between the two.

        ``GLOGIT_STORE`` is independent of that choice: training contracts the
        gate-logit gradient against the pre-activation to form the gate weight's
        gradient, so it must be written out even when the contraction back to
        the scalars was folded into the register dot.

        ``RECOVER_INPUT`` additionally reconstructs the layer's input from its
        output, ``u_l = u_{l+1} - act(z_l)``. The activation is already in
        registers here, so the layer input the weight gradient contracts against
        costs no extra pass and no stored activation in the forward.
        """
        ROW: tl.constexpr = (3 * L + 1) * CF
        LG: tl.constexpr = L * CF

        pid_m = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)
        n_focus = tl.num_programs(1)

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        nc = _gate_channels(CF)
        cm = mm & (nc < CF)[None, :]
        wm = ((nc < CF)[:, None]) & ((nc < CF)[None, :])

        g_row = g_ptr + fid * n_edge * ROW + offs_m * ROW
        z_row = z_ptr + (layer * n_focus + fid) * n_edge * ROW + offs_m * ROW
        gz_row = gz_ptr + fid * n_edge * ROW + offs_m * ROW
        if not RECOMPUTE_SIG:
            sig_row = sig_ptr + (fid * n_edge + offs_m) * LG
        if GLOGIT_STORE:
            gl_row = gl_ptr + (fid * n_edge + offs_m) * LG
        un_row = un_ptr + fid * n_edge * ROW + offs_m * ROW
        up_row = up_ptr + fid * n_edge * ROW + offs_m * ROW

        # l = 0 value path: silu backward. Loads are widened to fp32: the
        # sigmoid and the register dots require it, and stores narrow back to
        # the output dtype.
        z_s = tl.load(z_row[:, None] + nc[None, :], mask=cm, other=0.0).to(tl.float32)
        g_s = tl.load(g_row[:, None] + nc[None, :], mask=cm, other=0.0).to(tl.float32)
        s0 = tl.sigmoid(z_s)
        gz_s = g_s * s0 * (1.0 + z_s * (1.0 - s0))
        if RECOVER_INPUT:
            un_s = tl.load(un_row[:, None] + nc[None, :], mask=cm, other=0.0)
            tl.store(up_row[:, None] + nc[None, :], un_s - z_s * s0, mask=cm)

        for g in tl.static_range(L):
            if RECOMPUTE_SIG:
                # The transposed gate weight is already required by the
                # backward contraction.  Reading its transpose here removes
                # the intermediate sigmoid surface and a separate kernel.
                gw_g = tl.load(
                    gwt_ptr
                    + (layer * n_focus + fid) * LG * CF
                    + (g * CF + nc)[None, :] * CF
                    + nc[:, None],
                    mask=wm,
                    other=0.0,
                ).to(tl.float32)
                sig_g = tl.sigmoid(tl.dot(z_s, gw_g, input_precision="ieee"))
            else:
                sig_g = tl.load(
                    sig_row[:, None] + (g * CF + nc)[None, :], mask=cm, other=0.0
                )
            gr0 = tl.load(
                g_row[:, None] + ((1 + g) * CF + nc)[None, :], mask=cm, other=0.0
            )
            zr0 = tl.load(
                z_row[:, None] + ((1 + g) * CF + nc)[None, :], mask=cm, other=0.0
            )
            tl.store(
                gz_row[:, None] + ((1 + g) * CF + nc)[None, :], gr0 * sig_g, mask=cm
            )
            rn = (L + 1) + g
            grn = tl.load(g_row[:, None] + (rn * CF + nc)[None, :], mask=cm, other=0.0)
            zrn = tl.load(z_row[:, None] + (rn * CF + nc)[None, :], mask=cm, other=0.0)
            tl.store(gz_row[:, None] + (rn * CF + nc)[None, :], grn * sig_g, mask=cm)
            rp = (2 * L + 1) + g
            grp = tl.load(g_row[:, None] + (rp * CF + nc)[None, :], mask=cm, other=0.0)
            zrp = tl.load(z_row[:, None] + (rp * CF + nc)[None, :], mask=cm, other=0.0)
            tl.store(gz_row[:, None] + (rp * CF + nc)[None, :], grp * sig_g, mask=cm)
            if RECOVER_INPUT:
                # The three gated rows of this group, undone from the output.
                un_r0 = tl.load(
                    un_row[:, None] + ((1 + g) * CF + nc)[None, :], mask=cm, other=0.0
                )
                tl.store(
                    up_row[:, None] + ((1 + g) * CF + nc)[None, :],
                    un_r0 - zr0 * sig_g,
                    mask=cm,
                )
                un_rn = tl.load(
                    un_row[:, None] + (rn * CF + nc)[None, :], mask=cm, other=0.0
                )
                tl.store(
                    up_row[:, None] + (rn * CF + nc)[None, :],
                    un_rn - zrn * sig_g,
                    mask=cm,
                )
                un_rp = tl.load(
                    un_row[:, None] + (rp * CF + nc)[None, :], mask=cm, other=0.0
                )
                tl.store(
                    up_row[:, None] + (rp * CF + nc)[None, :],
                    un_rp - zrp * sig_g,
                    mask=cm,
                )
            # Gate path: three value rows share gate group g.
            g_sig = gr0 * zr0 + grn * zrn + grp * zrp
            g_logit = g_sig * sig_g * (1.0 - sig_g)
            if GLOGIT_STORE:
                tl.store(gl_row[:, None] + (g * CF + nc)[None, :], g_logit, mask=cm)
            if not GLOGIT_OUT:
                gwt_g = tl.load(
                    gwt_ptr
                    + (layer * n_focus + fid) * LG * CF
                    + (g * CF + nc)[:, None] * CF
                    + nc[None, :],
                    mask=wm,
                    other=0.0,
                ).to(tl.float32)
                gz_s = tl.dot(
                    g_logit.to(tl.float32), gwt_g, gz_s, input_precision="ieee"
                )

        tl.store(gz_row[:, None] + nc[None, :], gz_s, mask=cm)

    @triton.jit
    def _gated_act_fwd_kernel(
        z_ptr,  # (F, E, ROW) pre-activation, focus-major
        gw_ptr,  # (F, CF, L*CF) gate projection
        v_ptr,  # (F, E, ROW) activated output
        n_edge,
        L: tl.constexpr,
        CF: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Standalone gated activation forward: ``v = act(z)``.

        The scalar rows pass through SiLU; each degree group's sigmoid gate
        scales the three value rows (the ``m = 0`` row and the signed
        ``|m| = 1`` pair) that share it. The scalar rows generate the gate
        through a register dot product.
        """
        ROW: tl.constexpr = (3 * L + 1) * CF
        LG: tl.constexpr = L * CF

        pid_m = tl.program_id(0)
        fid = tl.program_id(1).to(tl.int64)

        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < n_edge
        mm = m_mask[:, None]
        nc = _gate_channels(CF)
        cm = mm & (nc < CF)[None, :]
        wm = ((nc < CF)[:, None]) & ((nc < CF)[None, :])

        z_row = z_ptr + fid * n_edge * ROW + offs_m * ROW
        v_row = v_ptr + fid * n_edge * ROW + offs_m * ROW

        # l = 0 scalar rows pass through SiLU. Loads widen to fp32 for the
        # sigmoid; stores narrow back to the output dtype.
        z_s = tl.load(z_row[:, None] + nc[None, :], mask=cm, other=0.0).to(tl.float32)
        tl.store(v_row[:, None] + nc[None, :], z_s * tl.sigmoid(z_s), mask=cm)

        for g in tl.static_range(L):
            gw_g = tl.load(
                gw_ptr + fid * CF * LG + nc[:, None] * LG + (g * CF + nc)[None, :],
                mask=wm,
                other=0.0,
            ).to(tl.float32)
            sig_g = tl.sigmoid(tl.dot(z_s, gw_g, input_precision="ieee"))
            r0 = (1 + g) * CF
            rn = ((L + 1) + g) * CF
            rp = ((2 * L + 1) + g) * CF
            z_r0 = tl.load(z_row[:, None] + (r0 + nc)[None, :], mask=cm, other=0.0)
            z_rn = tl.load(z_row[:, None] + (rn + nc)[None, :], mask=cm, other=0.0)
            z_rp = tl.load(z_row[:, None] + (rp + nc)[None, :], mask=cm, other=0.0)
            tl.store(v_row[:, None] + (r0 + nc)[None, :], z_r0 * sig_g, mask=cm)
            tl.store(v_row[:, None] + (rn + nc)[None, :], z_rn * sig_g, mask=cm)
            tl.store(v_row[:, None] + (rp + nc)[None, :], z_rp * sig_g, mask=cm)


_PointwiseConfig = tuple[int, int, int]
_PointBackwardSchedule = tuple[bool, _PointwiseConfig, _PointwiseConfig]


def _point_backward_schedule(
    focus_dim: int, lmax: int, *, train: bool = False
) -> _PointBackwardSchedule:
    """Resolve the gate-projection and pointwise backward schedule.

    The training traversal recovers each layer's input and stores the
    gate-logit gradient inside the same kernel, a heavier register profile
    with its own swept table; ``train`` selects it. The fused-recompute win
    list applies to the inference profile only.
    """
    if train:
        # The training entries are swept with the gate sigmoids recomputed
        # inside the pointwise kernel (below the bmm regime), so the schedule
        # must launch the same variant.
        recompute_inside = focus_dim < GATE_BMM_MIN_FOCUS_DIM
        return (
            recompute_inside,
            point_train_config(focus_dim, lmax),
            recompute_config(focus_dim, lmax),
        )
    fused_config = point_recompute_config(focus_dim, lmax)
    return (
        fused_config is not None,
        fused_config or point_config(focus_dim, lmax),
        recompute_config(focus_dim, lmax),
    )


def _sigmoid_workspace(
    z: Tensor, gate_width: int, schedule: _PointBackwardSchedule
) -> Tensor | None:
    """Allocate one gate buffer only for a separate projection."""
    if schedule[0]:
        return None
    return z.new_empty((*z.shape[-3:-1], gate_width), dtype=torch.float32)


def _project_gate(z: Tensor, weight: Tensor, sig: Tensor) -> None:
    """Reproduce the forward projection and sigmoid rounding in the adjoint."""
    torch.sigmoid(torch.bmm(z[:, :, : weight.shape[1]], weight), out=sig)


def _launch_stack_point_backward(
    grad: Tensor,
    z_all: Tensor,
    gw_all: Tensor,
    gwt_all: Tensor,
    sig: Tensor | None,
    grad_z: Tensor,
    grad_logit: Tensor | None,
    n_edge: int | torch.SymInt,
    layer: int,
    *,
    lmax: int,
    focus_dim: int,
    n_focus: int,
    use_bmm: bool,
    schedule: _PointBackwardSchedule,
    layer_output: Tensor | None = None,
    layer_input: Tensor | None = None,
    store_logit: bool = True,
) -> None:
    """Launch one gated layer's projection and pointwise backward.

    Passing ``layer_output`` and ``layer_input`` additionally recovers this
    layer's input from its output inside the same kernel, which is what the
    weight gradient contracts against.
    """
    recompute_sigmoid, point_cfg, recompute_cfg = schedule
    if not recompute_sigmoid:
        assert sig is not None
        if use_bmm:
            _project_gate(z_all[layer], gw_all[layer], sig)
        else:
            block_m, warps, stages = recompute_cfg
            wrap_triton(_stack_recompute_kernel)[
                (triton.cdiv(n_edge, block_m), n_focus)
            ](
                z_all,
                gw_all,
                sig,
                n_edge,
                layer,
                L=lmax,
                CF=focus_dim,
                BLOCK_M=block_m,
                num_warps=warps,
                num_stages=stages,
            )
    _launch_point(
        grad,
        z_all,
        sig,
        gwt_all,
        grad_z,
        grad_logit,
        n_edge,
        layer,
        lmax=lmax,
        focus_dim=focus_dim,
        n_focus=n_focus,
        use_bmm=use_bmm,
        config=point_cfg,
        store_logit=store_logit,
        recompute_sigmoid=recompute_sigmoid,
        layer_output=layer_output,
        layer_input=layer_input,
    )


def _launch_gate(
    u: Tensor,
    z_all: Tensor,
    gw_all: Tensor,
    out: Tensor,
    sig: Tensor,
    layer: int,
    lmax: int,
    focus_dim: int,
    config: _PointwiseConfig,
) -> None:
    """Project scalar features and apply one gate to the m = 0 rows."""
    n_focus, n_edge = u.shape[:2]
    use_bmm = focus_dim >= GATE_BMM_MIN_FOCUS_DIM
    if use_bmm:
        _project_gate(z_all[layer], gw_all[layer], sig)
    block_m, warps, stages = config
    wrap_triton(_stack_gate_kernel)[(triton.cdiv(n_edge, block_m), n_focus)](
        u,
        z_all,
        gw_all,
        out,
        sig,
        n_edge,
        layer,
        L=lmax,
        CF=focus_dim,
        SIG_IN=use_bmm,
        BLOCK_M=block_m,
        num_warps=warps,
        num_stages=stages,
    )


def _launch_point(
    grad: Tensor,
    z_all: Tensor,
    sig: Tensor | None,
    gwt_all: Tensor,
    grad_z: Tensor,
    grad_logit: Tensor | None,
    n_edge: int | torch.SymInt,
    layer: int,
    *,
    lmax: int,
    focus_dim: int,
    n_focus: int,
    use_bmm: bool,
    config: _PointwiseConfig,
    store_logit: bool,
    recompute_sigmoid: bool,
    layer_output: Tensor | None = None,
    layer_input: Tensor | None = None,
) -> None:
    """Launch the pointwise derivative with the selected projection schedule."""
    block_m, warps, stages = config
    recover = layer_output is not None and layer_input is not None
    wrap_triton(_stack_point_bwd_kernel)[(triton.cdiv(n_edge, block_m), n_focus)](
        grad,
        z_all,
        sig,
        gwt_all,
        grad_z,
        grad_logit,
        layer_output if recover else grad,
        layer_input if recover else grad,
        n_edge,
        layer,
        L=lmax,
        CF=focus_dim,
        GLOGIT_OUT=use_bmm,
        GLOGIT_STORE=store_logit,
        RECOMPUTE_SIG=recompute_sigmoid,
        RECOVER_INPUT=recover,
        BLOCK_M=block_m,
        num_warps=warps,
        num_stages=stages,
    )


def _gate_values(scalar: Tensor, gw: Tensor) -> tuple[Tensor, Tensor]:
    """Compute the scalar and degree sigmoids once per activation."""
    return torch.sigmoid(scalar), torch.sigmoid(torch.bmm(scalar, gw))


def _apply_gate(z: Tensor, silu_sig: Tensor, sig: Tensor) -> Tensor:
    """Use the same degree gates for m = 0, -1 and +1."""
    focus_dim = silu_sig.shape[-1]
    m0 = focus_dim + sig.shape[-1]
    return torch.cat(
        [
            z[:, :, :focus_dim] * silu_sig,
            z[:, :, focus_dim:m0] * sig,
            z[:, :, m0:] * sig.repeat(1, 1, 2),
        ],
        dim=-1,
    )


def _stack_point_bwd_reference(
    grad: Tensor, z: Tensor, gwt: Tensor, silu_sig: Tensor, sig: Tensor
) -> tuple[Tensor, Tensor]:
    """Differentiate the gate and project the logit cotangent onto the scalar rows."""
    focus_dim = silu_sig.shape[-1]
    m0 = focus_dim + sig.shape[-1]
    scalar = z[:, :, :focus_dim]
    sig2 = sig.repeat(1, 1, 2)
    gz_scalar = grad[:, :, :focus_dim] * silu_sig * (1.0 + scalar * (1.0 - silu_sig))
    gz_gated0 = grad[:, :, focus_dim:m0] * sig
    gz_gated1 = grad[:, :, m0:] * sig2

    grad_sig = (grad[:, :, focus_dim:m0] * z[:, :, focus_dim:m0]) + (
        grad[:, :, m0:] * z[:, :, m0:]
    ).view(sig.shape[0], sig.shape[1], 2, sig.shape[2]).sum(2)
    grad_logit = grad_sig * sig * (1.0 - sig)
    gz_scalar = gz_scalar + torch.bmm(grad_logit, gwt)
    return torch.cat([gz_scalar, gz_gated0, gz_gated1], dim=-1), grad_logit


def _gated_act_impl(
    z: Tensor,
    gw: Tensor,
    gwt: Tensor,
    lmax: int,
    focus_dim: int,
) -> Tensor:
    """Apply the standalone gated activation.

    The transposed gate projection is unused by the forward; it travels with
    the operator so the backward and the second order read it without a
    transposing copy of their own.
    """
    if not supports_tensor(z):
        dtype = torch.promote_types(z.dtype, torch.float32)
        scalar = z[:, :, :focus_dim].to(dtype)
        silu_sig, sig = _gate_values(scalar, gw.to(dtype))
        return _apply_gate(z, silu_sig.to(z.dtype), sig.to(z.dtype))
    lmax = int(lmax)
    focus_dim = int(focus_dim)
    n_focus, n_edge, row = z.shape
    out = torch.empty((n_focus, n_edge, row), device=z.device, dtype=z.dtype)
    if has_no_edges(n_edge):
        return out
    block_m, warps, stages = gate_config(focus_dim, lmax)
    wrap_triton(_gated_act_fwd_kernel)[(triton.cdiv(n_edge, block_m), n_focus)](
        z,
        gw,
        out,
        n_edge,
        L=lmax,
        CF=focus_dim,
        BLOCK_M=block_m,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def _gated_act_bwd_impl(
    grad: Tensor,
    z: Tensor,
    gw: Tensor,
    gwt: Tensor,
    lmax: int,
    focus_dim: int,
) -> tuple[Tensor, Tensor]:
    """Differentiate a standalone activation and its gate projection."""
    if not supports_tensor(grad):
        return _stack_point_bwd_reference(
            grad, z, gwt, *_gate_values(z[:, :, :focus_dim], gw)
        )
    return _point_backward(
        grad,
        z,
        gw,
        gwt,
        lmax,
        focus_dim,
        use_bmm=False,
        schedule=_point_backward_schedule(focus_dim, lmax, train=True),
    )


def _point_backward(
    grad: Tensor,
    z: Tensor,
    gw: Tensor,
    gwt: Tensor,
    lmax: int,
    focus_dim: int,
    *,
    use_bmm: bool,
    schedule: _PointBackwardSchedule,
) -> tuple[Tensor, Tensor]:
    """Apply the pointwise derivative without reconstructing residual inputs."""
    lmax = int(lmax)
    focus_dim = int(focus_dim)
    n_focus, n_edge, row = grad.shape
    gate_width = lmax * focus_dim
    device, dtype = grad.device, grad.dtype
    grad_z = torch.empty((n_focus, n_edge, row), device=device, dtype=dtype)
    grad_logit = torch.empty(
        (n_focus, n_edge, gate_width), device=device, dtype=torch.float32
    )
    if has_no_edges(n_edge):
        return grad_z, grad_logit
    _launch_stack_point_backward(
        grad,
        z.unsqueeze(0),
        gw.unsqueeze(0),
        gwt.unsqueeze(0),
        _sigmoid_workspace(z, gate_width, schedule),
        grad_z,
        grad_logit,
        n_edge,
        0,
        lmax=lmax,
        focus_dim=focus_dim,
        n_focus=n_focus,
        use_bmm=use_bmm,
        schedule=schedule,
    )
    if use_bmm:
        grad_z[:, :, :focus_dim] += torch.bmm(grad_logit.to(dtype), gwt)
    return grad_z, grad_logit


_gated_act_op = torch.library.triton_op("sezm_triton::gated_act", mutates_args=())(
    _gated_act_impl
)
_gated_act_bwd_op = torch.library.triton_op(
    "sezm_triton::gated_act_bwd", mutates_args=()
)(_gated_act_bwd_impl)


@_gated_act_op.register_fake
def _(z, gw, gwt, lmax, focus_dim):
    return torch.empty_like(z)


@_gated_act_bwd_op.register_fake
def _(grad, z, gw, gwt, lmax, focus_dim):
    n_focus, n_edge, row = grad.shape
    return (
        torch.empty_like(grad),
        grad.new_empty(
            (n_focus, n_edge, lmax * focus_dim),
            dtype=torch.float32 if supports_tensor(grad) else grad.dtype,
        ),
    )


def _gated_act_setup_context(ctx, inputs, output):
    z, gw, gwt, lmax, focus_dim = inputs
    ctx.save_for_backward(z, gw, gwt)
    ctx.lmax = lmax
    ctx.focus_dim = focus_dim


def _gated_act_backward(ctx, grad):
    """First order of the standalone gated activation."""
    z, gw, gwt = ctx.saved_tensors
    lmax, focus_dim = int(ctx.lmax), int(ctx.focus_dim)
    grad_z, grad_logit = _gated_act_bwd_op(
        grad.contiguous(), z, gw, gwt, lmax, focus_dim
    )
    # The gate weight reduces the whole edge axis, which cuBLAS handles well;
    # expressed in ATen it stays differentiable for the second order.
    grad_gw = None
    if ctx.needs_input_grad[1]:
        grad_gw = torch.bmm(z[:, :, :focus_dim].transpose(1, 2), grad_logit.to(z.dtype))
    return grad_z, grad_gw, None, None, None


_gated_act_op.register_autograd(
    _gated_act_backward, setup_context=_gated_act_setup_context
)


def _gated_act_bwd_setup_context(ctx, inputs, output):
    grad, z, gw, gwt, lmax, focus_dim = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(grad, z, gw, gwt)
    ctx.lmax = lmax
    ctx.focus_dim = focus_dim


def _gated_act_bwd_backward(ctx, grad_grad_z, grad_grad_logit):
    """Differentiate the standalone gate with compact cotangents."""
    grad, z, gw, gwt = ctx.saved_tensors
    grad_wrt_grad, grad_wrt_z, grad_wrt_gw = gated_activation_second_order(
        grad_grad_z.contiguous() if grad_grad_z is not None else None,
        grad_grad_logit.to(z.dtype).contiguous()
        if grad_grad_logit is not None
        else None,
        grad,
        z,
        gw,
        gwt,
        ctx.lmax,
        ctx.focus_dim,
        fold_logit=False,
    )
    return grad_wrt_grad, grad_wrt_z, grad_wrt_gw, None, None, None


_gated_act_bwd_op.register_autograd(
    _gated_act_bwd_backward, setup_context=_gated_act_bwd_setup_context
)


_gated_act_op.register_autocast("cuda", torch.bfloat16)
_gated_act_bwd_op.register_autocast("cuda", torch.bfloat16)


def fused_gated_activation(
    z: Tensor,
    gw: Tensor,
    gwt: Tensor,
    lmax: int,
    focus_dim: int,
) -> Tensor:
    """Apply the gated SO(2) activation of one layer as a fused operator.

    The scalar (``l = 0``) rows pass through SiLU and drive one sigmoid gate
    per degree; each gate scales the three value rows that share it.

    Parameters
    ----------
    z : Tensor
        Pre-activation in the focus-major m-major layout, with shape
        ``(F, E, ROW)`` where ``ROW = (3 * lmax + 1) * Cf``.
    gw : Tensor
        Gate projection with shape ``(F, Cf, lmax * Cf)``, contiguous.
    gwt : Tensor
        Transposed gate projection with shape ``(F, lmax * Cf, Cf)``,
        contiguous.  Carried alongside ``gw`` so the backward reads it
        without a transposing copy.
    lmax : int
        Maximum degree.
    focus_dim : int
        Per-focus channel width ``Cf``.

    Returns
    -------
    Tensor
        Activated features with shape ``(F, E, ROW)``.
    """
    return _gated_act_op(z, gw, gwt, int(lmax), int(focus_dim))
