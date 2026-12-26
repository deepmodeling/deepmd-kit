# SPDX-License-Identifier: LGPL-3.0-or-later
# ruff: noqa: ANN001, ANN202
"""Bindings and model entry for the fused SO(2) value path, training form.

The CUDA operator ``deepmd::sezm_so2_value_fwd`` (see
``source/op/pt/dpa4/so2_conv_train.cu``) evaluates the value stream of one
``SO2Convolution`` up to the attention aggregation behind one differentiable
boundary: the gather into the edge frame over the structural block-diagonal non-zeros of
the Wigner-D matrix, the edge-conditioned radial degree mixing, the
cross-focus competition weight from the ``l = 0`` scalars, every gated
mixing layer, and the final identity layer with its edge-major store. Narrow
layouts keep the rotated input and all inter-layer activations in a
resident tile kernel; wide layouts compose the rotation kernels and strided
cuBLASLt contractions inside the operator. In both cases only the operator
outputs and backward anchors cross the dispatcher boundary (the stacked
pre-activations ``z_all``, the final gated activation ``u_final``, and the
competition weight ``alpha``).

The backward is one CUDA operator (``deepmd::sezm_so2_value_bwd``): the
rotated input is recomputed by the fused rotate-mix forward, the mixing
traversal runs with its weight contractions, the competition head is
differentiated in closed form from the stored ``alpha``, and the rotation
gradients flow through the fused rotation backward with the contention-free
CSR segment reduction. The weight contractions run only when a parameter
gradient is requested: the force pass (``autograd.grad(E, coord)``)
differentiates the coordinate chain alone, and its parameter-gradient GEMMs
would be discarded. The second order a force loss requires is likewise one
CUDA operator (``deepmd::sezm_so2_value_bwd2``), analytic for the
force-loss regime where the cotangent enters only through the node-feature
gradient. Once the packed Wigner runs have been built, the value path itself
therefore never leaves the CUDA library. The shared run builder evaluates its
quaternion monomials with Triton and contracts them with one framework matmul.

A two-source block gathers ``x[src] + x_dst[dst]`` as the message of every
edge, with ``x_dst`` the destination feature buffer of the edge cache. The
operator takes ``x_dst`` and ``dst`` as optional inputs, adds the destination
row in the gather of every edge, reduces the destination gradient over the
destination CSR view (the trailing ``grad_x_dst`` output of the backward), and
carries the destination cotangent of the force loss through the second order.

The attention span downstream (segmented softmax, flash aggregation, head
gate) runs as the Triton operator composition inside the traced graph,
where the compiler fuses it with its neighbours; a fused CUDA form of that
span was built, measured slower at equal memory, and removed
(``dpa4_cuda.md`` section 12).

Supported configuration
-----------------------
The operator reuses the Triton value-path constraints: ``mmax == 1``, degree
1 to 6, a gated stack with an identity final layer, supported focus widths,
and a radial mixer that is absent or ``degree_channel`` with rank at most 4.
Its additional bounds are at most 256 wide channels for degrees 1--5, or 384
wide channels at degree 6, and at most 4 focus streams. The competition head
is evaluated entirely inside the operator, with an identity competition norm
or the per-focus RMS norm (``focus_norm=True``), whose learnable scales enter
as the ``norm_scale`` input and receive closed-form gradients to both orders.
Unsupported blocks keep the narrower fused paths.

The kernels compute in float32 or bfloat16, the latter under automatic mixed
precision. Their float64 instantiations serve only the numerical validation of
the operator and exist in a build with ``DEEPMD_ENABLE_DPA4_FP64=ON``; see
:func:`float64_available`.
"""

from __future__ import (
    annotations,
)

from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from torch import (
    Tensor,
)

from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    destination_operand,
)

if TYPE_CHECKING:
    from deepmd.pt.model.descriptor.sezm_nn.so2 import (
        SO2Convolution,
    )

__all__ = [
    "SO2ValueTrainCuda",
    "ensure_registered",
    "float64_available",
    "make_cuda_so2_value",
    "op_available",
]


def op_available() -> bool:
    """Check the loaded operator for the destination operand and its adjoint."""
    op = getattr(torch.ops.deepmd, "sezm_so2_value_fwd", None)
    # The original single-source schema also lacks the destination gradient
    # in its backward return tuple, even when the destination input is None.
    return op is not None and any(
        arg.name == "x_dst" for arg in op.default._schema.arguments
    )


def float64_available() -> bool:
    """Return whether the loaded operator carries its float64 kernels.

    Training never reaches them: the model binds the operator for float32
    parameters only, and automatic mixed precision runs in bfloat16. The
    float64 instantiations serve the numerical validation of the operator and
    are compiled by a build with ``DEEPMD_ENABLE_DPA4_FP64=ON``.
    """
    return op_available() and bool(torch.ops.deepmd.sezm_so2_value_supports_float64())


def _alpha_dtype(working: torch.dtype) -> torch.dtype:
    """
    Precision the competition weight and its gradient are carried in.

    The weight is the backward's anchor for the whole competition head, which
    reconstructs the softmax from it (``p = (alpha - ls/F) / (1 - ls)``) and
    divides the traversal's weight gradient by it. Under bfloat16 that chain
    would lose about three decimal digits, which no later promotion recovers,
    so the anchor is kept in accumulator precision; being ``(E, F)`` scalars
    it costs nothing next to the ``(E, F, ROW)`` surfaces. Mirrors
    ``dpa4_sezm::alpha_dtype`` on the operator side.

    Parameters
    ----------
    working : torch.dtype
        Precision of the operator's surfaces.

    Returns
    -------
    torch.dtype
        ``torch.float64`` for a float64 pass, ``torch.float32`` otherwise.
    """
    return torch.float64 if working is torch.float64 else torch.float32


def _fwd_fake(
    x,
    src,
    runs,
    kc,
    cb,
    w_fc,
    fc_bias,
    norm_scale,
    w0_all,
    w1_all,
    gw_all,
    lmax,
    n_focus,
    rank,
    apply_alpha,
    softmax_tau,
    label_smoothing,
    norm_eps,
    x_dst=None,
    dst=None,
):
    n_edge = src.shape[0]
    cf = x.shape[2] // n_focus
    row = (3 * lmax + 1) * cf
    return (
        x.new_empty((n_edge, n_focus, row)),
        x.new_empty((gw_all.shape[0], n_focus, n_edge, row)),
        x.new_empty((n_focus, n_edge, row)),
        x.new_empty((n_edge, n_focus), dtype=_alpha_dtype(x.dtype)),
    )


def _bwd_fake(
    grad_x_local,
    x,
    src,
    src_order,
    src_rowptr,
    runs,
    kc,
    cb,
    w_fc,
    fc_bias,
    norm_scale,
    w0_all,
    w1_all,
    gw_all,
    x_local,
    z_all,
    u_final,
    alpha,
    h_z,
    h_uf,
    h_alpha,
    lmax,
    n_focus,
    rank,
    apply_alpha,
    softmax_tau,
    label_smoothing,
    norm_eps,
    keep_state,
    with_weights,
    x_dst=None,
    dst=None,
    dst_order=None,
    dst_rowptr=None,
):
    # Every output of the operator is a fresh contiguous allocation;
    # ``new_empty`` (never ``empty_like``) keeps the fake from inheriting
    # the strides of a non-contiguous graph input.
    n_gated, n_focus_z, n_edge, row = z_all.shape
    lg = lmax * (row // (3 * lmax + 1))
    if keep_state:
        kept = (
            u_final.new_empty((n_focus_z, n_edge, row)),
            z_all.new_empty((n_gated, n_focus_z, n_edge, row)),
            z_all.new_empty((n_gated, n_focus_z, n_edge, row)),
            z_all.new_empty((n_gated, n_focus_z, n_edge, lg)),
            (
                alpha.new_empty((n_edge, n_focus_z))
                if apply_alpha
                else alpha.new_empty((0, n_focus_z))
            ),
        )
    else:
        kept = (
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
            x.new_empty(0),
        )
    return (
        x.new_empty(x.shape),
        runs.new_empty(runs.shape),
        kc.new_empty(kc.shape),
        cb.new_empty(cb.shape) if rank > 0 else x.new_empty(0),
        (
            w_fc.new_empty(w_fc.shape)
            if (with_weights and w_fc is not None)
            else x.new_empty(0)
        ),
        (
            fc_bias.new_empty(fc_bias.shape)
            if (with_weights and fc_bias is not None)
            else x.new_empty(0)
        ),
        (w0_all.new_empty(w0_all.shape) if with_weights else x.new_empty(0)),
        (w1_all.new_empty(w1_all.shape) if with_weights else x.new_empty(0)),
        (gw_all.new_empty(gw_all.shape) if with_weights else x.new_empty(0)),
        *kept,
        (
            norm_scale.new_empty(norm_scale.shape)
            if (with_weights and apply_alpha and norm_scale is not None)
            else x.new_empty(0)
        ),
        x_dst.new_empty(x_dst.shape) if x_dst is not None else x.new_empty(0),
    )


def _bwd2_fake(
    h_gx,
    h_gruns,
    h_gkc,
    grad_x_local,
    x,
    src,
    src_order,
    src_rowptr,
    runs,
    kc,
    cb,
    w_fc,
    fc_bias,
    norm_scale,
    w0_all,
    w1_all,
    gw_all,
    x_local,
    z_all,
    u_final,
    alpha,
    kept_grad_u0,
    kept_upstream,
    kept_grad_z,
    kept_gate_logit,
    kept_grad_alpha_mix,
    lmax,
    n_focus,
    rank,
    apply_alpha,
    softmax_tau,
    label_smoothing,
    norm_eps,
    h_gxd=None,
    x_dst=None,
    dst=None,
    dst_order=None,
    dst_rowptr=None,
):
    return (
        grad_x_local.new_empty(grad_x_local.shape),
        x.new_empty(x.shape),
        runs.new_empty(runs.shape),
        kc.new_empty(kc.shape),
        cb.new_empty(cb.shape) if rank > 0 else x.new_empty(0),
        w_fc.new_empty(w_fc.shape) if w_fc is not None else x.new_empty(0),
        (fc_bias.new_empty(fc_bias.shape) if fc_bias is not None else x.new_empty(0)),
        (
            norm_scale.new_empty(norm_scale.shape)
            if (apply_alpha and norm_scale is not None)
            else x.new_empty(0)
        ),
        w0_all.new_empty(w0_all.shape),
        w1_all.new_empty(w1_all.shape),
        gw_all.new_empty(gw_all.shape),
        x_local.new_empty(x_local.shape) if apply_alpha else x.new_empty(0),
        (
            alpha.new_empty(alpha.shape)
            if apply_alpha
            else alpha.new_empty((0, alpha.shape[1]))
        ),
        z_all.new_empty(z_all.shape),
        # The force-regime first order never reads ``u_final`` (its weight
        # contractions are skipped and the alpha gradient contracts against
        # the stored output), so its curvature slot stays a placeholder.
        x.new_empty(0),
        x_dst.new_empty(x_dst.shape) if x_dst is not None else x.new_empty(0),
    )


@cache
def _register_ops() -> None:
    """Register the fake implementations the compile pipeline requires once."""
    torch.library.register_fake("deepmd::sezm_so2_value_fwd")(_fwd_fake)
    torch.library.register_fake("deepmd::sezm_so2_value_bwd")(_bwd_fake)
    torch.library.register_fake("deepmd::sezm_so2_value_bwd2")(_bwd2_fake)


def ensure_registered() -> None:
    """Register fake implementations when the op is available."""
    if op_available():
        _register_ops()


def _value_train_impl(
    x: Tensor,
    src: Tensor,
    src_order: Tensor,
    src_rowptr: Tensor,
    runs: Tensor,
    kc: Tensor,
    cb: Tensor,
    w_fc: Tensor | None,
    fc_bias: Tensor | None,
    norm_scale: Tensor | None,
    w0_all: Tensor,
    w1_all: Tensor,
    gw_all: Tensor,
    lmax: int,
    n_focus: int,
    rank: int,
    apply_alpha: bool,
    softmax_tau: float,
    label_smoothing: float,
    norm_eps: float,
    x_dst: Tensor | None = None,
    dst: Tensor | None = None,
    dst_order: Tensor | None = None,
    dst_rowptr: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run the fused value-path forward.

    The source CSR view rides through untouched so the autograd context can
    hand it to the backward's segment reduction; a two-source call passes the
    destination operand ``x_dst`` with its edge index ``dst``, and its
    destination CSR view rides through for the same reason. A convolution with a real
    competition norm passes the norm's learnable scales as ``norm_scale``
    (with its epsilon as ``norm_eps``); the operator folds the per-focus RMS
    normalization into the head and differentiates it in closed form like
    the other head parameters.

    Returns ``(x_local, z_all, u_final, alpha)`` with ``x_local`` edge-major
    ``(E, F, ROW)`` and the remaining three the backward anchors.
    """
    del src_order, src_rowptr, dst_order, dst_rowptr
    return torch.ops.deepmd.sezm_so2_value_fwd(
        x.contiguous(),
        src,
        runs,
        kc.contiguous(),
        cb.contiguous(),
        w_fc.to(x.dtype) if w_fc is not None else None,
        fc_bias.to(x.dtype) if fc_bias is not None else None,
        norm_scale.to(x.dtype) if norm_scale is not None else None,
        w0_all,
        w1_all,
        gw_all,
        int(lmax),
        int(n_focus),
        int(rank),
        bool(apply_alpha),
        float(softmax_tau),
        float(label_smoothing),
        float(norm_eps),
        x_dst.contiguous() if x_dst is not None else None,
        dst,
    )


_value_train_op = torch.library.custom_op(
    "deepmd_cuda::so2_value_train",
    _value_train_impl,
    mutates_args=(),
)


@_value_train_op.register_fake
def _(
    x,
    src,
    src_order,
    src_rowptr,
    runs,
    kc,
    cb,
    w_fc,
    fc_bias,
    norm_scale,
    w0_all,
    w1_all,
    gw_all,
    lmax,
    n_focus,
    rank,
    apply_alpha,
    softmax_tau,
    label_smoothing,
    norm_eps,
    x_dst=None,
    dst=None,
    dst_order=None,
    dst_rowptr=None,
):
    return _fwd_fake(
        x,
        src,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        lmax,
        n_focus,
        rank,
        apply_alpha,
        softmax_tau,
        label_smoothing,
        norm_eps,
        x_dst,
        dst,
    )


def _value_train_bwd_impl(
    grad_x_local: Tensor,
    x: Tensor,
    src: Tensor,
    src_order: Tensor,
    src_rowptr: Tensor,
    runs: Tensor,
    kc: Tensor,
    cb: Tensor,
    w_fc: Tensor | None,
    fc_bias: Tensor | None,
    norm_scale: Tensor | None,
    w0_all: Tensor,
    w1_all: Tensor,
    gw_all: Tensor,
    x_local: Tensor,
    z_all: Tensor,
    u_final: Tensor,
    alpha: Tensor,
    h_z: Tensor | None,
    h_uf: Tensor | None,
    h_alpha: Tensor | None,
    lmax: int,
    n_focus: int,
    rank: int,
    apply_alpha: bool,
    softmax_tau: float,
    label_smoothing: float,
    norm_eps: float,
    keep_state: bool,
    with_weights: bool,
    x_dst: Tensor | None = None,
    dst: Tensor | None = None,
    dst_order: Tensor | None = None,
    dst_rowptr: Tensor | None = None,
) -> tuple[
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
]:
    """First order of the fused value path, one CUDA operator call.

    Under ``keep_state`` (the force regime) the mixing traversal's per-layer
    surfaces, the total input gradient and the scalar competition contraction
    ride out as trailing outputs; the second order consumes them and replays
    nothing. The weight contractions run only under ``with_weights``; with
    the competition norm active they include the norm scales, whose gradient
    leaves through the ``grad_scale`` output (zero-sized otherwise). The
    trailing ``grad_x_dst`` output carries the destination-operand gradient
    of a two-source call and is zero-sized otherwise.
    """
    return torch.ops.deepmd.sezm_so2_value_bwd(
        grad_x_local,
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        h_z,
        h_uf,
        h_alpha,
        int(lmax),
        int(n_focus),
        int(rank),
        bool(apply_alpha),
        float(softmax_tau),
        float(label_smoothing),
        float(norm_eps),
        bool(keep_state),
        bool(with_weights),
        None if x_dst is None else x_dst.contiguous(),
        dst,
        dst_order,
        dst_rowptr,
    )


_value_train_bwd_op = torch.library.custom_op(
    "deepmd_cuda::so2_value_train_bwd",
    _value_train_bwd_impl,
    mutates_args=(),
)


_value_train_bwd_op.register_fake(_bwd_fake)


def _value_train_bwd_setup_context(ctx, inputs, output):
    (
        grad_x_local,
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        h_z,
        h_uf,
        h_alpha,
        lmax,
        n_focus,
        rank,
        apply_alpha,
        softmax_tau,
        label_smoothing,
        norm_eps,
        keep_state,
        with_weights,
        x_dst,
        dst,
        dst_order,
        dst_rowptr,
    ) = inputs
    kept = output[9:14] if keep_state else (None, None, None, None, None)
    ctx.save_for_backward(
        grad_x_local,
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        x_dst,
        dst,
        dst_order,
        dst_rowptr,
        *kept,
    )
    ctx.set_materialize_grads(False)
    ctx.had_upstream = h_z is not None or h_uf is not None or h_alpha is not None
    ctx.keep_state = keep_state
    ctx.lmax = lmax
    ctx.n_focus = n_focus
    ctx.rank = rank
    ctx.apply_alpha = apply_alpha
    ctx.softmax_tau = softmax_tau
    ctx.label_smoothing = label_smoothing
    ctx.norm_eps = norm_eps


def _value_train_bwd_backward(ctx, h_gx, *h_rest: Tensor | None):
    """Analytic second order, force-loss regime.

    The force graph sends cotangents through the node-feature, packed-run
    and degree-kernel gradients, whose producers precede this operator on
    the coordinate graph, and through the destination-operand gradient of a
    two-source call; the parameter gradients feed the optimizer and carry
    none. The whole linearization runs as one CUDA operator call.
    """
    h_gruns, h_gkc, h_gxd = h_rest[0], h_rest[1], h_rest[-1]
    if h_gx is None and all(h is None for h in h_rest):
        return (None,) * 34
    if any(h is not None for h in h_rest[2:-1]) or ctx.had_upstream:
        raise NotImplementedError(
            "sezm_so2_value_bwd second order supports the force-loss regime "
            "only: cotangents on parameter gradients are not implemented"
        )
    (
        grad_x_local,
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        x_dst,
        dst,
        dst_order,
        dst_rowptr,
        kept_grad_u0,
        kept_upstream,
        kept_grad_z,
        kept_gate_logit,
        kept_grad_alpha_mix,
    ) = ctx.saved_tensors
    apply_alpha = bool(ctx.apply_alpha)
    rank = int(ctx.rank)
    (
        grad_grad_x_local,
        gx2,
        gruns2,
        gkc2,
        gcb2,
        gwfc2,
        gbias2,
        gscale2,
        gw02,
        gw12,
        ggw2,
        gxl2,
        galpha2,
        gz2,
        _guf2,
        gxd2,
    ) = torch.ops.deepmd.sezm_so2_value_bwd2(
        h_gx.contiguous() if h_gx is not None else torch.zeros_like(x),
        h_gruns,
        h_gkc,
        grad_x_local,
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        kept_grad_u0,
        kept_upstream,
        kept_grad_z,
        kept_gate_logit,
        kept_grad_alpha_mix,
        int(ctx.lmax),
        int(ctx.n_focus),
        rank,
        apply_alpha,
        float(ctx.softmax_tau),
        float(ctx.label_smoothing),
        float(ctx.norm_eps),
        h_gxd.contiguous() if h_gxd is not None else None,
        None if x_dst is None else x_dst.contiguous(),
        dst,
        dst_order,
        dst_rowptr,
    )
    # inputs: grad_x_local, x, src, src_order, src_rowptr, runs, kc, cb,
    # w_fc, fc_bias, norm_scale, w0_all, w1_all, gw_all, x_local, z_all,
    # u_final, alpha, h_z, h_uf, h_alpha, lmax, n_focus, rank, apply_alpha,
    # softmax_tau, label_smoothing, norm_eps, keep_state, with_weights,
    # x_dst, dst, dst_order, dst_rowptr.
    return (
        grad_grad_x_local,
        gx2,
        None,
        None,
        None,
        gruns2,
        gkc2,
        gcb2 if rank > 0 else None,
        gwfc2 if (apply_alpha and w_fc is not None) else None,
        gbias2 if (apply_alpha and fc_bias is not None) else None,
        gscale2 if (apply_alpha and norm_scale is not None) else None,
        gw02,
        gw12,
        ggw2,
        gxl2 if (apply_alpha and gxl2.numel() > 0) else None,
        gz2,
        # The first order never reads ``u_final`` in this regime; ``guf2``
        # is a zero-sized placeholder and its cotangent stays ``None``.
        None,
        galpha2 if apply_alpha else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        gxd2 if x_dst is not None else None,
        None,
        None,
        None,
    )


_value_train_bwd_op.register_autograd(
    _value_train_bwd_backward, setup_context=_value_train_bwd_setup_context
)


def _value_train_setup_context(ctx, inputs, output):
    (
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        lmax,
        n_focus,
        rank,
        apply_alpha,
        softmax_tau,
        label_smoothing,
        norm_eps,
        x_dst,
        dst,
        dst_order,
        dst_rowptr,
    ) = inputs
    x_local, z_all, u_final, alpha = output
    ctx.save_for_backward(
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        x_dst,
        dst,
        dst_order,
        dst_rowptr,
    )
    # The anchors have no consumer outside this context; their cotangents
    # must stay ``None`` rather than materialize as zero surfaces.
    ctx.set_materialize_grads(False)
    ctx.lmax = lmax
    ctx.n_focus = n_focus
    ctx.rank = rank
    ctx.apply_alpha = apply_alpha
    ctx.softmax_tau = softmax_tau
    ctx.label_smoothing = label_smoothing
    ctx.norm_eps = norm_eps


def _value_train_backward(ctx, grad_x_local, h_z, h_uf, h_alpha):
    """First order of the fused value path, one CUDA operator call."""
    (
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        x_dst,
        dst,
        dst_order,
        dst_rowptr,
    ) = ctx.saved_tensors
    apply_alpha = bool(ctx.apply_alpha)
    rank = int(ctx.rank)
    grad_x_local = (
        grad_x_local.contiguous()
        if grad_x_local is not None
        else torch.zeros_like(x_local)
    )
    # Under an ambient grad mode a second differentiation is coming (the
    # force regime), so the traversal retains its linearization surfaces
    # and the second order replays nothing.
    keep_state = torch.is_grad_enabled()
    # The force pass differentiates the coordinate chain alone; the
    # parameter-gradient contractions run only when some parameter slot
    # actually requests a gradient.
    needs = ctx.needs_input_grad
    with_weights = any(needs[i] for i in (7, 8, 9, 10, 11, 12))
    res = _value_train_bwd_op(
        grad_x_local,
        x,
        src,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w_fc,
        fc_bias,
        norm_scale,
        w0_all,
        w1_all,
        gw_all,
        x_local,
        z_all,
        u_final,
        alpha,
        h_z,
        h_uf,
        h_alpha,
        int(ctx.lmax),
        int(ctx.n_focus),
        rank,
        apply_alpha,
        float(ctx.softmax_tau),
        float(ctx.label_smoothing),
        float(ctx.norm_eps),
        keep_state,
        with_weights,
        x_dst,
        dst,
        dst_order,
        dst_rowptr,
    )
    (
        grad_x,
        grad_runs,
        grad_kc,
        grad_cb,
        grad_w_fc,
        grad_bias,
        grad_w0,
        grad_w1,
        grad_gw,
    ) = res[:9]
    # inputs: x, src, src_order, src_rowptr, runs, kc, cb, w_fc, fc_bias,
    # norm_scale, w0_all, w1_all, gw_all, lmax, n_focus, rank, apply_alpha,
    # softmax_tau, label_smoothing, norm_eps, x_dst, dst, dst_order,
    # dst_rowptr.
    return (
        grad_x,
        None,
        None,
        None,
        grad_runs,
        grad_kc,
        grad_cb if rank > 0 else None,
        grad_w_fc if (with_weights and apply_alpha and w_fc is not None) else None,
        (grad_bias if (with_weights and apply_alpha and fc_bias is not None) else None),
        (
            res[14]
            if (with_weights and apply_alpha and norm_scale is not None)
            else None
        ),
        grad_w0 if with_weights else None,
        grad_w1 if with_weights else None,
        grad_gw if with_weights else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        res[15] if x_dst is not None else None,
        None,
        None,
        None,
    )


_value_train_op.register_autograd(
    _value_train_backward, setup_context=_value_train_setup_context
)

# Under autocast the node features arrive in bfloat16 while the Wigner
# buffer and the parameters are float32, a mix the kernel cannot consume.
# Align every floating-point input to the autocast dtype exactly as the
# built-in matmuls do; the casts are recorded by autograd, so parameters
# still accumulate float32 gradients. Inert outside an autocast region.
_value_train_op.register_autocast("cuda", torch.bfloat16)
_value_train_bwd_op.register_autocast("cuda", torch.bfloat16)


class SO2ValueTrainCuda:
    """Per-convolution entry running the value path through the fused kernel.

    The call contract mirrors ``_TritonSO2ValuePath``: it returns the
    post-focus-compete local features ``(E, F, D_m, Cf)`` and the projected
    radial features whose ``l = 0`` slice feeds the attention aggregation.

    The competition head runs entirely inside the operator. A convolution
    with a real (non-identity) competition norm passes the norm's learnable
    scales through the ``norm_scale`` input; the operator folds the
    per-focus RMS normalization into the head and returns the scales'
    gradients alongside the other head parameters'.

    The stacked weights are assembled from the live parameters on every call
    and must not be cached across calls: the first call may run inside a
    ``make_fx`` fake-tensor trace, where a cache would capture fake weights,
    and eager weights may change when a checkpoint is loaded after
    construction.
    """

    def __init__(self, conv: SO2Convolution) -> None:
        self._conv = conv
        from deepmd.pt_expt.kernels.cuda.dpa4.so2_conv import (
            wigner_run_tables,
        )

        run_coeff, _, run_exponents, _ = wigner_run_tables(conv.lmax)
        # The table is a non-persistent buffer of the convolution: it moves
        # with the module and every trace captures it as a real tensor.
        conv.register_buffer(
            "_cuda_run_coeff",
            run_coeff.to(device=next(conv.parameters()).device),
            persistent=False,
        )
        self._run_exponents = [int(value) for value in run_exponents.reshape(-1)]

    def _run_coefficients(self, dtype: torch.dtype) -> Tensor:
        """Return the packed-run coefficient table in the compute dtype."""
        return self._conv._cuda_run_coeff.to(dtype=dtype)

    @torch.amp.autocast("cuda", enabled=False)
    def edge_runs(self, edge_cache: Any) -> Tensor:
        """Build and cache the packed Wigner rows shared by every block."""
        store = getattr(edge_cache, "csr_cache", None)
        key = f"runs:{self._conv.lmax}"
        runs = None if store is None else store.get(key)
        if runs is None:
            from deepmd.pt_expt.kernels.triton.sezm.wigner_monomials import (
                wigner_monomials,
            )

            quaternion = edge_cache.edge_quat
            monomials = wigner_monomials(
                quaternion,
                self._run_exponents,
                2 * self._conv.lmax,
            )
            runs = torch.matmul(
                monomials,
                self._run_coefficients(monomials.dtype).transpose(0, 1),
            )
            if store is not None:
                store[key] = runs
        return runs

    def _pack_weights(self, *, differentiable: bool) -> tuple[Tensor, Tensor, Tensor]:
        """Stack the SO(2) block weights and gate projections per layer.

        Mirrors the Triton value path: ``(w0_all, w1_all, gw_all)`` with
        shapes ``(n_layers, F, M0, M0)``, ``(n_layers, F, M1, M1)`` and
        ``(n_gated, F, Cf, lmax * Cf)``, all in the ``(in, out)`` convention.
        """
        conv = self._conv
        m0 = (conv.lmax + 1) * conv.so2_focus_dim
        w0_list, w1_list, gw_list = [], [], []
        # A parity map has no W_v block, so its |m| = 1 block is
        # [[W_u, 0], [0, W_u]] and the kernels read the shared W_u of one sign.
        m1 = (1 if conv.parity else 2) * conv.lmax * conv.so2_focus_dim
        for layer, linear in enumerate(conv.so2_linears):
            weight = linear._build_so2_weight()
            if not differentiable:
                weight = weight.detach()
            weight = weight.permute(1, 0, 2)  # (F, D_m*Cf, D_m*Cf)
            w0_list.append(weight[:, :m0, :m0])
            w1_list.append(weight[:, m0 : m0 + m1, m0 : m0 + m1])
            non_linear = conv.non_linearities[layer]
            if type(non_linear).__name__ == "GatedActivation":
                gate = non_linear.gate_linear.weight
                if not differentiable:
                    gate = gate.detach()
                gw_list.append(
                    gate.view(
                        conv.so2_focus_dim,
                        conv.n_focus,
                        conv.lmax * conv.so2_focus_dim,
                    ).permute(1, 0, 2)
                )
        return (
            torch.stack(w0_list).contiguous(),
            torch.stack(w1_list).contiguous(),
            torch.stack(gw_list).contiguous(),
        )

    def __call__(
        self,
        x: Tensor,
        edge_cache: Any,
        radial_feat: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute the SO(2) local features and radial features.

        Parameters
        ----------
        x : Tensor
            Node features with shape (N, D, C_wide).
        edge_cache : EdgeCache
            Precomputed edge cache providing the edge endpoints, the
            quaternions and, for a two-source block, the destination feature
            buffer ``destination_message`` with shape (N, D, C_wide).
        radial_feat : Tensor
            Per-edge radial features with shape (E, lmax+1, C).

        Returns
        -------
        x_local : Tensor
            Post-focus-compete local features with shape (E, F, D_m, Cf).
        rad_feat : Tensor
            Projected radial features with shape (E, lmax+1, C_wide).
        """
        from deepmd.pt_expt.descriptor.dpa4_nn.edge_cache import (
            cached_edge_csr,
        )
        from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
            _mixer_basis,
        )

        conv = self._conv
        src = edge_cache.src
        ensure_registered()
        runs = self.edge_runs(edge_cache)
        w0_all, w1_all, gw_all = self._pack_weights(differentiable=conv.training)

        rad_feat = (
            conv.radial_hidden_proj(radial_feat)
            if conv.radial_hidden_proj is not None
            else radial_feat
        )
        mixer = conv.radial_degree_mixer
        if mixer is None:
            kc = rad_feat
            cb = rad_feat.new_zeros(1)
            rank = 0
        else:
            kc = torch.matmul(rad_feat.flatten(1), mixer.weight)
            cb = _mixer_basis(mixer)
            rank = mixer.rank

        # The endpoint CSR views are built once per step and kept on the edge
        # cache (the caller normally pre-populates the source view); a
        # cache-less caller pays for its own. A two-source block adds the
        # destination rows of ``destination_message`` to every gathered
        # source row, so its gradient reduces over the destination view.
        src_order, src_rowptr = cached_edge_csr(edge_cache, "src", x.shape[0])
        x_dst = destination_operand(conv, edge_cache)
        dst, dst_order, dst_rowptr = None, None, None
        if x_dst is not None:
            dst = edge_cache.dst
            dst_order, dst_rowptr = cached_edge_csr(edge_cache, "dst", x_dst.shape[0])
        apply_alpha = bool(conv.focus_compete and conv.n_focus > 1)
        # A real competition norm hands its learnable scales to the operator,
        # which folds the per-focus RMS normalization into the head; the
        # identity norm (``nn.Identity`` on ``pt``, an unbound ``None`` hook
        # on ``dpmodel``) passes nothing.
        norm = conv.focus_compete_norm if apply_alpha else None
        has_norm = norm is not None and type(norm).__name__ != "Identity"
        x_local, _z_all, _u_final, _alpha = _value_train_op(
            x,
            src,
            src_order,
            src_rowptr,
            runs,
            kc,
            cb,
            conv.adamw_focus_compete_w if apply_alpha else None,
            conv.focus_compete_bias if apply_alpha else None,
            norm.adam_scale if has_norm else None,
            w0_all,
            w1_all,
            gw_all,
            conv.lmax,
            conv.n_focus,
            rank,
            apply_alpha,
            float(conv.focus_softmax_tau),
            float(conv.focus_label_smoothing),
            float(norm.eps) if has_norm else 0.0,
            x_dst,
            dst,
            dst_order,
            dst_rowptr,
        )
        n_edge = src.shape[0]
        reduced_dim = 3 * conv.lmax + 1
        return (
            x_local.view(n_edge, conv.n_focus, reduced_dim, conv.so2_focus_dim),
            rad_feat,
        )


def make_cuda_so2_value(conv: SO2Convolution) -> SO2ValueTrainCuda | None:
    """Build the fused CUDA value-path entry for a convolution block.

    Returns ``None`` unless the CUDA operator is loaded and ``conv`` matches
    the supported configuration; the caller then keeps the narrower fused
    paths. The Triton value-path constraints are reused as the base
    admission, with the kernel-specific bounds on top.
    """
    if not op_available():
        return None
    from deepmd.pt_expt.kernels.triton.sezm.so2_value_path import (
        _is_supported,
    )

    if not _is_supported(conv):
        return None
    c_wide = conv.n_focus * conv.so2_focus_dim
    if conv.n_focus > 4 or c_wide > 384 or (c_wide > 256 and conv.lmax != 6):
        return None
    if conv.focus_compete and conv.n_focus > 1:
        # The identity competition norm is spelled ``nn.Identity`` on the pt
        # backend and an unbound (``None``) hook on the dpmodel/pt_expt one;
        # the per-focus RMS norm runs inside the operator off its
        # ``adam_scale`` parameter. Any other norm module has no closed
        # form here.
        norm = conv.focus_compete_norm
        if norm is not None and type(norm).__name__ not in (
            "Identity",
            "ScalarRMSNorm",
        ):
            return None
    ensure_registered()
    return SO2ValueTrainCuda(conv)
