# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bindings and model entry for the fused DPA4 / SeZM SO(2) convolution.

The CUDA operator ``deepmd::dpa4_so2_conv`` (see
``cpp/ops/torch/dpa4/gpu/nv/so2_conv/so2_conv.cu``) evaluates the whole per-edge span of one
``SO2Convolution``: the attention logits and their envelope-gated segment
softmax, the Wigner rotation into the edge frame, the radial degree mixer, the
gated mixing stack, the inverse rotation, the attention weighting, the
destination reduction and the output-side head gate. The operator returns the
node aggregate and three auxiliary tensors for the coordinate backward pass.

Supported configuration
-----------------------
``mmax == 1``, degree 1 to 6, focus width 32 or 64, one attention head, any
focus-stream count, an attention layout matching the value stream, two or more
mixing layers with an identity final layer, and a radial mixer that is either
absent or ``degree_channel`` of positive rank. The kernels are templated on degree
and focus width only; every other dimension is a runtime argument. A bridged
model reaches the kernels unchanged, because its contact clamp acts on the edge
lengths before the envelope and the radial features are built.

Execution contract
------------------
* Consumers share stable endpoint permutations and row pointers. Forward
  reduces by destination and saves the source view for backward. Stable
  ordering fixes the summation order within each segment.
* The operator computes the attention weights itself with an online softmax
  whose running maximum starts at the null-mass logit, matching the reference
  ``segment_envelope_gated_softmax`` exactly, and emits the finished weights as
  an output. The backward consumes those weights in the kernel and assembles
  the softmax, logit, query, key, radial-bias and envelope cotangents from
  plain tensor operations that the compile pipeline fuses.
* ``alpha``, ``pre_gate`` and ``z_all`` carry the saved attention, gate input and
  preactivations. ``set_materialize_grads(False)`` skips their zero gradients.
* Eager calls pack the current parameters into forward and transpose planes.
  CUDA freeze prepares the same planes once on the private evaluation copy
  and traces them as constants.
* The rotation contracts only the degree-block entries of the Wigner matrix.
  That is exact for the block-diagonal Wigner-D the model builds and is the same
  contract the Triton flash aggregation already uses for its inverse rotation;
  it differs from a dense random matrix.
* Cross-focus competition scales the finished weight outside the softmax, so it
  rides through the kernel as an optional per-``(edge, focus)`` multiplier and
  the backward splits its cotangent from the raw softmax weight.
* When the destination operand is present, each edge gathers
  ``x[src] + x_dst[dst]`` and its adjoint reduces onto both endpoints.
"""

from __future__ import (
    annotations,
)

from typing import (
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    destination_operand,
)
from deepmd.execution.kernels.dispatch import (
    backend_device,
    bind_operator,
    use_amp_infer,
)
from deepmd.execution.kernels.dpa4.gpu.nv import (
    supports_inference,
)
from deepmd.execution.kernels.dpa4.gpu.nv.cuda import (
    wigner_runs,
)
from deepmd.execution.kernels.dpa4.so2 import (
    degree_kernel,
    mixing_stack_supported,
    mixing_weights,
    uniform_mixer,
)
from deepmd.execution.kernels.dpa4.topology import (
    cached_edge_csr,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)

__all__ = [
    "SO2ConvCuda",
    "make_cuda_so2_conv",
    "op_available",
    "pack_conv_weight",
]


def op_available() -> bool:
    """Check the CUDA implementation and its coordinate pullback."""
    return supports_inference("dpa4_so2_conv")


def _forward_fake(
    x: torch.Tensor,
    x_dst: torch.Tensor | None,
    src: torch.Tensor,
    dst: torch.Tensor,
    dst_order: torch.Tensor,
    dst_rowptr: torch.Tensor,
    src_order: torch.Tensor,
    src_rowptr: torch.Tensor,
    runs: torch.Tensor,
    kc: torch.Tensor,
    cb: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    gw: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    logit_w: torch.Tensor,
    null_logit: torch.Tensor,
    env: torch.Tensor,
    rad0: torch.Tensor,
    fscale: torch.Tensor,
    head_gate: torch.Tensor,
    rescale: torch.Tensor,
    lmax: int,
    focus_dim: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del src, dst, dst_order, dst_rowptr, src_order, src_rowptr
    del kc, cb, w1, gw, q, k, logit_w, null_logit, env, rad0, fscale
    del rescale, rank
    row = (3 * int(lmax) + 1) * int(focus_dim)
    n_focus = x.shape[2] // int(focus_dim)
    n_head = head_gate.shape[2]
    node = x.new_empty(x.shape[0], (int(lmax) + 1) ** 2, x.shape[2])
    return (
        node,
        x.new_empty(runs.shape[0], n_focus, n_head),
        torch.empty_like(node),
        x.new_empty(w0.shape[1], runs.shape[0], n_focus, row),
    )


def _backward_fake(
    grad_out: torch.Tensor,
    z_all: torch.Tensor,
    x: torch.Tensor,
    x_dst: torch.Tensor | None,
    dst: torch.Tensor,
    src_order: torch.Tensor,
    src_rowptr: torch.Tensor,
    dst_order: torch.Tensor | None,
    dst_rowptr: torch.Tensor | None,
    runs: torch.Tensor,
    kc: torch.Tensor,
    cb: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    gw: torch.Tensor,
    alpha: torch.Tensor,
    head_gate: torch.Tensor,
    rescale: torch.Tensor,
    lmax: int,
    focus_dim: int,
    rank: int,
) -> tuple[torch.Tensor, ...]:
    del grad_out, z_all, dst, src_order, src_rowptr, dst_order, dst_rowptr
    del cb, w0, w1, gw, head_gate, rescale
    del lmax, focus_dim, rank
    return (
        x.new_empty(x.shape),
        x.new_empty(x.shape) if x_dst is not None else x.new_empty(0),
        runs.new_empty(runs.shape),
        kc.new_empty(kc.shape),
        alpha.new_empty(alpha.shape),
    )


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple) -> None:
    """Save attention and convolution inputs for the coordinate adjoint."""
    (
        x,
        x_dst,
        src,
        dst,
        dst_order,
        dst_rowptr,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w0,
        w1,
        gw,
        q,
        k,
        logit_w,
        null_logit,
        env,
        rad0,
        fscale,
        head_gate,
        rescale,
        lmax,
        focus_dim,
        rank,
    ) = inputs
    del null_logit, rad0
    # Only the two-source adjoint reduces onto destination nodes.
    ctx.save_for_backward(
        x_dst,
        dst_order if x_dst is not None else None,
        dst_rowptr if x_dst is not None else None,
        output[1],
        output[2],
        output[3],
        x,
        src,
        dst,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w0,
        w1,
        gw,
        q,
        k,
        logit_w,
        env,
        fscale,
        head_gate,
        rescale,
    )
    ctx.lmax = int(lmax)
    ctx.focus_dim = int(focus_dim)
    ctx.rank = int(rank)
    ctx.set_materialize_grads(False)


def _backward(ctx: Any, grad_out: torch.Tensor, *aux: Any) -> tuple:
    """Differentiate the node aggregate with respect to both message inputs."""
    (
        x_dst,
        dst_order,
        dst_rowptr,
        alpha,
        pre_gate,
        z_all,
        x,
        src,
        dst,
        src_order,
        src_rowptr,
        runs,
        kc,
        cb,
        w0,
        w1,
        gw,
        q,
        k,
        logit_w,
        env,
        fscale,
        head_gate,
        rescale,
    ) = ctx.saved_tensors
    grad_out = grad_out.contiguous()
    g_x, g_x_dst, g_runs, g_kc, g_weight = torch.ops.deepmd.dpa4_so2_conv_backward(
        grad_out,
        z_all,
        x,
        x_dst,
        dst,
        src_order,
        src_rowptr,
        dst_order,
        dst_rowptr,
        runs,
        kc,
        cb,
        w0,
        w1,
        gw,
        alpha,
        head_gate,
        rescale,
        ctx.lmax,
        ctx.focus_dim,
        ctx.rank,
    )

    # === Step 1. Head-gate cotangent, a node-level reduction ===
    n_node, n_focus, n_head = head_gate.shape
    head_dim = ctx.focus_dim // n_head
    g_head_gate = (
        (grad_out * pre_gate).sum(1).reshape(n_node, n_focus, n_head, head_dim).sum(-1)
    )

    # === Step 2. Softmax and logit cotangents ===
    # The kernel differentiates through the weight it applied and the saved
    # weight carries the optional competition scale, so the raw softmax weight
    # is recovered before the Jacobian. The null mass keeps the weights from
    # summing to one but leaves the Jacobian form unchanged, because it does
    # not depend on any logit.
    if fscale.numel() > 0:
        fs = fscale.unsqueeze(-1)
        # Label smoothing gives every focus a strict positive lower bound, so
        # recovering the unscaled softmax weight is an exact division.
        raw_alpha = alpha / fs
        g_alpha = g_weight * fs
        g_fscale = (g_weight * raw_alpha).sum(-1)
    else:
        raw_alpha = alpha
        g_alpha = g_weight
        g_fscale = None
    seg = alpha.new_zeros(n_node, n_focus, n_head)
    seg.index_add_(0, dst, raw_alpha * g_alpha)
    g_logit = raw_alpha * (g_alpha - seg.index_select(0, dst))  # (E, F, H)

    # === Step 3. Query, key, radial-bias and envelope cotangents ===
    n_edge = alpha.shape[0]
    inv = float(head_dim) ** -0.5
    q_heads = q.reshape(n_node, n_focus, n_head, head_dim)
    k_heads = k.reshape(n_node, n_focus, n_head, head_dim)
    gl = g_logit.unsqueeze(-1) * inv  # (E, F, H, 1)
    g_q = q.new_zeros(n_node, n_focus, n_head, head_dim)
    g_q.index_add_(0, dst, gl * k_heads.index_select(0, src))
    g_k = q.new_zeros(n_node, n_focus, n_head, head_dim)
    g_k.index_add_(0, src, gl * q_heads.index_select(0, dst))
    g_rad0 = torch.einsum(
        "efh,fih->efi", g_logit, logit_w.reshape(n_focus, ctx.focus_dim, n_head)
    ).reshape(n_edge, n_focus * ctx.focus_dim)
    env_flat = env.reshape(n_edge)
    positive = env_flat > 0
    safe_env = torch.where(positive, env_flat, torch.ones_like(env_flat))
    g_env = torch.where(
        positive,
        g_logit.sum((1, 2)) * 2.0 / safe_env,
        torch.zeros_like(env_flat),
    ).reshape(env.shape)

    return (
        g_x,
        g_x_dst if x_dst is not None else None,
        None,
        None,
        None,
        None,
        None,
        None,  # endpoints and CSR views
        g_runs,
        g_kc,
        None,
        None,
        None,
        None,  # channel basis and packed weights
        g_q.reshape(q.shape),
        g_k.reshape(k.shape),
        None,
        None,  # radial projection and null logit
        g_env,
        g_rad0,
        g_fscale,
        g_head_gate,
        None,
        None,
        None,
        None,  # degree scale and static layout
    )


bind_operator(
    "dpa4_so2_conv",
    _forward_fake,
    backward=_backward,
    setup_context=_setup_context,
)
bind_operator("dpa4_so2_conv_backward", _backward_fake)


def pack_conv_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack forward and transpose matrices for four-wide CUDA reduction loads.

    The input has shape (layers, focus, input, output). Each plane stores
    four consecutive reduction coefficients for one output column.
    """

    def plane(matrix: torch.Tensor) -> torch.Tensor:
        return matrix.unflatten(-2, (-1, 4)).transpose(-2, -1).flatten(2, 3)

    return torch.stack((plane(weight), plane(weight.mT)))


class SO2ConvCuda:
    """Per-convolution entry driving the fused CUDA value path.

    The kernel combines ``_local_message``, flash aggregation and the output
    head gate. It consumes node features and returns a gated destination
    aggregate with shape (N, D, C_wide).
    """

    def __init__(self, conv: Any) -> None:
        self._conv = conv
        mixer = conv.radial_degree_mixer
        self._rank = 0 if mixer is None else int(mixer.rank)
        self.requires_dense_rotation = bool(conv.focus_compete and conv.n_focus > 1)
        self.runs = wigner_runs.WignerRuns(conv.lmax)

    def radial_features(self, radial_feat: torch.Tensor) -> torch.Tensor:
        """Project the per-edge radial features, as the reference path does.

        Precomposed coefficients with shape (E, n_kc + C_wide) come from a
        block without the hidden projection and pass through unchanged.
        """
        conv = self._conv
        if conv.radial_hidden_proj is not None:
            return conv.radial_hidden_proj(radial_feat)
        return radial_feat

    def prepare_inference_weights(self) -> None:
        """Store both immutable reduction-vector layouts before CPU tracing."""
        for name, weight in zip(
            ("_cuda_w0", "_cuda_w1", "_cuda_gw"), self._pack_weights(), strict=True
        ):
            self._conv._register_inference_buffer(name, weight)

    def _pack_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stack the SO(2) block weights and gate projections per layer.

        Each of the three tensors holds the forward and transpose planes
        consumed by the same convolution and its coordinate adjoint.
        """
        conv = self._conv
        if hasattr(conv, "_cuda_w0"):
            return conv._cuda_w0, conv._cuda_w1, conv._cuda_gw
        w0, w1, gw = mixing_weights(conv, differentiable=False)
        return pack_conv_weight(w0), pack_conv_weight(w1), pack_conv_weight(gw)

    def _focus_scale(
        self,
        x: torch.Tensor,
        x_dst: torch.Tensor | None,
        edge_cache: Any,
        rad_l0: torch.Tensor,
        kc: torch.Tensor,
        cb: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-focus competition weights with shape (E, F).

        The competition reads the ``l = 0`` scalar row of the mixed local
        feature, which the fused operator computes internally. Reconstructing
        just that row costs one ``m = 0`` rotation, which is cheap next to the
        stack but not free; a dedicated kernel would avoid the gathered node
        feature it materializes. A two-source message adds the destination
        rows ``x_dst[dst]`` to the gathered source rows.
        """
        conv = self._conv
        lmax, cf = conv.lmax, conv.so2_focus_dim
        n_deg = lmax + 1
        rows = [l * l + l for l in range(n_deg)]
        # The cache holds the Wigner blocks of the largest degree of the
        # descriptor; the rows up to this block's degree vanish beyond its
        # (lmax + 1)^2 columns, which match the node features it reads.
        d_m0 = edge_cache.D_full[:, rows, : n_deg * n_deg]  # (E, lmax+1, D)
        x_edge = x.index_select(0, edge_cache.src)  # (E, D, C_wide)
        if x_dst is not None:
            x_edge = x_edge + x_dst.index_select(0, edge_cache.dst)
        x_local = torch.bmm(d_m0, x_edge)  # (E, L+1, C_wide)
        if self._rank == 0:
            scalar = x_local[:, 0, :] * rad_l0  # (E, C_wide)
        else:
            slots = [i * n_deg for i in range(n_deg)]
            kernel_slots = n_deg * n_deg + lmax * lmax
            sel = kc.reshape(kc.shape[0], kernel_slots, self._rank)[
                :, slots, :
            ]  # (E, L+1, rank)
            keff = torch.einsum("eir,rc->eic", sel, cb)  # (E, L+1, C_wide)
            scalar = (keff * x_local).sum(1)  # (E, C_wide)
        gate_src = scalar.reshape(scalar.shape[0], conv.n_focus, cf)  # (E, F, Cf)
        return conv._focus_alpha(gate_src).to(dtype=x.dtype)

    def __call__(
        self,
        x: torch.Tensor,
        edge_cache: Any,
        rad_feat: torch.Tensor,
        q_node: torch.Tensor,
        k_node: torch.Tensor,
        head_gate: torch.Tensor,
    ) -> torch.Tensor:
        """
        Evaluate the fused convolution.

        Parameters
        ----------
        x : torch.Tensor
            Node features with shape (N, D, C_wide) after pre-focus mixing.
        edge_cache : Any
            Precomputed edge cache, providing ``src``, ``dst``, ``edge_quat``,
            ``edge_env``, the CSR cache and, for a two-source block, the
            destination operand ``destination_message`` with shape
            (N, D, C_wide).
        rad_feat : torch.Tensor
            Projected radial features with shape (E, lmax+1, C_wide), or the
            precomposed coefficients with shape (E, n_kc + C_wide).
        q_node : torch.Tensor
            Attention queries with shape (N, F, Cf).
        k_node : torch.Tensor
            Attention keys with shape (N, F, Cf).
        head_gate : torch.Tensor
            Output-side head gate with shape (N, F, H).

        Returns
        -------
        torch.Tensor
            Gated destination aggregate with shape (N, D, C_wide).
        """
        conv = self._conv
        n_node = x.shape[0]
        x_dst = destination_operand(conv, edge_cache)
        rad_feat, kc, cb, _ = degree_kernel(conv, rad_feat)
        kc = kc.flatten(1)
        rad_l0 = rad_feat[:, 0, :]
        if self.requires_dense_rotation:
            fscale = self._focus_scale(x, x_dst, edge_cache, rad_l0, kc, cb)
        else:
            fscale = x.new_empty(0)
        w0, w1, gw = self._pack_weights()
        # The destination view drives the reduction. The source view is
        # saved for the coordinate backward.
        csr = cached_edge_csr(edge_cache, "dst", n_node) + cached_edge_csr(
            edge_cache, "src", n_node
        )
        runs = self.runs.edge_runs(edge_cache)
        # The null mass enters the kernel in log space, matching the reference
        # softmax that seeds every segment maximum with it.
        null_logit = torch.log(
            torch.nn.functional.softplus(conv.adamw_attn_z_bias_raw) + float(conv.eps)
        ).reshape(conv.n_focus, conv.n_atten_head)
        logit_w = conv.adamw_attn_logit_w.permute(1, 0, 2).contiguous()  # (F, Cf, H)
        c_wide = conv.n_focus * conv.so2_focus_dim
        out, _, _, _ = torch.ops.deepmd.dpa4_so2_conv(
            x.contiguous(),
            x_dst.contiguous() if x_dst is not None else None,
            edge_cache.src,
            edge_cache.dst,
            *csr,
            runs,
            kc.contiguous(),
            cb.contiguous(),
            w0,
            w1,
            gw,
            q_node.reshape(n_node, c_wide).contiguous(),
            k_node.reshape(n_node, c_wide).contiguous(),
            logit_w,
            null_logit,
            edge_cache.edge_env.reshape(runs.shape[0]).contiguous(),
            rad_l0.contiguous(),
            fscale,
            head_gate.contiguous(),
            conv.rotate_inv_rescale_full,
            conv.lmax,
            conv.so2_focus_dim,
            self._rank,
        )
        return out


def _is_supported(conv: Any) -> bool:
    """Return whether ``conv`` matches the fused CUDA configuration."""
    mixer = conv.radial_degree_mixer
    return (
        conv.mmax == 1
        and conv.n_atten_head == 1
        # Mixed precision changes the interaction-block operands even
        # when parameters and geometric inputs are stored in float32.
        and not use_amp_infer()
        # The fused softmax shares the attention layout with the value stream.
        and conv.attn_n_focus == conv.n_focus
        and conv.attn_focus_dim == conv.so2_focus_dim
        # ``node_wise_grid_product`` couples into the local frame inside the
        # fused span; the message-node and node-Cartesian products act on the
        # aggregate afterwards and are therefore unconstrained here.
        and conv.node_wise_grid_product is None
        and conv.attn_focus_mix is None
        and not conv.edge_cartesian
        and mixing_stack_supported(conv)
        and conv.so2_linears[0].weight_m0.dtype is torch.float32
        and (mixer is None or uniform_mixer(mixer))
    )


# On an RTX PRO 6000 Blackwell the end-to-end crossover against the Triton
# composition lies between 27.6 and 112.6 kFMA per edge per layer. Scale this
# arithmetic budget by the target's FP32 throughput per byte of DRAM bandwidth.
_MAX_PROFITABLE_LAYER_FMA = 65536
_RIDGE_REF = 73.2


def _device_ridge_scale() -> float:
    """Read the deployment device's cached FP32 throughput per byte."""
    target = backend_device()
    if not is_nvidia(target) or not torch.cuda.is_available():
        return 0.0
    with torch.cuda.device(target):
        return float(torch.ops.deepmd.dpa4_fp32_ridge()) / _RIDGE_REF


def _profitable(conv: Any) -> bool:
    """Whether the fused convolution is expected to beat the path it replaces.

    One mixing layer costs ``M0^2 + M1^2 + Cf * GATE`` multiply-adds per edge
    and focus stream, with ``M0 = (lmax + 1) Cf``, ``M1 = 2 lmax Cf`` and
    ``GATE = lmax * Cf``; every focus stream repeats it. A reflection-preserving
    (parity) map shares one ``W_u`` block between the two signs of an order, so
    the operator multiplies both signs, each of width ``M1 / 2``, by that block:
    ``M1^2 / 2`` multiply-adds. The budget applies to the sum over focus
    streams and scales with the device's FP32 throughput per byte.
    """
    cf = conv.so2_focus_dim
    m0 = (conv.lmax + 1) * cf
    m1 = 2 * conv.lmax * cf
    order_fma = m1 * m1 // 2 if conv.parity else m1 * m1
    per_layer = m0 * m0 + order_fma + cf * conv.lmax * cf
    ridge_scale = _device_ridge_scale()
    budget = _MAX_PROFITABLE_LAYER_FMA * ridge_scale
    if (
        getattr(conv, "_triton_value_path", None) is not None
        and conv.parity
        and len(conv.so2_linears) == 2
        and ridge_scale < 0.2
    ):
        # On low-ridge GPUs (low FP32 SIMT throughput per byte of DRAM
        # bandwidth), the tuned two-layer parity Triton stack is faster than
        # the SIMT CUDA kernel at L=1, Cf=32, one focus for both single- and
        # two-source blocks.
        budget = min(budget, 7 * 32**2 - 1)
    return per_layer * conv.n_focus <= budget


def make_cuda_so2_conv(conv: Any) -> SO2ConvCuda | None:
    """
    Build the fused CUDA value-path entry for a convolution block.

    Select the fused convolution when the block is supported and the estimated
    arithmetic cost fits the device budget. Otherwise the caller keeps the
    configured fallback.

    Parameters
    ----------
    conv : Any
        The ``SO2Convolution`` block to accelerate.

    Returns
    -------
    SO2ConvCuda or None
        The entry callable when the operator is loaded, ``conv`` matches the
        supported configuration and the substitution is expected to pay;
        otherwise ``None``, and the caller keeps the Triton or reference path.
    """
    if not (
        op_available()
        and wigner_runs.op_available()
        and _is_supported(conv)
        and _profitable(conv)
    ):
        return None
    mixer = conv.radial_degree_mixer
    with torch.cuda.device(backend_device()):
        if not torch.ops.deepmd.dpa4_so2_conv_supported(
            conv.lmax,
            conv.so2_focus_dim,
            conv.n_focus,
            0 if mixer is None else int(mixer.rank),
            conv.parity,
        ):
            return None
    return SO2ConvCuda(conv)
