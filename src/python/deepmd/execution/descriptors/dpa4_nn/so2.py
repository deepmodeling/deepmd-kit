# SPDX-License-Identifier: LGPL-3.0-or-later
"""SO(2) runtime bindings for accelerated inference kernels.

The accelerated implementations cover three operations:

- the block-diagonal GEMM of :class:`SO2Linear`,
- the two rotation hot paths of :class:`SO2Convolution`, and
- the low-rank branch of :class:`DynamicRadialDegreeMixer`.

Triton, CuTe, and cuTile are mutually exclusive complete SO(2) paths. The
hand-written CUDA operators form an independent cumulative layer and take
precedence where their factories bind. Every gate is resolved at construction
so export records a static dispatch choice; training and unsupported layouts
retain the dpmodel reference path.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4_nn import (
    cartesian,
)
from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    DynamicRadialDegreeMixer as DynamicRadialDegreeMixerDP,
)
from deepmd.dpmodel.descriptor.dpa4_nn.so2 import SO2Convolution as SO2ConvolutionDP
from deepmd.dpmodel.descriptor.dpa4_nn.so2 import SO2Linear as SO2LinearDP
from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
    destination_operand,
)
from deepmd.execution.bindings.module import (
    Module,
)
from deepmd.execution.kernels.dispatch import (
    cuda_infer_level,
    cuda_train_enabled,
    triton_infer_level,
    triton_train_level,
    use_cute_infer,
    use_cutile_infer,
)
from deepmd.execution.kernels.dpa4.so2 import (
    uniform_mixer,
)
from deepmd.execution.runtime.precision import (
    supports_block_kernels,
)

from .activation import (
    GatedActivation,
)
from .attn_res import (
    DepthAttnRes,
)
from .edge_cache import (
    cached_edge_csr,
)
from .grid_net import (
    S2GridNet,
    SO3GridNet,
)
from .norm import (
    ReducedEquivariantRMSNorm,
    ScalarRMSNorm,
)
from .so3 import (
    ChannelLinear,
    FocusLinear,
    SO3Linear,
)


def _active_triton_level(module: Any) -> int:
    """Return the Triton dispatch level governing the module's current mode.

    The levels are read at construction to decide which kernels to bind, but
    consulted here at call time: inference and training are separate gates,
    and a module built with both bound must follow whichever one matches the
    mode it is being called in.

    Parameters
    ----------
    module : Any
        Module carrying ``triton_infer_level`` and ``triton_train_level``.

    Returns
    -------
    int
        The training level in training mode, the inference level otherwise.
    """
    if not supports_block_kernels(module.training):
        return 0
    return module.triton_train_level if module.training else module.triton_infer_level


if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )


class SO2Linear(Module, SO2LinearDP):
    """SO(2)-equivariant linear with an opt-in fused block-diagonal Triton GEMM."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Export override for the block-diagonal vs dense matmul branch below.
        # ``None`` keeps the runtime ``x_flat.is_cuda`` dispatch; the freeze sets
        # it so the AOTI graph follows the *target* device, not the CPU trace.
        self._force_block_diag_matmul: bool | None = None

        # Fast path (``DP_TRITON_INFER >= 1`` or ``DP_TRITON_TRAIN >= 1``):
        # the per-|m|-block batched bmm + cat of ``_block_diagonal_matmul`` is
        # replaced by a fused Triton BN=64 block-diagonal GEMM that consumes
        # the strided operands without a contiguity copy. Bound only when
        # Triton is available and every block width aligns to BN=64;
        # otherwise the eager path is kept. The operator carries its own
        # differentiable backward, so it serves force-loss training too. The
        # gates are read once at construction so they are compile-time
        # constants in the traced (``make_fx``) graph.
        self.triton_infer_level = triton_infer_level()
        self.triton_train_level = triton_train_level()
        self._block_diag_gemm = None
        if max(self.triton_infer_level, self.triton_train_level) >= 1:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_block_gemm import (
                SO2_BLOCK_GEMM_TRITON_AVAILABLE,
                block_diag_gemm,
                slices_supported,
            )

            if SO2_BLOCK_GEMM_TRITON_AVAILABLE and slices_supported(
                self._block_diag_slices
            ):
                self._block_diag_gemm = block_diag_gemm

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.bias0 is not None:
            yield self.bias0, "adam"

    def _block_diagonal_matmul(
        self, x_flat: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        # The dense einsum is a CPU-only fallback: its block ``torch.cat`` lowering
        # trips an Inductor AVX2 C++ codegen bug, so only CPU needs it. Every other
        # device uses the block-diagonal contraction, which skips the structural
        # off-|m| zeros. ``make_fx`` resolves this Python branch at trace time, so
        # the freeze pins ``_force_block_diag_matmul`` to the AOTI target device
        # (tracing always runs on CPU regardless of where the artifact will run).
        if self._force_block_diag_matmul is None:
            use_block_diag = not x_flat.is_cpu
        else:
            use_block_diag = self._force_block_diag_matmul
        if not use_block_diag:
            return torch.einsum("fei,ifo->feo", x_flat, weight)
        if self._block_diag_gemm is not None and _active_triton_level(self) >= 1:
            # The fused GEMM consumes the ``(F, D_m*Cin, D_m*Cout)`` presentation
            # directly from the strided weight, so the permute is applied here and
            # the contiguity copy the dpmodel ``bmm`` cat path would need is
            # skipped. The eager fallback permutes ``weight`` internally, so it is
            # passed the stored ``(D_m*Cin, F, D_m*Cout)`` layout untouched.
            weight = weight.permute(1, 0, 2)  # (F, D_m*Cin, D_m*Cout)
            return self._block_diag_gemm(x_flat, weight, self._block_diag_slices)
        return super()._block_diagonal_matmul(x_flat, weight)


class DynamicRadialDegreeMixer(Module, DynamicRadialDegreeMixerDP):
    """Dynamic radial degree mixer with an opt-in fused Triton low-rank branch."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Fast path (``DP_TRITON_INFER >= 1`` or ``DP_TRITON_TRAIN >= 1``): a
        # fused Triton kernel replaces the dense scatter and the tiny batched
        # matmul of the ``degree_channel`` low-rank branch in the ``mmax == 1``
        # layout. The operator carries its own differentiable backward with a
        # ``channel_basis`` gradient, so it serves force-loss training too.
        # The gates are read once at construction so they are compile-time
        # constants in the traced (``make_fx``) graph.
        self.triton_infer_level = triton_infer_level()
        self.triton_train_level = triton_train_level()
        self._radial_mix_block = None
        if (
            max(self.triton_infer_level, self.triton_train_level) >= 1
            and uniform_mixer(self)
            and self.mmax == 1
        ):
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.radial_mix import (
                radial_mix_block,
            )

            self._radial_mix_block = radial_mix_block

    def _mix_rank_compact(
        self, compact: torch.Tensor, x_local: torch.Tensor
    ) -> torch.Tensor:
        if self._radial_mix_block is not None and _active_triton_level(self) >= 1:
            return self._radial_mix_block(
                compact, x_local, self.channel_basis, self.lmax
            )
        return super()._mix_rank_compact(compact, x_local)


def _packed_wigner_supported(conv: SO2Convolution) -> bool:
    """Whether the inference value and attention streams read packed runs.

    Both the value path (``so2_rotate_mix``) and the flash aggregation perform
    the rotation themselves and read only the structural non-zeros of a degree
    block, so a packed run carries everything they need and the dense
    ``(E, D, D)`` pair -- about eleven times wider at ``lmax = 3`` -- is never
    built. The rule needs both bindings, because the rotate-back of a block
    without the flash aggregation falls back to the dense rotation kernel, and
    it needs the packed-run operator.

    Parameters
    ----------
    conv : SO2Convolution
        The convolution block to test.

    Returns
    -------
    bool
        ``True`` when this block's inference consumers serve the packed layout.
    """
    if (
        conv.mmax != 1
        or conv.triton_infer_level < 2
        or conv._triton_value_path is None
        or conv._flash_atten_fn is None
    ):
        return False
    from deepmd.execution.kernels.dpa4.gpu.nv.cuda.so2_conv import (
        runs_op_available,
    )

    return runs_op_available() and torch.cuda.is_available()


class EdgeCartesianTensorProduct(Module, cartesian.EdgeCartesianTensorProduct):
    """Refine edge features with the projected tensor product."""

    _linear_cls = SO3Linear
    _activation_cls = GatedActivation


class NodeCartesianTensorProduct(Module, cartesian.NodeCartesianTensorProduct):
    """Refine aggregated messages with the destination tensor."""

    _linear_cls = SO3Linear
    _activation_cls = GatedActivation


class SO2Convolution(Module, SO2ConvolutionDP):
    """SO(2) convolution with opt-in accelerated inference kernels."""

    _kernel_policy = staticmethod(supports_block_kernels)

    _so2_linear_cls = SO2Linear
    _degree_mixer_cls = DynamicRadialDegreeMixer
    _channel_linear_cls = ChannelLinear
    _focus_linear_cls = FocusLinear
    _so3_linear_cls = SO3Linear
    _scalar_norm_cls = ScalarRMSNorm
    _reduced_norm_cls = ReducedEquivariantRMSNorm
    _gated_activation_cls = GatedActivation
    _s2_grid_cls = S2GridNet
    _so3_grid_cls = SO3GridNet
    _depth_attn_cls = DepthAttnRes
    _edge_cartesian_cls = EdgeCartesianTensorProduct
    _node_cartesian_cls = NodeCartesianTensorProduct

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._packed_weight_names: set[str] = set()
        # The inference gates are read once at construction so they become
        # compile-time constants in the traced (``make_fx``) graph. Triton,
        # CuTe and cuTile claim the same SO(2) value path and are mutually
        # exclusive; the hand-written CUDA operators form an independent,
        # cumulative layer and take precedence where their factories bind.
        self.triton_infer_level = triton_infer_level()
        self.triton_train_level = triton_train_level()
        self.use_triton_infer = self.triton_infer_level >= 1
        self.use_cute_infer = use_cute_infer()
        self.use_cutile_infer = use_cutile_infer()
        if sum((self.use_triton_infer, self.use_cute_infer, self.use_cutile_infer)) > 1:
            raise ValueError(
                "DP_TRITON_INFER, DP_CUTE_INFER and DP_CUTILE_INFER are mutually "
                "exclusive: each selects a complete accelerated inference path. "
                "Enable exactly one of them."
            )
        self._cute_value_path = None
        self._triton_value_path = None
        self._cutile_value_path = None
        self._cached_edge_csr_fn = cached_edge_csr

        # === Triton rotation kernels: block for mmax == 1, dense otherwise ===
        # The rotation operators carry differentiable backwards (the force
        # loss traverses them twice), so the training gate binds them as well;
        # ``_active_triton_level`` then selects the path per mode.
        self._rotate_to_local_fn = None
        self._rotate_back_fn = None
        if max(self.triton_infer_level, self.triton_train_level) >= 1:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_rotation import (
                rotate_back_block_so2,
                rotate_back_dense,
                rotate_to_local_block,
                rotate_to_local_dense,
            )

            if self.mmax == 1:
                self._rotate_to_local_fn = lambda x, src, wigner: rotate_to_local_block(
                    x, src, wigner, self.lmax
                )
                # The block kernel reads the (E, F, D_m, Cf) focus layout directly,
                # so the rotate-back path passes ``x_local`` before the global
                # reshape and the transpose-back copy is skipped.
                self._rotate_back_fn = lambda x_local, wigner: rotate_back_block_so2(
                    x_local, wigner, self.lmax
                )
            else:
                self._rotate_to_local_fn = lambda x, src, wigner: rotate_to_local_dense(
                    x, src, wigner, self.coeff_index_m, self.ebed_dim_full
                )
                self._rotate_back_fn = lambda x_local, wigner: rotate_back_dense(
                    x_local, wigner, self.coeff_index_m, self.ebed_dim_full
                )

        # === Step 12. Optional fused flash-attention aggregation kernel ===
        # Folds the entire ``n_atten_head > 0`` value aggregation -- block-diagonal
        # rotate-back, inverse-rotation rescale, envelope-gated softmax weighting,
        # and the destination scatter -- into a single destination-segmented
        # kernel, removing the transient ``x_message`` and weighted-value edge
        # tensors and the ``index_add`` round trip; the op itself dispatches to an
        # eager reference off the CUDA fp32 path. The output-side head gate stays
        # a cheap node-level elementwise applied after the kernel.
        #
        # A training kernel needs a second derivative. Bind the two modes
        # independently so cuTile inference can coexist with Triton training.
        if self._flash_atten_layout_ok and self.use_cutile_infer:
            from deepmd.execution.kernels.dpa4.gpu.nv.cutile.flash_atten import (
                flash_atten_aggregate,
            )

            self._flash_atten_fn = flash_atten_aggregate
        if self._flash_atten_layout_ok and (
            self.use_triton_infer or self.triton_train_level >= 1
        ):
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.flash_atten import (
                flash_atten_aggregate,
            )

            if self.use_triton_infer:
                self._flash_atten_fn = flash_atten_aggregate
            if self.triton_train_level >= 1:
                self._flash_atten_train_fn = flash_atten_aggregate

        # === Step 13. Optional fused Triton SO(2) value-path operators ===
        # Fuses rotate-to-local, the radial degree mixing, the gated mixing
        # stack, and the focus competition of ``so2_message`` into the
        # ``sezm_triton::so2_rotate_mix`` / ``so2_mixing_stack`` operators.
        # The factory validates the block layout (``mmax == 1``, gated stack
        # with an identity final layer, supported focus widths) and returns
        # ``None`` otherwise, leaving the reference path in charge. The value
        # path resolves its launch configurations from the swept tables, so
        # it engages at ``DP_TRITON_INFER >= 2``; at level 3 the factory
        # additionally routes the mixing stack through the fp16x3 tensor-core
        # operator on shapes whose configuration passed the fp64 validation
        # sweep.
        if self.triton_infer_level >= 2:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_value_path import (
                make_triton_value_path,
            )

            self._triton_value_path = make_triton_value_path(self)

        # === Step 13b. Optional fused CUDA SO(2) convolution ===
        # One hand-written CUDA operator spans the complete per-edge path:
        # rotate-to-local, the radial degree mixing, the gated mixing stack, the
        # inverse rotation, the attention weighting and the destination
        # reduction. It therefore supersedes both the fused value path and the
        # flash aggregation, and takes precedence over them when the block
        # matches its supported configuration. The factory returns ``None``
        # otherwise, leaving whichever narrower path is bound in charge.
        #
        # The operator forms the attention logits inside its own kernel.
        self._cuda_conv_fn = None
        if cuda_infer_level() >= 2 and self._flash_atten_layout_ok:
            from deepmd.execution.kernels.dpa4.gpu.nv.cuda import (
                make_cuda_so2_conv,
            )

            self._cuda_conv_fn = make_cuda_so2_conv(self)

        # === Step 14. Optional fused CuTe SO(2) value-path operator ===
        # Experimental alternative backend; mutually exclusive with the Triton
        # flag (enforced above). The factory validates the block layout and
        # returns ``None`` otherwise, leaving the dense reference path in charge.
        if self.use_cute_infer:
            from deepmd.execution.kernels.dpa4.gpu.nv.cute import (
                make_cute_value_path,
            )

            self._cute_value_path = make_cute_value_path(self)

        # === Step 15. Optional fused cuTile SO(2) value-path operators ===
        # Complete cuTile inference path, mutually exclusive with the two gates
        # above. The factory validates the block layout and returns ``None``
        # otherwise, leaving the dense reference path in charge.
        if self.use_cutile_infer:
            from deepmd.execution.kernels.dpa4.gpu.nv.cutile.so2_value_path import (
                make_cutile_value_path,
            )

            self._cutile_value_path = make_cutile_value_path(self)

        # === Step 16. Optional fused rotate-mix operator ===
        # One edge-parallel kernel gathers the source features, applies the
        # block-diagonal Wigner rotation and the radial degree mixing, and
        # writes the focus-major mixing input directly; the degree-expanded
        # local intermediate and its relayout never reach the traced graph.
        # The operator carries a differentiable backward and a hand-derived
        # second order, so it serves force-loss training.
        #
        # The operator is quadrilinear, so a force loss re-enters its forward
        # and backward several times for the second order. That fixed cost is
        # repaid only where the materialization it removes is large: the wide
        # hidden widths. Below the bound the separate rotation and radial-mix
        # kernels win end to end, so the binding follows the measured
        # crossover (see :func:`_rotate_mix_supported`).
        self._triton_rotate_mix = None
        if (
            max(self.triton_infer_level, self.triton_train_level) >= 1
            and self.hidden_channels >= 128
        ):
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_value_path import (
                make_triton_rotate_mix,
            )

            self._triton_rotate_mix = make_triton_rotate_mix(self)

        # === Step 17. Optional fused CUDA SO(2) value path (training) ===
        # One CUDA operator spans the training value stream up to the attention
        # aggregation: rotate-to-local, radial degree mixing, the cross-focus
        # competition weight, the whole gated mixing stack and the final
        # identity layer. Narrow layouts stay in a resident tile kernel; wide
        # layouts compose the rotation kernels and strided cuBLASLt contractions
        # behind the same differentiable boundary. The attention span stays on
        # the Triton operator composition inside the traced graph. Bound under
        # ``DP_CUDA_TRAIN=1``; ``so2_message`` dispatches to it in training mode.
        if cuda_train_enabled():
            from deepmd.execution.kernels.dpa4.gpu.nv.cuda.so2_conv_train import (
                make_cuda_so2_value,
            )

            self._cuda_value_train = make_cuda_so2_value(self)

        # === Step 18. Optional fused destination-segmented attention softmax ===
        # One CSR-segmented operator per direction replaces the
        # scatter/gather softmax chain of the attention weights, sharing the
        # destination-sorted view with the flash aggregation; its backward and
        # hand-derived second order keep the force-loss trace from expanding
        # the chain into materialized surfaces and serialized scatters. fp64
        # compute keeps the reference path.
        self._segment_softmax_fn = None
        if (
            max(self.triton_infer_level, self.triton_train_level) >= 1
            and self.compute_precision == "float32"
            and self.attn_n_focus * self.n_atten_head <= 16
        ):
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.segment_softmax import (
                SEGMENT_SOFTMAX_TRITON_AVAILABLE,
                segment_softmax,
            )

            if SEGMENT_SOFTMAX_TRITON_AVAILABLE:
                self._segment_softmax_fn = segment_softmax

        # === Step 19. Packed Wigner runs of the inference value stream ===
        # The fused CUDA convolution and the packed Triton consumers each carry
        # the whole rotation in ``3 D - 2`` numbers per edge, so a block whose
        # inference path stays inside them lets the descriptor skip the dense
        # ``(E, D, D)`` pair. A block that needs dense entries -- a competing
        # focus scale, a dense rotation, a zonal gather over arbitrary Wigner
        # rows -- binds no provider and keeps the dense pair for the whole
        # descriptor.
        self._inference_runs = None
        if self._cuda_conv_fn is not None:
            if not self._cuda_conv_fn._compete:
                self._inference_runs = self._cuda_conv_fn
        elif _packed_wigner_supported(self):
            from deepmd.execution.kernels.dpa4.gpu.nv.cuda.so2_conv import (
                WignerRuns,
            )

            self._inference_runs = WignerRuns(self.lmax)

    def _register_inference_buffer(self, name: str, weight: torch.Tensor) -> None:
        """Keep prepared layouts separate from fixed geometric tables."""
        self.register_buffer(name, weight, persistent=False)
        self._packed_weight_names.add(name)

    def _clear_inference_weights(self) -> None:
        """Drop packed matrices and reselect the mixing kernel for the target."""
        super()._clear_inference_weights()
        for name in self._packed_weight_names:
            delattr(self, name)
        self._packed_weight_names.clear()
        if self._triton_value_path is not None:
            self._triton_value_path._bind_stack()

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.n_atten_head > 0:
            yield self.adamw_attn_logit_w, "adamw"
            yield self.adamw_attn_z_bias_raw, "adam"
            yield self.adamw_attn_gate_w, "adamw"
        if self.adamw_focus_compete_w is not None:
            yield self.adamw_focus_compete_w, "adamw"
        if self.focus_compete_bias is not None:
            yield self.focus_compete_bias, "adam"
        if not self.edge_cartesian and self.adam_so2_layer_scales is not None:
            for scale in self.adam_so2_layer_scales:
                yield scale, "adam"

    def _flash_rotation_operand(self, edge_cache: EdgeCache) -> torch.Tensor:
        """Return the Wigner rotation operand consumed by the flash attention kernel."""
        if edge_cache.Dt_full is not None:
            return edge_cache.Dt_full
        from deepmd.execution.kernels.dpa4.so2 import (
            value_wigner_operand,
        )

        return value_wigner_operand(self, edge_cache)

    def _rotate_mix(
        self,
        x: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._triton_rotate_mix is not None and _active_triton_level(self) >= 1:
            # The operator's backward reduces through the source CSR view,
            # built once per step and kept on the edge cache.
            cached_edge_csr(edge_cache, "src", x.shape[0])
            u0, rad_feat = self._triton_rotate_mix(x, edge_cache, radial_feat)
            x_local = u0.view(
                self.n_focus,
                edge_cache.src.shape[0],
                self.reduced_dim,
                self.so2_focus_dim,
            )  # (F, E, D_m, Cf)
            return x_local, rad_feat
        return super()._rotate_mix(x, edge_cache, radial_feat)

    def _attention_softmax(
        self,
        attn_logits: torch.Tensor,
        edge_cache: EdgeCache,
        n_nodes: int,
    ) -> torch.Tensor:
        active_level = _active_triton_level(self)
        if (
            self._segment_softmax_fn is not None
            and attn_logits.is_cuda
            and active_level >= 1
        ):
            # The fused operator runs the whole normalization as one
            # CSR-segmented kernel per direction (forward, backward, second
            # order), sharing the destination-sorted view with the flash
            # aggregation; the scatter/gather chain and its expansion under
            # the force loss never reach the traced graph.
            n_edge = attn_logits.shape[0]
            order, row_ptr = cached_edge_csr(edge_cache, "dst", n_nodes)
            null_logit = torch.log(
                torch.nn.functional.softplus(
                    self.adamw_attn_z_bias_raw.to(dtype=torch.float32)
                )
                + float(self.eps)
            ).reshape(-1)  # (F * H,)
            n_channel = self.attn_n_focus * self.n_atten_head
            alpha = self._segment_softmax_fn(
                attn_logits.reshape(n_edge, n_channel).to(dtype=torch.float32),
                edge_cache.edge_env.reshape(n_edge).to(dtype=torch.float32),
                null_logit,
                order,
                row_ptr,
                edge_cache.dst,
            )
            return alpha.to(dtype=attn_logits.dtype).reshape(
                n_edge, self.attn_n_focus, self.n_atten_head
            )
        return super()._attention_softmax(attn_logits, edge_cache, n_nodes)

    def _rotation_active(self) -> bool:
        """Whether the bound rotation kernels serve the current mode."""
        return self._rotate_to_local_fn is not None and _active_triton_level(self) >= 1

    def _rotate_to_local(
        self, x: torch.Tensor, edge_cache: EdgeCache
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self._rotation_active():
            # ``self._rotate_to_local_fn`` was bound in ``__init__`` (the block
            # kernel for the m-major ``mmax == 1`` layout, dense otherwise).
            D_full = edge_cache.D_full
            x_local = self._rotate_to_local_fn(x, edge_cache.src, D_full)
            destination = destination_operand(self, edge_cache)
            if destination is not None:
                # The rotation is linear in the gathered row, so the
                # destination term of the two-source message rotates in its
                # own launch and adds to the rotated source rows.
                x_local = x_local + self._rotate_to_local_fn(
                    destination, edge_cache.dst, D_full
                )
            x_dst_local: torch.Tensor | None = None
            if self.node_wise_grid_product is not None:
                x_dst_local = self._rotate_to_local_fn(x, edge_cache.dst, D_full)
            return x_local, x_dst_local
        return super()._rotate_to_local(x, edge_cache)

    def _rotate_back(
        self, x_local: torch.Tensor, edge_cache: EdgeCache, n_edge: int
    ) -> torch.Tensor:
        if self._rotation_active():
            Dt_full = edge_cache.Dt_full
            if self.mmax == 1:
                # The block kernel consumes the (E, F, D_m, Cf) focus layout in
                # place, folding the inverse transpose into its channel addressing.
                return self._rotate_back_fn(x_local, Dt_full)
            # Restore reduced global layout (E, D_m, C_wide) for the dense kernel.
            x_std = (
                x_local.transpose(1, 2)
                .contiguous()
                .reshape(n_edge, self.reduced_dim, self.hidden_channels)
            )
            return self._rotate_back_fn(x_std, Dt_full)
        return super()._rotate_back(x_local, edge_cache, n_edge)
