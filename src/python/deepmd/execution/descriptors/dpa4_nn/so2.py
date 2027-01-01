# SPDX-License-Identifier: LGPL-3.0-or-later
"""SO(2) runtime bindings for training and inference.

The accelerated implementations cover three operations:

- the block-diagonal GEMM of :class:`SO2Linear`,
- the two rotation hot paths of :class:`SO2Convolution`, and
- the low-rank branch of :class:`DynamicRadialDegreeMixer`.

Triton, CuTe, and cuTile are mutually exclusive complete SO(2) paths. The
hand-written CUDA operators form an independent cumulative layer and take
precedence where their factories bind. Training and inference select kernels
independently. Unsupported layouts use the array implementation.
"""

from __future__ import (
    annotations,
)

from functools import (
    partial,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import array_api_compat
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
from deepmd.dpmodel.precision import (
    get_xp_precision,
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
from deepmd.execution.kernels.dpa4.topology import (
    cached_edge_csr,
)
from deepmd.execution.layers.module import (
    Module,
)
from deepmd.execution.runtime.device import (
    is_nvidia,
)
from deepmd.execution.runtime.precision import (
    active_triton_level,
    supports_block_kernels,
)

from .activation import (
    GatedActivation,
)
from .attn_res import (
    DepthAttnRes,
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

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )


def _target_device(
    value: torch.Tensor, export_device: torch.device | None
) -> torch.device:
    """Return the deployment target during export or the live operand device."""
    return value.device if export_device is None else export_device


def _triton_stage_active(module: Any, value: torch.Tensor) -> bool:
    """Return whether a mode-shared Triton stage serves this operand and mode."""
    return (
        is_nvidia(_target_device(value, module._export_device))
        and active_triton_level(module) >= 1
    )


class SO2Linear(Module, SO2LinearDP):
    """SO(2)-equivariant linear with an opt-in fused block-diagonal Triton GEMM."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._export_device: torch.device | None = None

        # The block GEMM reads strided operands directly when each
        # coefficient block is aligned to its output tile.
        self.triton_infer_level = triton_infer_level()
        self.triton_train_level = triton_train_level()
        self._block_diag_gemm = None
        if max(self.triton_infer_level, self.triton_train_level) >= 1:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
                TRITON_AVAILABLE,
            )
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_block_gemm import (
                block_diag_gemm,
                slices_supported,
            )

            if TRITON_AVAILABLE and slices_supported(self._block_diag_slices):
                self._block_diag_gemm = block_diag_gemm

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.bias0 is not None:
            yield self.bias0, "adam"

    def set_export_device(self, device: torch.device) -> None:
        """Select the deployment device when tracing with CPU tensors."""
        self._export_device = device

    def _block_diagonal_matmul(self, x_flat: torch.Tensor) -> torch.Tensor:
        # Dense CPU contraction avoids the AVX2 Inductor lowering of
        # concatenated blocks. An export may trace a non-CPU target on CPU.
        target = _target_device(x_flat, self._export_device)
        if target.type == "cpu":
            xp = array_api_compat.array_namespace(x_flat)
            weight = self._build_so2_weight(xp, x_flat.device)
            return torch.einsum("fei,ifo->feo", x_flat, weight)
        if (
            self._block_diag_gemm is None
            or not is_nvidia(target)
            or active_triton_level(self) < 1
        ):
            return super()._block_diagonal_matmul(x_flat)
        xp = array_api_compat.array_namespace(x_flat)
        blocks = self._weight_blocks(xp, x_flat.device)
        return self._block_diag_gemm(x_flat, [w.transpose(0, 1) for w in blocks])


class DynamicRadialDegreeMixer(Module, DynamicRadialDegreeMixerDP):
    """Dynamic radial degree mixer with an opt-in fused Triton low-rank branch."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The mmax=1 low-rank operator differentiates through the channel
        # basis and supports a second derivative for force-loss training.
        self._export_device: torch.device | None = None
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

    def _order_inputs(
        self, compact: torch.Tensor, x_local: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Split each operand once so backward joins the block gradients directly."""
        counts = [count for _, _, count in self._kernel_blocks]
        rows = x_local.split(counts, dim=1)
        slots = [count * count for count in counts[:1] + counts[1::2]]
        kernels = compact.split(slots, dim=1)
        return [(x, kernels[(i + 1) // 2]) for i, x in enumerate(rows)]

    def set_export_device(self, device: torch.device) -> None:
        """Select the deployment device when tracing with CPU tensors."""
        self._export_device = device

    def _mix_compact(
        self, compact: torch.Tensor, x_local: torch.Tensor
    ) -> torch.Tensor:
        if self._radial_mix_block is not None and _triton_stage_active(self, x_local):
            return self._radial_mix_block(
                compact, x_local, self.channel_basis, self.lmax
            )
        return super()._mix_compact(compact, x_local)


class EdgeCartesianTensorProduct(Module, cartesian.EdgeCartesianTensorProduct):
    """Refine edge features with the projected tensor product."""

    _linear_cls = SO3Linear
    _activation_cls = GatedActivation


class NodeCartesianTensorProduct(Module, cartesian.NodeCartesianTensorProduct):
    """Refine aggregated messages with the destination tensor."""

    _linear_cls = SO3Linear
    _activation_cls = GatedActivation


class SO2Convolution(Module, SO2ConvolutionDP):
    """SO(2) convolution with independent training and inference kernels."""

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
        self._export_device: torch.device | None = None
        self.triton_infer_level = triton_infer_level()
        self.triton_train_level = triton_train_level()
        self.use_triton_infer = self.triton_infer_level >= 1
        self.use_cute_infer = use_cute_infer()
        self.use_cutile_infer = use_cutile_infer()
        if sum((self.use_triton_infer, self.use_cute_infer, self.use_cutile_infer)) > 1:
            raise ValueError(
                "Enable at most one of DP_TRITON_INFER, DP_CUTE_INFER and DP_CUTILE_INFER."
            )

        self._bind_rotations()
        # The complete CUDA convolution compares its cost with the
        # selected value path before taking over the attention reduction.
        self._bind_value_paths()
        self._bind_attention()
        self._bind_wigner_runs()

    def _bind_rotations(self) -> None:
        """Use order-block rotations at mmax=1 and dense rotations otherwise."""
        self._rotate_to_local_fn = None
        self._rotate_back_fn = None
        if max(self.triton_infer_level, self.triton_train_level) >= 1:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_rotation import (
                rotate_back_block_so2,
                rotate_back_dense,
                rotate_to_local_block,
                rotate_to_local_dense,
            )

            # Read the coefficient table from the active module at call
            # time so copied models use their own device-resident buffers.
            if self.mmax == 1:
                self._rotate_to_local_fn = rotate_to_local_block
                self._rotate_back_fn = rotate_back_block_so2
            else:
                self._rotate_to_local_fn = rotate_to_local_dense
                self._rotate_back_fn = rotate_back_dense

    def _bind_attention(self) -> None:
        """Select head aggregation independently for training and inference."""
        flash_layout = (
            self.n_atten_head > 0
            and self.mmax == 1
            and self.needs_local_frame
            and not self.atten_f_mix
            and self.attn_v_proj is None
            and self.attn_o_proj is None
        )
        self._flash_atten_fn = None
        self._flash_atten_train_fn = None
        if flash_layout and self.use_cutile_infer:
            from deepmd.execution.kernels.dpa4.gpu.nv.cutile.flash_atten import (
                flash_atten_aggregate,
                flash_layout_supported,
            )

            if flash_layout_supported(self.so2_focus_dim, self.n_atten_head):
                self._flash_atten_fn = flash_atten_aggregate
        if flash_layout and (self.use_triton_infer or self.triton_train_level >= 1):
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.flash_atten import (
                flash_atten_aggregate,
            )

            if self.use_triton_infer:
                self._flash_atten_fn = flash_atten_aggregate
            if self.triton_train_level >= 1:
                self._flash_atten_train_fn = flash_atten_aggregate

        # A complete CUDA convolution takes precedence over separate value
        # and aggregation operators and forms its own logits.
        self._cuda_conv_fn = None
        if cuda_infer_level() >= 2 and flash_layout:
            from deepmd.execution.kernels.dpa4.gpu.nv.cuda.so2_conv import (
                make_cuda_so2_conv,
            )

            self._cuda_conv_fn = make_cuda_so2_conv(self)

        # Segment softmax and flash aggregation share destination CSR rows.
        self._segment_softmax_fn = None
        if (
            max(self.triton_infer_level, self.triton_train_level) >= 1
            and self.compute_precision == "float32"
        ):
            from deepmd.execution.kernels.dpa4.gpu.nv.triton import (
                TRITON_AVAILABLE,
            )
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.segment_softmax import (
                MAX_CHANNELS,
                segment_softmax,
            )

            channels = self.attn_n_focus * self.n_atten_head
            if TRITON_AVAILABLE and channels <= MAX_CHANNELS:
                self._segment_softmax_fn = segment_softmax

    def _bind_value_paths(self) -> None:
        """Bind the mutually exclusive inference stack and the training value path."""
        self._cute_value_path = None
        self._triton_value_path = None
        self._cutile_value_path = None
        if self.triton_infer_level >= 2:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_value_path import (
                make_triton_value_path,
            )

            self._triton_value_path = make_triton_value_path(self)
        elif self.use_cute_infer:
            from deepmd.execution.kernels.dpa4.gpu.nv.cute import (
                make_cute_value_path,
            )

            self._cute_value_path = make_cute_value_path(self)
        elif self.use_cutile_infer:
            from deepmd.execution.kernels.dpa4.gpu.nv.cutile.so2_value_path import (
                make_cutile_value_path,
            )

            self._cutile_value_path = make_cutile_value_path(self)

        # The rotate-mix operator supports the force-loss second derivative.
        # Its factory checks both the degree layout and the hidden width.
        self._triton_rotate_mix = None
        if max(self.triton_infer_level, self.triton_train_level) >= 1:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.so2_value_path import (
                make_triton_rotate_mix,
            )

            self._triton_rotate_mix = make_triton_rotate_mix(self)

        # Training fuses the value path up to attention aggregation.
        self._cuda_value_train = None
        if cuda_train_enabled():
            from deepmd.execution.kernels.dpa4.gpu.nv.cuda.so2_conv_train import (
                make_cuda_so2_value,
            )

            self._cuda_value_train = make_cuda_so2_value(self)

    def _bind_wigner_runs(self) -> None:
        """Skip dense rotations only when all inference consumers accept packed rows."""
        self._inference_runs = None
        if self._cuda_conv_fn is not None:
            self._inference_runs = self._cuda_conv_fn.runs
        elif self._triton_value_path is not None and self._flash_atten_fn is not None:
            # Without flash aggregation the inverse rotation needs the
            # dense matrix, even if the forward rotation accepts packed rows.
            from deepmd.execution.kernels.dpa4.gpu.nv.cuda.wigner_runs import (
                WignerRuns,
                op_available,
            )

            if op_available() and torch.cuda.is_available():
                self._inference_runs = WignerRuns(self.lmax)

    def _register_inference_buffer(self, name: str, weight: torch.Tensor) -> None:
        """Keep prepared layouts separate from fixed geometric tables."""
        self.register_buffer(name, weight, persistent=False)
        self._packed_weight_names.add(name)

    def _clear_inference_weights(self) -> None:
        """Discard packed layouts derived from the convolution weights."""
        super()._clear_inference_weights()
        for name in self._packed_weight_names:
            delattr(self, name)
        self._packed_weight_names.clear()

    def parameter_roles(self) -> Iterator[tuple[torch.Tensor, str]]:
        if self.n_atten_head > 0:
            yield self.adamw_attn_logit_w, "adamw"
            yield self.adamw_attn_z_bias_raw, "adam"
            yield self.adamw_attn_gate_w, "adamw"
        if self.adamw_focus_compete_w is not None:
            yield self.adamw_focus_compete_w, "adamw"
        if self.focus_compete_bias is not None:
            yield self.focus_compete_bias, "adam"
        if self.adam_so2_layer_scales is not None:
            for scale in self.adam_so2_layer_scales:
                yield scale, "adam"

    def inference_csr(self) -> tuple[bool, bool]:
        """Return the source and destination CSR requirements of the bound kernels."""
        if self._cuda_conv_fn is not None:
            return True, True
        if not self.use_triton_infer:
            return False, False
        source = (
            self._triton_value_path is not None or self._triton_rotate_mix is not None
        )
        return source, self._flash_atten_fn is not None

    def set_export_device(self, device: torch.device) -> None:
        """Select the deployment device when tracing with CPU tensors."""
        self._export_device = device
        if self._segment_softmax_fn is not None:
            from deepmd.execution.kernels.dpa4.gpu.nv.triton.segment_softmax import (
                _segment_softmax_for_target,
            )

            self._segment_softmax_fn = partial(
                _segment_softmax_for_target, target_device=device
            )

    def _block_kernels_active(self, value: torch.Tensor) -> bool:
        return is_nvidia(
            _target_device(value, self._export_device)
        ) and supports_block_kernels(self.training)

    def wigner_provider(self) -> Any:
        """Return the packed rotation provider for the active value path."""
        if self.training:
            return self._cuda_value_train
        if self._inference_runs is None or not self._block_kernels_active(
            self.coeff_index_m
        ):
            return None
        return self._inference_runs

    @property
    def training_wigner_on_cuda(self) -> bool:
        """Follow the packed Wigner table when the model moves between devices."""
        return self._cuda_value_train is not None and is_nvidia(
            self._cuda_run_coeff.device
        )

    def supports_packed_wigner(self, *, training: bool) -> bool:
        """Check that both value and attention can consume packed rotations."""
        if training:
            return (
                self._cuda_value_train is not None
                and self._flash_atten_train_fn is not None
            )
        return self._inference_runs is not None

    def prepare_triton_weights(self) -> None:
        """Pack the active Triton value path after launch tuning."""
        if self._triton_value_path is not None and self._cuda_conv_fn is None:
            self._triton_value_path.prepare_inference_weights()

    def prepare_checkpoint_runs(self, edge_cache: EdgeCache) -> None:
        """Materialize shared rotation runs before activation recomputation."""
        if edge_cache.wigner_runs is None or not self._block_kernels_active(
            edge_cache.src
        ):
            return
        if not self.training and self._cuda_conv_fn is not None:
            provider = self._cuda_conv_fn.runs
        elif edge_cache.D_full is None:
            provider = self.wigner_provider()
        else:
            return
        if provider is not None:
            provider.edge_runs(edge_cache)

    def _forward_attention(
        self, x: torch.Tensor, edge_cache: EdgeCache, radial_feat: torch.Tensor
    ) -> torch.Tensor:
        if self._block_kernels_active(x):
            if not self.training and self._cuda_conv_fn is not None:
                return self._forward_attention_cuda(x, edge_cache, radial_feat)
            aggregate = (
                self._flash_atten_train_fn if self.training else self._flash_atten_fn
            )
            if aggregate is not None:
                return self._forward_attention_flash(
                    x, edge_cache, radial_feat, aggregate
                )
        return super()._forward_attention(x, edge_cache, radial_feat)

    def _forward_attention_cuda(
        self, x: torch.Tensor, edge_cache: EdgeCache, radial_feat: torch.Tensor
    ) -> torch.Tensor:
        """Fuse the complete edge convolution and output gate."""
        scalars = x[:, 0, :]
        query, key = self.attention_qk(scalars)
        gate = self.attention_head_gate(scalars)
        out = self._cuda_conv_fn(x, edge_cache, radial_feat, query, key, gate)
        return out.to(dtype=get_xp_precision(torch, self.precision))

    def _forward_attention_flash(
        self,
        x: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
        aggregate: Callable[..., torch.Tensor],
    ) -> torch.Tensor:
        """Rotate and reduce local messages in destination CSR order."""
        scalars = x[:, 0, :]
        local, radial = self._local_message(x, edge_cache, radial_feat)
        weights = self._attention_weights(
            scalars, edge_cache, self._radial_bias(radial)
        )
        gate = self.attention_head_gate(scalars)
        order, row_ptr = cached_edge_csr(edge_cache, "dst", x.shape[0])
        out = aggregate(
            local,
            self._flash_rotation_operand(edge_cache),
            self.rotate_inv_rescale_full,
            weights,
            order,
            row_ptr,
            edge_cache.dst,
            self.lmax,
            self.n_atten_head,
        )
        out = out * self.broadcast_head_gate(gate)[:, None, :]
        return out.to(dtype=get_xp_precision(torch, self.precision))

    def _local_message(
        self, x: torch.Tensor, edge_cache: EdgeCache, radial_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select a value path with the derivatives required by the current mode."""
        if self._block_kernels_active(x):
            if self.training:
                if self._cuda_value_train is not None:
                    return self._cuda_value_train(x, edge_cache, radial_feat)
            elif self._triton_value_path is not None:
                return self._triton_value_path(x, edge_cache, radial_feat)
            elif self._cutile_value_path is not None:
                return self._cutile_value_path(x, edge_cache, radial_feat)
            elif self._cute_value_path is not None:
                return self._cute_value_path(x, edge_cache, radial_feat)
        return super()._local_message(x, edge_cache, radial_feat)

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
        if self._triton_rotate_mix is not None and _triton_stage_active(self, x):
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
        if self._segment_softmax_fn is not None and _triton_stage_active(
            self, attn_logits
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

    def _rotate_to_local(
        self, x: torch.Tensor, edge_cache: EdgeCache
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self._rotate_to_local_fn is not None and _triton_stage_active(self, x):
            rotation = (
                (self.lmax,)
                if self.mmax == 1
                else (self.coeff_index_m, self.ebed_dim_full)
            )
            D_full = edge_cache.D_full
            x_local = self._rotate_to_local_fn(x, edge_cache.src, D_full, *rotation)
            destination = destination_operand(self, edge_cache)
            if destination is not None:
                # The rotation is linear in the gathered row, so the
                # destination term of the two-source message rotates in its
                # own launch and adds to the rotated source rows.
                x_local = x_local + self._rotate_to_local_fn(
                    destination, edge_cache.dst, D_full, *rotation
                )
            x_dst_local: torch.Tensor | None = None
            if self.node_wise_grid_product is not None:
                x_dst_local = self._rotate_to_local_fn(
                    x, edge_cache.dst, D_full, *rotation
                )
            return x_local, x_dst_local
        return super()._rotate_to_local(x, edge_cache)

    def _rotate_back(
        self, x_local: torch.Tensor, edge_cache: EdgeCache, n_edge: int
    ) -> torch.Tensor:
        if self._rotate_back_fn is not None and _triton_stage_active(self, x_local):
            Dt_full = edge_cache.Dt_full
            if self.mmax == 1:
                # The block kernel consumes the (E, F, D_m, Cf) focus layout in
                # place, folding the inverse transpose into its channel addressing.
                return self._rotate_back_fn(x_local, Dt_full, self.lmax)
            # Restore reduced global layout (E, D_m, C_wide) for the dense kernel.
            x_std = (
                x_local.transpose(1, 2)
                .contiguous()
                .reshape(n_edge, self.reduced_dim, self.hidden_channels)
            )
            return self._rotate_back_fn(
                x_std, Dt_full, self.coeff_index_m, self.ebed_dim_full
            )
        return super()._rotate_back(x_local, edge_cache, n_edge)
