# SPDX-License-Identifier: LGPL-3.0-or-later
"""Select complete and partial DPA4 operations for a given execution context."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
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

from deepmd.dpmodel.definition.precision import (
    get_xp_precision,
)
from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
    SO2Convolution,
    destination_operand,
)
from deepmd.execution.runtime.precision import (
    evaluation_amp_enabled,
    supports_block_kernels,
)
from deepmd.execution.runtime.target import (
    is_nvidia,
)

from .so2 import (
    uniform_mixer,
)
from .topology import (
    cached_edge_csr,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.descriptor.dpa4.convolution.mixing import (
        DynamicRadialDegreeMixer,
        SO2Linear,
    )
    from deepmd.dpmodel.descriptor.dpa4.network.functions import (
        DPA4Functions,
    )


@dataclass(frozen=True)
class KernelTarget:
    """Kernel permissions and optional tracing device fixed at binding."""

    triton_infer: int
    triton_train: int
    cuda_infer: int
    cuda_train: int
    cute: bool
    cutile: bool
    export_device: torch.device | None

    @property
    def triton_enabled(self) -> bool:
        return self.triton_infer > 0 or self.triton_train > 0

    def device(self, value: torch.Tensor) -> torch.device:
        return self.export_device or value.device

    def triton_active(self, layer: torch.nn.Module, value: torch.Tensor) -> bool:
        level = self.triton_train if layer.training else self.triton_infer
        return (
            level > 0
            and is_nvidia(self.device(value))
            and supports_block_kernels(layer.training)
        )


def bind_diagonal_matmul(layer: SO2Linear, target: KernelTarget) -> Callable:

    # The block GEMM reads strided operands directly when each
    # coefficient block is aligned to its output tile.
    kernel = None
    if target.triton_enabled:
        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_block_gemm import (
            block_diag_gemm,
            slices_supported,
        )
        from deepmd.execution.kernels.device.nv.launch.triton_operands import (
            TRITON_AVAILABLE,
        )

        if TRITON_AVAILABLE and slices_supported(layer._block_diag_slices):
            kernel = block_diag_gemm
    return partial(diagonal_matmul, target=target, kernel=kernel)


def diagonal_matmul(
    layer: SO2Linear,
    x_flat: torch.Tensor,
    *,
    target: KernelTarget,
    kernel: Callable | None,
) -> torch.Tensor | None:
    # Dense CPU contraction avoids the AVX2 Inductor lowering of
    # concatenated blocks. An export may trace a non-CPU target on CPU.
    device = target.device(x_flat)
    if device.type == "cpu":
        xp = array_api_compat.array_namespace(x_flat)
        weight = layer._build_so2_weight(xp, x_flat.device)
        return torch.einsum("fei,ifo->feo", x_flat, weight)
    if kernel is None or not target.triton_active(layer, x_flat):
        return None
    xp = array_api_compat.array_namespace(x_flat)
    blocks = layer._weight_blocks(xp, x_flat.device)
    return kernel(x_flat, [w.transpose(0, 1) for w in blocks])


def bind_mix_compact(layer: DynamicRadialDegreeMixer, target: KernelTarget) -> Callable:
    # The mmax=1 low-rank operator differentiates through the channel
    # basis and supports a second derivative for force-loss training.
    kernel = None
    if target.triton_enabled and uniform_mixer(layer) and layer.mmax == 1:
        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.radial_mix import (
            radial_mix_block,
        )

        kernel = radial_mix_block
    return partial(mix_compact, target=target, kernel=kernel)


def mix_compact(
    layer: DynamicRadialDegreeMixer,
    compact: torch.Tensor,
    x_local: torch.Tensor,
    *,
    target: KernelTarget,
    kernel: Callable | None,
) -> torch.Tensor | None:
    if kernel is not None and target.triton_active(layer, x_local):
        return kernel(compact, x_local, layer.channel_basis, layer.lmax)
    return None


def _kernel_source(local: torch.Tensor, edge_cache: EdgeCache) -> torch.Tensor | None:
    """Fused gathers require a source and its adjoint in the same precision."""
    source = edge_cache.source_message
    if source is None:
        return local
    if source.dtype != local.dtype:
        return None
    return source.contiguous()


@dataclass(frozen=True)
class Convolution:
    """Selected message, rotation and attention operations for a single layout."""

    target: KernelTarget
    rotate_to_local_fn: Any
    rotate_back_fn: Any
    flash_atten_fn: Any
    flash_atten_train_fn: Any
    cuda_conv_fn: Any
    segment_softmax_fn: Any
    cute_value_path: Any
    triton_value_path: Any
    cutile_value_path: Any
    triton_rotate_mix: Any
    cuda_value_train: Any
    inference_runs: Any

    def uses_cuda_convolution(self, layer: SO2Convolution) -> bool:
        """Select the FP32 convolution only for an uncast inference call."""
        return (
            not layer.training
            and self.cuda_conv_fn is not None
            and not evaluation_amp_enabled()
        )

    def inference_csr(self, layer: SO2Convolution) -> tuple[bool, bool]:
        """Return the source and destination CSR requirements of the bound kernels."""
        if self.uses_cuda_convolution(layer):
            return True, True
        if not self.target.triton_infer:
            return False, False
        source = (
            self.triton_value_path is not None or self.triton_rotate_mix is not None
        )
        return source, self.flash_atten_fn is not None

    def _block_kernels_active(self, layer: SO2Convolution, value: torch.Tensor) -> bool:
        return is_nvidia(self.target.device(value)) and supports_block_kernels(
            layer.training
        )

    def wigner_provider(self, layer: SO2Convolution) -> Any:
        """Return the packed rotation provider for the active value path."""
        if layer.training:
            return self.cuda_value_train
        if (
            evaluation_amp_enabled()
            or self.inference_runs is None
            or not self._block_kernels_active(layer, layer.coeff_index_m)
        ):
            return None
        return self.inference_runs

    def supports_packed_wigner(self, *, training: bool) -> bool:
        """Check that both value and attention can consume packed rotations."""
        if training:
            return (
                self.cuda_value_train is not None
                and self.flash_atten_train_fn is not None
            )
        return self.inference_runs is not None

    def prepare_deployment(self, layer: SO2Convolution) -> tuple[str, ...]:
        """Prepare the frozen value path and report its installed dependencies."""
        if self.uses_cuda_convolution(layer):
            self.cuda_conv_fn.prepare_inference_weights()
            return self.cuda_conv_fn.operators
        self.prepare_triton_weights(layer)
        runs = self.wigner_provider(layer)
        return () if runs is None else runs.operators

    def prepare_triton_weights(self, layer: SO2Convolution) -> None:
        """Pack the active Triton value path after launch tuning."""
        if self.triton_value_path is not None and not self.uses_cuda_convolution(layer):
            self.triton_value_path.prepare_inference_weights()

    def prepare_checkpoint_runs(
        self, layer: SO2Convolution, edge_cache: EdgeCache
    ) -> None:
        """Materialize shared rotation runs before activation recomputation."""
        if edge_cache.wigner_runs is None or not self._block_kernels_active(
            layer, edge_cache.src
        ):
            return
        if self.uses_cuda_convolution(layer) and (
            edge_cache.source_message is None
            or edge_cache.source_message.dtype == torch.float32
        ):
            provider = self.cuda_conv_fn.runs
        elif edge_cache.D_full is None:
            provider = self.wigner_provider(layer)
        else:
            return
        if provider is not None:
            provider.edge_runs(edge_cache)

    def _forward_attention_cuda(
        self,
        layer: SO2Convolution,
        x: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse the complete edge convolution and output gate."""
        if edge_cache.attention is None:
            scalars = x[:, 0, :]
            query, key = layer.attention_qk(scalars)
        else:
            scalars, query, key = edge_cache.attention
        gate = layer.attention_head_gate(scalars)
        out = self.cuda_conv_fn(x, edge_cache, radial_feat, query, key, gate)
        return out.to(dtype=get_xp_precision(torch, layer.precision))

    def _forward_attention_flash(
        self,
        layer: SO2Convolution,
        x: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
        aggregate: Callable[..., torch.Tensor],
        functions: DPA4Functions,
    ) -> torch.Tensor:
        """Rotate and reduce local messages in destination CSR order."""
        scalars = edge_cache.attention_scalars(x)
        local, radial = layer._local_message(
            x, edge_cache, radial_feat, functions=functions
        )
        weights = layer._attention_weights(
            scalars, edge_cache, layer._radial_bias(radial), functions=functions
        )
        gate = layer.attention_head_gate(scalars)
        order, row_ptr = cached_edge_csr(edge_cache, "dst", x.shape[0])
        out = aggregate(
            local,
            self._flash_rotation_operand(layer, edge_cache),
            layer.rotate_inv_rescale_full,
            weights,
            order,
            row_ptr,
            edge_cache.dst,
            layer.lmax,
            layer.n_atten_head,
        )
        out = out * layer.broadcast_head_gate(gate)[:, None, :]
        return out.to(dtype=get_xp_precision(torch, layer.precision))

    def _flash_rotation_operand(
        self, layer: SO2Convolution, edge_cache: EdgeCache
    ) -> torch.Tensor:
        """Return the Wigner rotation operand consumed by the flash attention kernel."""
        if edge_cache.Dt_full is not None:
            return edge_cache.Dt_full
        from deepmd.execution.kernels.dpa4.so2 import (
            value_wigner_operand,
        )

        return value_wigner_operand(edge_cache, self.wigner_provider(layer))

    def attention(
        self,
        layer: SO2Convolution,
        x: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
        functions: DPA4Functions,
    ) -> torch.Tensor | None:
        if self._block_kernels_active(layer, x):
            if (
                self.uses_cuda_convolution(layer)
                and (source := _kernel_source(x, edge_cache)) is not None
            ):
                return self._forward_attention_cuda(
                    layer, source, edge_cache, radial_feat
                )
            aggregate = (
                self.flash_atten_train_fn if layer.training else self.flash_atten_fn
            )
            if aggregate is not None:
                return self._forward_attention_flash(
                    layer, x, edge_cache, radial_feat, aggregate, functions
                )
        return None

    def local_message(
        self,
        layer: SO2Convolution,
        x: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Select a value path with the derivatives required by the current mode."""
        if not self._block_kernels_active(layer, x):
            return None
        if layer.training:
            operation = self.cuda_value_train
        else:
            operation = (
                self.triton_value_path or self.cutile_value_path or self.cute_value_path
            )
        if operation is None or (source := _kernel_source(x, edge_cache)) is None:
            return None
        if operation is self.triton_value_path:
            return operation(source, edge_cache, radial_feat, self.inference_runs)
        return operation(source, edge_cache, radial_feat)

    def rotate_mix(
        self,
        layer: SO2Convolution,
        x: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.triton_rotate_mix is not None and self.target.triton_active(layer, x):
            if (source := _kernel_source(x, edge_cache)) is None:
                return None
            u0, rad_feat = self.triton_rotate_mix(source, edge_cache, radial_feat)
            x_local = u0.view(
                layer.n_focus,
                edge_cache.src.shape[0],
                layer.reduced_dim,
                layer.so2_focus_dim,
            )  # (F, E, D_m, Cf)
            return x_local, rad_feat
        return None

    def attention_softmax(
        self,
        layer: SO2Convolution,
        attn_logits: torch.Tensor,
        edge_cache: EdgeCache,
        n_nodes: int,
    ) -> torch.Tensor | None:
        if self.segment_softmax_fn is not None and self.target.triton_active(
            layer, attn_logits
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
                    layer.adamw_attn_z_bias_raw.to(dtype=torch.float32)
                )
                + float(layer.eps)
            ).reshape(-1)  # (F * H,)
            n_channel = layer.attn_n_focus * layer.n_atten_head
            alpha = self.segment_softmax_fn(
                attn_logits.reshape(n_edge, n_channel).to(dtype=torch.float32),
                edge_cache.edge_env.reshape(n_edge).to(dtype=torch.float32),
                null_logit,
                order,
                row_ptr,
                edge_cache.dst,
            )
            return alpha.to(dtype=attn_logits.dtype).reshape(
                n_edge, layer.attn_n_focus, layer.n_atten_head
            )
        return None

    def rotate_to_local(
        self, layer: SO2Convolution, x: torch.Tensor, edge_cache: EdgeCache
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        if self.rotate_to_local_fn is not None and self.target.triton_active(layer, x):
            rotation = (
                (layer.lmax,)
                if layer.mmax == 1
                else (layer.coeff_index_m, layer.ebed_dim_full)
            )
            D_full = edge_cache.D_full
            if (source := _kernel_source(x, edge_cache)) is None:
                return None
            x_local = self.rotate_to_local_fn(source, edge_cache.src, D_full, *rotation)
            destination = destination_operand(layer, edge_cache)
            if destination is not None:
                # The rotation is linear in the gathered row, so the
                # destination term of the two-source message rotates in its
                # own launch and adds to the rotated source rows.
                x_local = x_local + self.rotate_to_local_fn(
                    destination, edge_cache.dst, D_full, *rotation
                )
            x_dst_local: torch.Tensor | None = None
            if layer.node_wise_grid_product is not None:
                x_dst_local = self.rotate_to_local_fn(
                    x, edge_cache.dst, D_full, *rotation
                )
            return x_local, x_dst_local
        return None

    def rotate_back(
        self,
        layer: SO2Convolution,
        x_local: torch.Tensor,
        edge_cache: EdgeCache,
        n_edge: int,
    ) -> torch.Tensor | None:
        if self.rotate_back_fn is not None and self.target.triton_active(
            layer, x_local
        ):
            Dt_full = edge_cache.Dt_full
            if layer.mmax == 1:
                # The block kernel consumes the (E, F, D_m, Cf) focus layout in
                # place, folding the inverse transpose into its channel addressing.
                return self.rotate_back_fn(x_local, Dt_full, layer.lmax)
            # Restore reduced global layout (E, D_m, C_wide) for the dense kernel.
            x_std = (
                x_local.transpose(1, 2)
                .contiguous()
                .reshape(n_edge, layer.reduced_dim, layer.hidden_channels)
            )
            return self.rotate_back_fn(
                x_std, Dt_full, layer.coeff_index_m, layer.ebed_dim_full
            )
        return None


def bind_convolution(layer: SO2Convolution, target: KernelTarget) -> Convolution:
    """Match complete and partial operators before evaluating the descriptor."""
    # Use order-block rotations at mmax=1 and dense rotations otherwise.
    rotate_to_local_fn = None
    rotate_back_fn = None
    if target.triton_enabled:
        from deepmd.execution.kernels.device.nv.dpa4.triton.rotation.so2_rotation import (
            rotate_back_block_so2,
            rotate_back_dense,
            rotate_to_local_block,
            rotate_to_local_dense,
        )

        # Read the coefficient table from the active module at call
        # time so copied models use their own device-resident buffers.
        if layer.mmax == 1:
            rotate_to_local_fn = rotate_to_local_block
            rotate_back_fn = rotate_back_block_so2
        else:
            rotate_to_local_fn = rotate_to_local_dense
            rotate_back_fn = rotate_back_dense

    # Bind the mutually exclusive inference stack and the training value path.
    cute_value_path = None
    triton_value_path = None
    cutile_value_path = None
    if target.triton_infer >= 2:
        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_value_path import (
            make_triton_value_path,
        )

        triton_value_path = make_triton_value_path(
            layer, infer_level=target.triton_infer
        )
    elif target.cute:
        from deepmd.execution.kernels.device.nv.dpa4.cute.operator import (
            make_cute_value_path,
        )

        cute_value_path = make_cute_value_path(layer)
    elif target.cutile:
        from deepmd.execution.kernels.device.nv.dpa4.cutile.so2_value_path import (
            make_cutile_value_path,
        )

        cutile_value_path = make_cutile_value_path(layer)

    # The rotate-mix operator supports the force-loss second derivative.
    # Its factory checks both the degree layout and the hidden width.
    triton_rotate_mix = None
    if target.triton_enabled:
        from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_value_path import (
            make_triton_rotate_mix,
        )

        triton_rotate_mix = make_triton_rotate_mix(layer)

    # Training fuses the value path up to attention aggregation.
    cuda_value_train = None
    if target.cuda_train >= 1:
        from deepmd.execution.kernels.device.nv.dpa4.cuda.so2_value import (
            make_cuda_so2_value,
        )

        cuda_value_train = make_cuda_so2_value(layer, triton=target.triton_train > 0)

    # Select head aggregation independently for training and inference.
    flash_layout = (
        layer.n_atten_head > 0
        and layer.mmax == 1
        and layer.needs_local_frame
        and not layer.atten_f_mix
        and layer.attn_v_proj is None
        and layer.attn_o_proj is None
    )
    flash_atten_fn = None
    flash_atten_train_fn = None
    if flash_layout and target.cutile:
        from deepmd.execution.kernels.device.nv.dpa4.cutile.flash_attention import (
            flash_atten_aggregate,
            flash_layout_supported,
        )

        if flash_layout_supported(layer.so2_focus_dim, layer.n_atten_head):
            flash_atten_fn = flash_atten_aggregate
    if flash_layout and target.triton_enabled:
        from deepmd.execution.kernels.device.nv.dpa4.triton.attention.flash_attention import (
            flash_atten_aggregate,
        )

        if target.triton_infer >= 1:
            flash_atten_fn = flash_atten_aggregate
        if target.triton_train >= 1:
            flash_atten_train_fn = flash_atten_aggregate

    # A complete CUDA convolution takes precedence over separate value
    # and aggregation operators and forms its own logits.
    cuda_conv_fn = None
    if target.cuda_infer >= 2 and flash_layout:
        from deepmd.execution.kernels.device.nv.dpa4.cuda.so2_conv import (
            make_cuda_so2_conv,
        )

        cuda_conv_fn = make_cuda_so2_conv(
            layer, triton_value=triton_value_path is not None
        )

    # Segment softmax and flash aggregation share destination CSR rows.
    segment_softmax_fn = None
    if target.triton_enabled and layer.compute_precision == "float32":
        from deepmd.execution.kernels.device.nv.dpa4.triton.attention.segment_softmax import (
            MAX_CHANNELS,
            _segment_softmax_for_target,
        )
        from deepmd.execution.kernels.device.nv.launch.triton_operands import (
            TRITON_AVAILABLE,
        )

        channels = layer.attn_n_focus * layer.n_atten_head
        if TRITON_AVAILABLE and channels <= MAX_CHANNELS:
            segment_softmax_fn = partial(
                _segment_softmax_for_target, target_device=target.export_device
            )

    # Skip dense rotations only when all inference consumers accept packed rows.
    inference_runs = None
    if cuda_conv_fn is not None:
        inference_runs = cuda_conv_fn.runs
    elif (
        target.cuda_infer >= 1
        and triton_value_path is not None
        and flash_atten_fn is not None
    ):
        # Without flash aggregation the inverse rotation needs the
        # dense matrix, even if the forward rotation accepts packed rows.
        from deepmd.execution.kernels.device.nv.dpa4.cuda.wigner_runs import (
            WignerRuns,
            op_available,
        )

        if op_available() and torch.cuda.is_available():
            inference_runs = WignerRuns(layer.lmax)

    return Convolution(
        target,
        rotate_to_local_fn,
        rotate_back_fn,
        flash_atten_fn,
        flash_atten_train_fn,
        cuda_conv_fn,
        segment_softmax_fn,
        cute_value_path,
        triton_value_path,
        cutile_value_path,
        triton_rotate_mix,
        cuda_value_train,
        inference_runs,
    )
