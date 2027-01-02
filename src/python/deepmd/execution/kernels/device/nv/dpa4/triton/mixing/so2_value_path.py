# SPDX-License-Identifier: LGPL-3.0-or-later
# pyright: reportMissingImports=false
"""Bind DPA4 convolutions to the Triton SO(2) value operators.

The rotate-mix operator produces focus-major rows. The inference stack
returns edge-major local features and saved pre-activations. The FP32
stack also exposes the final layer input for training. Level 3 selects
the inference-only fp16x3 stack for a validated device and weight layout.

The factory checks the first m = 0 weight for float32. Training operators
register bfloat16 autocast on CUDA. FP32 dot products use IEEE precision.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from torch import (
    Tensor,
)
from torch._subclasses.fake_tensor import (
    is_fake,
)
from torch.fx.experimental.proxy_tensor import (
    get_proxy_mode,
)

from deepmd.dpmodel.nn.state.module import (
    cached_inference_weights,
)
from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_rotate_mix import (
    _rotate_mix_message,
)
from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_stack import (
    _mixing_stack_infer_op,
)
from deepmd.execution.kernels.device.nv.launch.triton_configs import (
    stack_fp16x3_configs,
)
from deepmd.execution.kernels.device.nv.launch.triton_operands import (
    TRITON_AVAILABLE,
)
from deepmd.execution.kernels.dpa4.so2 import (
    mixing_weights,
    rotate_mix_supported,
    value_path_supported,
    value_radial_inputs,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
        SO2Convolution,
    )

__all__ = [
    "make_triton_rotate_mix",
    "make_triton_value_path",
]


class _TritonRotateMix:
    """Per-convolution entry running rotate-to-local + degree mixing fused.

    The standalone operator leaves the mixing stack to the caller and
    provides first and second derivatives. Its focus-major output is
    paired with the radial features used by attention.
    """

    def __init__(self, conv: SO2Convolution) -> None:
        self._conv = conv

    def __call__(
        self,
        x: Tensor,
        edge_cache: EdgeCache,
        radial_feat: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Rotate the gathered source features and apply the degree mixing.

        Parameters
        ----------
        x : Tensor
            Node features with shape (N, D, C_wide).
        edge_cache : EdgeCache
            Precomputed edge cache (provides the edge endpoints, the dense or packed
            Wigner rows, the endpoint CSR views and, for a two-source block,
            ``destination_message``).
        radial_feat : Tensor
            Per-edge radial features with shape (E, lmax+1, C).

        Returns
        -------
        u0 : Tensor
            Mixing-stack input with shape (F, E, (3 * lmax + 1) * Cf).
        rad_feat : Tensor
            Projected radial features with shape (E, lmax+1, C_wide).
        """
        conv = self._conv
        rad_feat, kc, cb, rank = value_radial_inputs(conv, radial_feat)
        return _rotate_mix_message(conv, x, edge_cache, kc, cb, rank), rad_feat


def make_triton_rotate_mix(conv: SO2Convolution) -> _TritonRotateMix | None:
    """Build the fused rotate-mix entry for a convolution block.

    Parameters
    ----------
    conv : SO2Convolution
        The convolution block to accelerate.

    Returns
    -------
    _TritonRotateMix or None
        The entry callable when Triton is available and ``conv`` matches the
        supported configuration; otherwise ``None`` and the caller keeps the
        separate rotation and radial-mix kernels.
    """
    # This width cutoff applies only to the standalone operator. The full
    # value path also fuses the stack and can serve narrower convolutions.
    if (
        not TRITON_AVAILABLE
        or conv.hidden_channels < 128
        or not rotate_mix_supported(conv)
    ):
        return None
    return _TritonRotateMix(conv)


type _PackedWeights = tuple[Tensor, Tensor, Tensor]

_PACKED_WEIGHT_BUFFER_NAMES = (
    "_triton_w0_all",
    "_triton_w1_all",
    "_triton_gw_all",
)


class _TritonSO2ValuePath:
    """Per-convolution entry running the SO(2) value path through the fused ops.

    Like ``_local_message``, the operator returns local features with shape
    (E, F, D_m, Cf) after focus competition and the projected radial features.
    Attention reads the ``l = 0`` row of the radial features.

    In evaluation mode, a frozen graph reads non-persistent packed weights
    prepared before tracing. Eager inference at level 3 reuses the packed
    matrices and their precision decision while the live weights are unchanged.

    At ``DP_TRITON_INFER >= 3`` the mixing stack runs through the fp16x3
    operator for FP32 activations and a validated weight layout on the
    target device. Weight preparation checks the range of both weight
    blocks before tracing. AMP activations use the ordinary stack.
    """

    def __init__(self, conv: SO2Convolution, infer_level: int) -> None:
        self._conv = conv
        self._infer_level = infer_level
        self._export_fp16x3 = False

    @torch.inference_mode(False)
    @torch.no_grad()
    def _prepare_weights(self) -> tuple[_PackedWeights, bool]:
        """Check the two unscaled FP16 heads once per set of packed weights."""
        conv = self._conv
        weights = mixing_weights(conv, differentiable=False)
        if (
            self._infer_level < 3
            or weights[0].dtype != torch.float32
            or stack_fp16x3_configs(
                conv.so2_focus_dim, conv.lmax, conv.parity, device=weights[0].device
            )
            is None
        ):
            return weights, False
        peak = torch.maximum(weights[0].abs().amax(), weights[1].abs().amax())
        return weights, bool(peak <= torch.finfo(torch.float16).max)

    def prepare_inference_weights(self) -> None:
        """Bind a frozen layout and precision before tracing the export."""
        if self._conv.training:
            raise RuntimeError("SO(2) inference weights require evaluation mode")
        weights, self._export_fp16x3 = self._prepare_weights()
        for name, weight in zip(_PACKED_WEIGHT_BUFFER_NAMES, weights, strict=True):
            self._conv._register_inference_buffer(name, weight)

    def _pack_weights(self, x: Tensor) -> tuple[_PackedWeights, bool]:
        """Resolve a frozen layout or derive one from the live parameters."""
        conv = self._conv
        if hasattr(conv, _PACKED_WEIGHT_BUFFER_NAMES[0]):
            weights = tuple(getattr(conv, name) for name in _PACKED_WEIGHT_BUFFER_NAMES)
            return weights, self._export_fp16x3
        # A graph over live weights cannot specialize on their current range.
        if (
            self._infer_level < 3
            or torch.compiler.is_compiling()
            or get_proxy_mode() is not None
            or x.is_meta
            or is_fake(x)
        ):
            return mixing_weights(conv, differentiable=False), False
        return cached_inference_weights(
            conv, self._prepare_weights, device=x.device, layout=("triton",)
        )

    def __call__(
        self,
        x: Tensor,
        edge_cache: EdgeCache,
        radial_feat: Tensor,
        provider: Any = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute the SO(2) local features and radial features via the fused ops.

        Parameters
        ----------
        x : Tensor
            Node features with shape (N, D, C_wide).
        edge_cache : EdgeCache
            Precomputed edge cache (provides the edge endpoints, the dense or packed
            Wigner rows and, for a two-source block, ``destination_message``).
        radial_feat : Tensor
            Per-edge radial features with shape (E, lmax+1, C).

        Returns
        -------
        x_local : Tensor
            Post-focus-compete local features with shape (E, F, D_m, Cf).
        rad_feat : Tensor
            Projected radial features with shape (E, lmax+1, C_wide).
            Attention reads the ``l = 0`` row.
        """
        conv = self._conv
        src = edge_cache.src
        (w0_all, w1_all, gw_all), fp16x3 = self._pack_weights(x)

        # === Step 1. Radial features and the compact degree kernel ===
        rad_feat, kc, cb, rank = value_radial_inputs(conv, radial_feat)

        # === Step 2. Fused rotate-to-local + degree mixing (focus-major) ===
        # The backward's segment reductions walk the endpoint CSR views,
        # built once per step and kept on the edge cache; a two-source block
        # adds its destination launch (see :func:`_rotate_mix_message`).
        u0 = _rotate_mix_message(conv, x, edge_cache, kc, cb, rank, provider)

        # === Step 3. Cross-focus competition weight from the l = 0 scalars ===
        apply_alpha = bool(conv.focus_compete and conv.n_focus > 1)
        if apply_alpha:
            # The small (E, F, Cf) copy keeps the softmax backward from
            # retaining a view of the whole focus-major activation.
            gate_src = u0[:, :, : conv.so2_focus_dim].permute(1, 0, 2).contiguous()
            alpha = conv._focus_alpha(gate_src).to(u0.dtype).contiguous()
        else:
            alpha = torch.ones(
                src.shape[0], conv.n_focus, device=u0.device, dtype=u0.dtype
            )

        # === Step 4. Fused mixing stack (the final layer stores edge-major) ===
        # AMP casts the rotation result before it reaches the stack. Only FP32
        # activations and weights support the compensated half-precision split.
        if fp16x3 and u0.dtype == torch.float32:
            from deepmd.execution.kernels.device.nv.dpa4.triton.mixing.so2_stack_fp16x3 import (
                mixing_stack_fp16x3,
            )

            stack = mixing_stack_fp16x3
        else:
            stack = _mixing_stack_infer_op
        stack_output = stack(
            u0,
            alpha,
            w0_all,
            w1_all,
            gw_all,
            conv.lmax,
            conv.so2_focus_dim,
            apply_alpha,
        )
        # Both precisions return the local features in the first slot.
        x_local = stack_output[0]
        n_edge = src.shape[0]
        reduced_dim = 3 * conv.lmax + 1
        return (
            x_local.view(n_edge, conv.n_focus, reduced_dim, conv.so2_focus_dim),
            rad_feat,
        )


def make_triton_value_path(
    conv: SO2Convolution, *, infer_level: int = 2
) -> _TritonSO2ValuePath | None:
    """Build the fused Triton value-path entry for a convolution block.

    Parameters
    ----------
    conv : SO2Convolution
        The convolution block to accelerate.

    Returns
    -------
    _TritonSO2ValuePath or None
        The entry callable when Triton is available and ``conv`` matches the
        supported configuration (``mmax == 1``, ``lmax`` 1..6, focus width in
        {32, 64, 96, 128}, gated stack with identity activation in the final layer, radial
        mixer absent or ``degree_channel`` with rank 1..4, fp32 weights);
        otherwise ``None`` and the caller falls back to the reference path.
    """
    if not TRITON_AVAILABLE or not value_path_supported(conv):
        return None
    return _TritonSO2ValuePath(conv, infer_level)
