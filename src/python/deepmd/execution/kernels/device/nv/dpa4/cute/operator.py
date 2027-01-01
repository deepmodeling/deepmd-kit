# SPDX-License-Identifier: LGPL-3.0-or-later
"""CuTe-DSL SO(2) value path for inference and coordinate gradients.

The backward pass recomputes the value path from x, src, D_to_m and Kc.
The two runners share frozen weights whose lifetime follows the convolution
parameters and device. Ordinary autograd handles the radial projection,
Wigner row selection and focus competition outside the fused operator.
"""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch

from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
    SO2Convolution as SO2ConvolutionDP,
)
from deepmd.dpmodel.descriptor.dpa4.equivariant.layout import (
    project_wigner,
)
from deepmd.dpmodel.nn.state.module import (
    cached_inference_weights,
)
from deepmd.execution.kernels.device.nv.dpa4.cute.program import (
    LMAX,
    MMAX,
    N_GATED,
    SEZM_CUTE_AVAILABLE,
    PackedWeights,
    value_path_supported_on_device,
)
from deepmd.execution.kernels.dpa4.so2 import (
    gate_weights,
    mixing_stack_supported,
    uniform_mixer,
)
from deepmd.execution.runtime.target import (
    backend_device,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4.convolution.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.descriptor.dpa4.convolution.so2 import (
        SO2Convolution,
    )

if SEZM_CUTE_AVAILABLE:
    from deepmd.execution.kernels.device.nv.dpa4.cute.backward import (
        BackwardRunner,
    )
    from deepmd.execution.kernels.device.nv.dpa4.cute.forward import (
        ForwardRunner,
    )


@torch.no_grad()
def _pack_weights(conv: SO2Convolution) -> PackedWeights:
    """Pack the three linear maps and the two gate projections."""
    return PackedWeights(
        so2_w=torch.stack(
            [linear._build_so2_weight().permute(1, 0, 2) for linear in conv.so2_linears]
        ).contiguous(),
        gate_w=gate_weights(conv, differentiable=False),
        channel_basis=conv.radial_degree_mixer.channel_basis.detach()
        .reshape(-1)
        .contiguous(),
        # Non-scalar rows of degree l use gate projection l - 1.
        expand=(conv.degree_index_m[1:] - 1).to(dtype=torch.int32).contiguous(),
    )


class _SO2ValuePathFunction(torch.autograd.Function):
    """Fused CuTe forward with a recompute backward for the force path."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        d_to_m: torch.Tensor,
        kc: torch.Tensor,
        src: torch.Tensor,
        fwd_runner: ForwardRunner,
        bwd_runner: BackwardRunner,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            x_local, focus_gate = fwd_runner(
                x.detach(), src, d_to_m.detach(), kc.detach()
            )
        ctx.save_for_backward(x, src, d_to_m, kc)
        ctx.bwd_runner = bwd_runner
        return x_local, focus_gate

    @staticmethod
    def backward(
        ctx: Any, grad_local: torch.Tensor, grad_focus_gate: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        x, src, d_to_m, kc = ctx.saved_tensors
        need = ctx.needs_input_grad
        grad_x, grad_d_to_m, grad_kc = ctx.bwd_runner(
            x.detach(),
            src,
            d_to_m.detach(),
            kc.detach(),
            grad_local.detach().contiguous(),
            grad_focus_gate.detach().contiguous(),
        )
        return (
            grad_x if need[0] else None,
            grad_d_to_m if need[1] else None,
            grad_kc if need[2] else None,
            None,
            None,
            None,
        )


class _CuteSO2ValuePath:
    """Per-convolution entry that runs the value path through the fused kernels.

    The convolution is held by reference so the packed weights are extracted
    lazily on the first call (after the checkpoint is loaded) and the kernels are
    compiled on first use.
    """

    def __init__(self, conv: SO2Convolution) -> None:
        self._conv = conv

    def _build(self) -> tuple[ForwardRunner, BackwardRunner]:
        weights = _pack_weights(self._conv)
        cf, nf = self._conv.so2_focus_dim, self._conv.n_focus
        return ForwardRunner(weights, cf, nf), BackwardRunner(weights, cf, nf)

    def _runtime_supported(
        self,
        x: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
    ) -> bool:
        """Verify runtime device, precision and layout before launching CuTe."""
        conv = self._conv
        if (
            x.dtype != torch.float32
            or radial_feat.ndim != 3
            or radial_feat.dtype != torch.float32
            or edge_cache.D_full is None
            or edge_cache.D_full.dtype != torch.float32
            or conv.so2_linears[0].weight_m0.dtype != torch.float32
            or conv.radial_degree_mixer.channel_basis.dtype != torch.float32
            or torch.is_autocast_enabled(x.device.type)
        ):
            return False
        return value_path_supported_on_device(
            conv.so2_focus_dim, conv.n_focus, x.device
        )

    def __call__(
        self,
        x: torch.Tensor,
        edge_cache: EdgeCache,
        radial_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the SO(2) local features and radial features via the fused op.

        Parameters
        ----------
        x : torch.Tensor
            Node features with shape (N, D, C_wide).
        edge_cache : EdgeCache
            Precomputed edge cache (provides ``src`` and the Wigner ``D_full``).
        radial_feat : torch.Tensor
            Per-edge radial features with shape (E, lmax+1, C).

        Returns
        -------
        x_local : torch.Tensor
            Post-focus-compete local features with shape (E, F, D_m, Cf).
        rad_feat : torch.Tensor
            Projected radial features with shape (E, lmax + 1, C_wide).
            The attention aggregation reads the ``l = 0`` slice.
        """
        conv = self._conv
        if not self._runtime_supported(x, edge_cache, radial_feat):
            return SO2ConvolutionDP._local_message(conv, x, edge_cache, radial_feat)
        forward, backward = cached_inference_weights(
            conv, self._build, device=x.device, layout=("cute",)
        )
        src = edge_cache.src

        # === Step 1. Project Wigner rows and assemble the radial kernel ===
        d_to_m = project_wigner(
            edge_cache.D_full,
            conv.coeff_index_m,
            edge_cache.D_to_m_cache,
            conv.lmax,
            conv.mmax,
            axis=1,
        ).contiguous()
        rad_feat = conv.radial_hidden_proj(radial_feat)
        mixer = conv.radial_degree_mixer
        kernel_flat = mixer._project_radial(rad_feat)
        compact = kernel_flat.view(src.shape[0], mixer.degree_kernel_size, mixer.rank)
        # The scatter places edges on the unit-stride axis. CuTe marks the
        # final degree axis as unit-stride for every bucket size.
        kc = mixer._scatter_degree_kernel(compact).squeeze(-1).contiguous()

        # === Step 2. Compute local features and the scalar for focus competition ===
        x_local, focus_gate = _SO2ValuePathFunction.apply(
            x, d_to_m, kc, src, forward, backward
        )

        # === Step 3. Apply cross-focus softmax weights ===
        if conv.focus_compete and conv.n_focus > 1:
            alpha = conv._focus_alpha(focus_gate)
            x_local = x_local * alpha.to(dtype=x_local.dtype).unsqueeze(-1).unsqueeze(
                -1
            )
        return x_local, rad_feat


def _target_device(
    conv: SO2Convolution, device: torch.device | str | None = None
) -> torch.device:
    """Resolve the execution device used to validate CuTe CTA resources."""
    if device is not None:
        return backend_device(device)
    if conv.so2_linears:
        param_device = conv.so2_linears[0].weight_m0.device
        if param_device.type == "cuda":
            return param_device
    return backend_device()


def _is_supported(
    conv: SO2Convolution, *, device: torch.device | str | None = None
) -> bool:
    """Return whether ``conv`` matches the validated fused-operator configuration."""
    if (
        conv.lmax != LMAX
        or conv.mmax != MMAX
        or conv.mixing_layers != N_GATED + 1
        or conv.edge_cartesian
        or not conv.needs_local_frame
        or conv.node_wise_grid_product is not None
        # The fused operator gathers only the source rows.
        or conv.two_source_message
    ):
        return False
    mixer = conv.radial_degree_mixer
    return (
        mixer is not None
        and uniform_mixer(mixer)
        and mixer.rank == 1
        and conv.radial_hidden_proj is not None
        and mixing_stack_supported(conv)
        and conv.so2_linears[0].weight_m0.dtype == torch.float32
        and mixer.channel_basis.dtype == torch.float32
        and value_path_supported_on_device(
            conv.so2_focus_dim, conv.n_focus, _target_device(conv, device)
        )
    )


def make_cute_value_path(conv: SO2Convolution) -> _CuteSO2ValuePath | None:
    """Build the fused CuTe value-path entry for a convolution block.

    Parameters
    ----------
    conv : SO2Convolution
        The convolution block to accelerate.

    Returns
    -------
    _CuteSO2ValuePath or None
        The entry callable when the CuTe backend is available and ``conv`` matches
        the validated configuration; otherwise ``None`` (the caller falls back to
        the reference path).
    """
    if not SEZM_CUTE_AVAILABLE or not _is_supported(conv):
        return None
    return _CuteSO2ValuePath(conv)
