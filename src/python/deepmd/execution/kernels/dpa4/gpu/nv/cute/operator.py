# SPDX-License-Identifier: LGPL-3.0-or-later
"""
Autograd operator and entry point wiring the fused CuTe kernels into the SeZM
SO(2) convolution value path.

:class:`_SO2ValuePathFunction` runs the fused forward kernel (saving only the
small inputs ``x``, ``D_to_m``, ``Kc``) and, on the force path, recomputes the
value path in the fused backward kernel -- so the per-edge ``E x D_m x C``
intermediates stay off DRAM across the whole autograd graph. :func:`make_cute_value_path`
builds the per-convolution entry :class:`_CuteSO2ValuePath`, which computes the
radial-/scalar-only tensors (``D_to_m``, ``Kc``, ``rad_feat``) in ordinary
autograd, invokes the operator to produce the pre-focus-compete local features
and the pre-mixing ``l = 0`` scalar, and applies the focus competition -- exactly
as the reference path does. The two runners share a packed layout
whose lifetime follows the convolution parameters and their device.
"""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.execution.bindings.module import (
    cached_inference_weights,
)
from deepmd.execution.kernels.dpa4.so2 import (
    gate_weights,
    mixing_stack_supported,
    uniform_mixer,
)

from .forward import (
    SEZM_CUTE_AVAILABLE,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
        SO2Convolution,
    )

if SEZM_CUTE_AVAILABLE:
    from .backward import (
        BackwardRunner,
    )
    from .forward import (
        ForwardRunner,
    )

# Validated configuration of the fused operator: the deployed three-layer
# ``[gated, gated, identity]`` mixing stack in the ``lmax = 3, mmax = 1`` layout.
_SUPPORTED_LMAX = 3
_SUPPORTED_MMAX = 1
_SUPPORTED_LAYERS = 3


@dataclass(frozen=True)
class _PackedWeights:
    """Contiguous operands shared by both directions of the CuTe value path."""

    so2_w: torch.Tensor  # (L, F, D_m*Cf, D_m*Cf)
    gate_w: torch.Tensor  # (L, F, Cf, lmax*Cf)
    channel_basis: torch.Tensor  # (C_wide,)
    expand: torch.Tensor  # (D_m - 1,)


@torch.no_grad()
def _pack_weights(conv: SO2Convolution) -> _PackedWeights:
    """Pack dense SO(2) weights and the zero gate of the final identity layer."""
    gates = gate_weights(conv, differentiable=False)
    return _PackedWeights(
        so2_w=torch.stack(
            [linear._build_so2_weight().permute(1, 0, 2) for linear in conv.so2_linears]
        ).contiguous(),
        gate_w=torch.cat((gates, torch.zeros_like(gates[:1]))),
        channel_basis=conv.radial_degree_mixer.channel_basis.detach()
        .reshape(-1)
        .contiguous(),
        # Non-scalar rows of degree l use gate projection l - 1.
        expand=(conv.degree_index_m[1:] - 1).to(dtype=torch.int32).contiguous(),
    )


class _SO2ValuePathFunction(torch.autograd.Function):
    """Fused CuTe forward with a recompute backward for the force path."""

    @staticmethod
    def forward(ctx, x, d_to_m, kc, src, fwd_runner, bwd_runner):  # noqa: ANN001, ANN205
        with torch.no_grad():
            x_local, focus_gate = fwd_runner(
                x.detach(), src, d_to_m.detach(), kc.detach()
            )
        ctx.save_for_backward(x, d_to_m, kc)
        ctx.src = src
        ctx.bwd_runner = bwd_runner
        return x_local, focus_gate

    @staticmethod
    def backward(ctx, grad_local, grad_focus_gate):  # noqa: ANN001, ANN205
        x, d_to_m, kc = ctx.saved_tensors
        need = ctx.needs_input_grad
        grad_x, grad_d_to_m, grad_kc = ctx.bwd_runner(
            x.detach(),
            ctx.src,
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

    Parameters
    ----------
    conv : SO2Convolution
        The owning convolution block.
    bucket_fwd, threads_fwd, bucket_bwd, threads_bwd, rb, rn : int
        Fused-kernel launch configuration.
    """

    def __init__(
        self,
        conv: SO2Convolution,
        *,
        bucket_fwd: int = 32,
        threads_fwd: int = 1024,
        bucket_bwd: int = 16,
        threads_bwd: int = 512,
        rb: int = 4,
        rn: int = 4,
    ) -> None:
        self._conv = conv
        self._cfg = {
            "lmax": conv.lmax,
            "mmax": conv.mmax,
            "cf": conv.so2_focus_dim,
            "n_focus": conv.n_focus,
            "n_layers": conv.mixing_layers,
            "rb": rb,
            "rn": rn,
        }
        self._launch = {
            "bucket_fwd": bucket_fwd,
            "threads_fwd": threads_fwd,
            "bucket_bwd": bucket_bwd,
            "threads_bwd": threads_bwd,
        }

    def _build(self) -> tuple[ForwardRunner, BackwardRunner]:
        weights = _pack_weights(self._conv)
        forward = ForwardRunner(
            weights,
            bucket=self._launch["bucket_fwd"],
            threads=self._launch["threads_fwd"],
            **self._cfg,
        )
        backward = BackwardRunner(
            weights,
            bucket=self._launch["bucket_bwd"],
            threads=self._launch["threads_bwd"],
            **self._cfg,
        )
        return forward, backward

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
            Projected radial features with shape (E, D_m, C_wide); its ``l = 0``
            slice is consumed by the attention aggregation.
        """
        conv = self._conv
        forward, backward = cached_inference_weights(
            conv, self._build, device=x.device, layout=("cute",)
        )
        src = edge_cache.src

        # === Step 1. Radial-/scalar-only tensors (kept in ordinary autograd) ===
        d_to_m = edge_cache.D_full[
            :, : conv.ebed_dim_full, : conv.ebed_dim_full
        ].index_select(
            1,
            conv.coeff_index_m,
        )
        rad_feat = radial_feat[:, conv.degree_index_m, :]
        rad_feat = conv.radial_hidden_proj(rad_feat)
        mixer = conv.radial_degree_mixer
        kernel_flat = mixer._project_radial(rad_feat)
        compact = kernel_flat.view(src.shape[0], mixer.degree_kernel_size, mixer.rank)
        kc = mixer._scatter_rank_kernel(compact).squeeze(-1)

        # === Step 2. Fused value path -> pre-focus-compete local + l=0 scalar ===
        x_local, focus_gate = _SO2ValuePathFunction.apply(
            x, d_to_m, kc, src, forward, backward
        )

        # === Step 3. Cross-focus softmax competition (rotation-free scalars) ===
        if conv.focus_compete and conv.n_focus > 1:
            alpha = conv._focus_alpha(focus_gate)
            x_local = x_local * alpha.to(dtype=x_local.dtype).unsqueeze(-1).unsqueeze(
                -1
            )
        return x_local, rad_feat


def _is_supported(conv: SO2Convolution) -> bool:
    """Return whether ``conv`` matches the validated fused-operator configuration."""
    if (
        conv.lmax != _SUPPORTED_LMAX
        or conv.mmax != _SUPPORTED_MMAX
        or conv.mixing_layers != _SUPPORTED_LAYERS
        or conv.edge_cartesian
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
