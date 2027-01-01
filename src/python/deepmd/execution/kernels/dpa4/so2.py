# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared tensor layouts and eligibility for fused SO(2) kernels."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import torch
from torch import (
    Tensor,
)

from deepmd.dpmodel.descriptor.dpa4_nn.activation import (
    GatedActivation,
)
from deepmd.dpmodel.descriptor.dpa4_nn.indexing import (
    compact_degree_kernel_size,
)
from deepmd.dpmodel.nn.network import (
    Identity,
)

if TYPE_CHECKING:
    from deepmd.dpmodel.descriptor.dpa4_nn.edge_cache import (
        EdgeCache,
    )
    from deepmd.dpmodel.descriptor.dpa4_nn.so2 import (
        DynamicRadialDegreeMixer,
        SO2Convolution,
    )


def uniform_mixer(mixer: DynamicRadialDegreeMixer) -> bool:
    """Whether all degree pairs use the same low-rank channel basis."""
    return mixer.mode == "degree_channel" and mixer.rank > 0


def rotate_mix_supported(conv: SO2Convolution) -> bool:
    """Check the reduced rotation and radial mixer of a fused value stream."""
    if conv.edge_cartesian or not conv.mixing_layers:
        return False
    mixer = conv.radial_degree_mixer
    return (
        conv.mmax == 1
        and 1 <= conv.lmax <= 6
        and conv.so2_focus_dim in (32, 64, 96, 128)
        and conv.node_wise_grid_product is None
        and conv.so2_linears[0].weight_m0.dtype is torch.float32
        and (mixer is None or (uniform_mixer(mixer) and mixer.rank <= 4))
    )


def mixing_stack_supported(conv: SO2Convolution) -> bool:
    """Check the fixed-width gated stack with an identity final layer."""
    if conv.mixing_layers < 2 or conv.use_so2_attn_res or conv.layer_scale:
        return False
    if any(not isinstance(norm, Identity) for norm in conv.so2_inter_norms):
        return False
    if any(linear.bias0 is not None for linear in conv.so2_linears):
        return False
    if any(
        linear.in_channels != conv.so2_focus_dim
        or linear.out_channels != conv.so2_focus_dim
        for linear in conv.so2_linears
    ):
        return False
    for layer in range(conv.mixing_layers - 1):
        gate = conv.non_linearities[layer]
        if not isinstance(gate, GatedActivation) or gate.activation_function != "silu":
            return False
    return isinstance(conv.non_linearities[-1], Identity)


def value_path_supported(conv: SO2Convolution) -> bool:
    """Check the fused local value stream shared by Triton and CUDA training."""
    return rotate_mix_supported(conv) and mixing_stack_supported(conv)


def mixing_weights(
    conv: SO2Convolution, *, differentiable: bool, compact_parity: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    """Assemble the SO(2) block weights and gate projections per layer.

    Returns ``(w0_all, w1_all, gw_all)`` with shapes
    ``(n_layers, F, M0, M0)``, ``(n_layers, F, M1, M1)`` and
    ``(n_gated, F, Cf, lmax * Cf)``, all in the ``(in, out)`` convention.
    Kernels with compact parity storage read one of the two identical
    diagonal blocks of the parity-preserving ``|m| = 1`` map.
    """
    w0_list, w1_list = [], []
    for linear in conv.so2_linears:
        w0, w1 = linear._weight_blocks(compact_parity=compact_parity)
        if not differentiable:
            w0, w1 = w0.detach(), w1.detach()
        w0_list.append(w0.transpose(0, 1))
        w1_list.append(w1.transpose(0, 1))
    return (
        torch.stack(w0_list).contiguous(),
        torch.stack(w1_list).contiguous(),
        gate_weights(conv, differentiable=differentiable),
    )


def gate_weights(conv: SO2Convolution, *, differentiable: bool) -> Tensor:
    """Pack the gated layers as (n_gated, F, Cf, lmax * Cf)."""
    gates = []
    for activation in conv.non_linearities:
        if isinstance(activation, GatedActivation):
            gate = activation.gate_linear.weight
            if not differentiable:
                gate = gate.detach()
            gates.append(
                gate.view(
                    conv.so2_focus_dim,
                    conv.n_focus,
                    conv.lmax * conv.so2_focus_dim,
                ).permute(1, 0, 2)
            )
    return torch.stack(gates).contiguous()


def degree_kernel(
    conv: SO2Convolution, rad_feat: Tensor
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Project per-degree features for the attention and mixer operands.

    Without a mixer the full radial features serve as the degree kernel
    and the channel basis is an unused placeholder.
    """
    if conv.radial_hidden_proj is not None:
        rad_feat = conv.radial_hidden_proj(rad_feat)
    mixer = conv.radial_degree_mixer
    if mixer is None:
        return rad_feat, rad_feat, rad_feat.new_zeros(1), 0
    kc = mixer._project_radial(rad_feat)
    basis = mixer.channel_basis
    rows = mixer.rank
    if basis.shape != (rows, mixer.channels):
        raise ValueError(
            f"expected channel basis with shape {(rows, mixer.channels)}, "
            f"got {tuple(basis.shape)}"
        )
    width = compact_degree_kernel_size(conv.lmax, 1) * mixer.rank
    if kc.shape[1] != width:
        raise ValueError(f"expected {width} compact degree columns, got {kc.shape[1]}")
    return rad_feat, kc, basis, mixer.rank


def value_radial_inputs(
    conv: SO2Convolution, radial_feat: Tensor
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Project the value stream's radial inputs and flatten the channel basis."""
    rad_feat, kc, basis, rank = degree_kernel(conv, radial_feat)
    return rad_feat, kc, basis.flatten(), rank


def value_wigner_operand(conv: SO2Convolution, edge_cache: EdgeCache) -> Tensor:
    """Wigner operand of the value and attention streams.

    General rotations and zonal gathers can address arbitrary entries of the
    block-diagonal matrices. When every consumer reads only the structural
    nonzeros, one packed run per edge serves both directions. The slot for
    ``D[row, column]`` also stores ``Dt[column, row]`` in the inverse rotation.
    See :mod:`deepmd.execution.kernels.dpa4.gpu.nv.triton.wigner_packed`.

    Parameters
    ----------
    conv : SO2Convolution
        The convolution block whose value stream is being evaluated.
    edge_cache : EdgeCache
        The step's edge feature cache.

    Returns
    -------
    Tensor
        Dense blocks with shape (E, D, D), or packed runs with shape
        (E, 3 D - 2).

    Raises
    ------
    RuntimeError
        If the dense blocks were skipped and the active mode binds no provider
        for the packed runs.
    """
    if edge_cache.D_full is not None:
        return edge_cache.D_full
    provider = conv.wigner_provider()
    if provider is None:
        raise RuntimeError(
            "the value stream has no Wigner operand: the dense blocks were "
            "skipped and the active mode binds no packed-run provider"
        )
    return provider.edge_runs(edge_cache)
